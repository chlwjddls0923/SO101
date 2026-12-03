"""카메라-로봇 외부 보정 (핸드-아이, eye-to-hand): 로봇이 상자를 쥐고 작업 공간 안 여러 자세로 이동.

검출기 topface(기본, 윗면 인쇄 무늬): 자세마다 윗면 꼭짓점 4개 픽셀(프레임 중앙값)을 모아
  미지수 T_cam_robot(6) + T_gripper_top(쥔 상자 윗면의 그리퍼 좌표 자세, 6)을 재투영 오차 최소제곱으로 푼다.
  (작은 윗면의 PnP 깊이는 흔들림이 커서 3D 점 정합 대신 픽셀 재투영을 쓴다. 초기값은 아래 3D 방식)
검출기 aruco: 아래 3D 점 방식
모델(3D): R p_cam_i + t = R_g_i o + t_g_i
  p_cam_i : 카메라 좌표의 마커 중심, (R_g_i, t_g_i): 순기구학 그리퍼 바디 자세(로봇 좌표),
  미지수 : (R, t) = T_robot_cam, o = 그리퍼 바디 좌표의 마커 중심 (상자를 쥔 깊이에 따라 다름)
풀이: o 고정 -> Kabsch로 (R, t), (R, t) 고정 -> o 최소제곱, 반복.
한계: 순기구학(엔코더 + joint_map) 기준이라 관절 오프셋 오차가 카메라 변환(=검출 편향)에 섞인다.

예: python scripts/calib_handeye.py --dry-run            # 가상 카메라로 풀이 검증 (로봇 안 움직임)
    python scripts/calib_handeye.py --real --speed 0.5   # 실물 (실행 전 설명/확인 필수)
출력: configs/camera/extrinsics.yaml, results/handeye_calib.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import mujoco
import numpy as np
import yaml

from envs.common import PROJECT_ROOT
from envs.real_robot import EStop, RealArm
from envs.scripted import IKSolver
from envs.so101_pick_place import SO101PickPlaceEnv

HZ = 30.0
BOX_HALF_H = 0.0285
BUSY: list = []
MIN_BOX_BOTTOM = 0.04   # 쥔 상자 아래 끝 최저 높이 (m)


def kabsch(A, B):
    """B ~ R A + t 인 R, t."""
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def solve(P_cam, Rg, tg, o0, iters=200):
    o = o0.copy()
    for _ in range(iters):
        P_rob = np.einsum("nij,j->ni", Rg, o) + tg
        R, t = kabsch(P_cam, P_rob)
        Q = P_cam @ R.T + t                       # 카메라 점을 로봇 좌표로
        o_new = np.mean(np.einsum("nji,nj->ni", Rg, Q - tg), axis=0)
        if np.linalg.norm(o_new - o) < 1e-9:
            o = o_new
            break
        o = o_new
    P_rob = np.einsum("nij,j->ni", Rg, o) + tg
    res = (P_cam @ R.T + t) - P_rob
    return R, t, o, res


def _T(rv, tv):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rv, float))[0]
    T[:3, 3] = tv
    return T


def solve_reproj(corners, Rg, tg, obj, K, dist, T_cam_top_list):
    """corners: (N,4,2) px, Rg/tg: 그리퍼 바디 자세(로봇 좌표), obj: 윗면 꼭짓점(윗면 좌표, 4x3).
    반환: T_robot_cam, T_g_top, 픽셀 잔차(N,4,2), 3D 초기값 결과."""
    from scipy.optimize import least_squares
    obj = np.asarray(obj, np.float64)   # float32면 projectPoints 출력도 float32라 수치 미분이 망가짐
    P_cam = np.array([T[:3, 3] for T in T_cam_top_list])
    o0 = np.array([0.014, 0, -0.093 + BOX_HALF_H])               # 파지점 위 반 높이 (그리퍼 z = 위)
    R, t, o, _ = solve(P_cam, Rg, tg, o0)                      # 3D 초기값: 로봇<-카메라 (R, t), 그리퍼 안 윗면 중심 o
    T_rc0 = np.eye(4); T_rc0[:3, :3] = R; T_rc0[:3, 3] = t
    # 그리퍼 안 윗면 회전 초기값: 자세별 R_g^T R R_cam_top 평균을 회전으로 투영
    M = sum(Rg[i].T @ R @ T_cam_top_list[i][:3, :3] for i in range(len(Rg)))
    U, _, Vt = np.linalg.svd(M)
    R_gt0 = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    T_cr0 = np.linalg.inv(T_rc0)
    # 회전은 초기값에 대한 작은 회전으로 표현 (카메라가 아래를 보면 회전각이 180도 근처라 회전벡터가 특이해짐)

    def unpack(x):
        T_cr = T_cr0.copy()
        T_cr[:3, :3] = cv2.Rodrigues(x[:3])[0] @ T_cr0[:3, :3]
        T_cr[:3, 3] = x[3:6]
        T_gt = np.eye(4)
        T_gt[:3, :3] = R_gt0 @ cv2.Rodrigues(x[6:9])[0]
        T_gt[:3, 3] = x[9:12]
        return T_cr, T_gt

    def resid(x):
        T_cr, T_gt = unpack(x)
        out = []
        for i in range(len(Rg)):
            T_rg = np.eye(4); T_rg[:3, :3] = Rg[i]; T_rg[:3, 3] = tg[i]
            T = T_cr @ T_rg @ T_gt
            uv, _ = cv2.projectPoints(obj, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], K, dist)
            out.append(uv.reshape(-1, 2) - corners[i])
        return np.concatenate(out).ravel()

    # 다중 시작: 작은 평면의 PnP 기울기 모호성(IPPE 두 해) 때문에 초기 기울기가 틀릴 수 있어 기울기 격자에서 시작
    best = None
    for ax in np.linspace(-0.4, 0.4, 5):
        for ay in np.linspace(-0.4, 0.4, 5):
            for cx, cy in [(0, 0), (0.1, 0), (-0.1, 0), (0, 0.1), (0, -0.1)]:
                x0 = np.r_[cx, cy, 0, T_cr0[:3, 3], ax, ay, 0, o]
                r = least_squares(resid, x0, method="lm", xtol=1e-10, ftol=1e-10, max_nfev=3000)
                if best is None or r.cost < best.cost:
                    best = r
    r = least_squares(resid, best.x, method="lm", xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=20000)
    T_cr, T_gt = unpack(r.x)
    return np.linalg.inv(T_cr), T_gt, resid(r.x).reshape(len(Rg), 4, 2), (R, t, o)


def poses(arm: RealArm):
    """상자 중심 목표 9곳 (수직) + 손목 회전/기울기 변화. 마커가 카메라를 향하도록 집게는 아래를 향함."""
    env = SO101PickPlaceEnv("configs/dr/c0.yaml")
    ik = IKSolver(env.model, env.joint_names)
    out = []
    targets = [(0.17, -0.06, 0.10), (0.17, 0.0, 0.09), (0.17, 0.06, 0.10), (0.21, -0.06, 0.09), (0.21, 0.0, 0.10),
               (0.21, 0.06, 0.09), (0.24, -0.05, 0.10), (0.24, 0.0, 0.09), (0.24, 0.05, 0.10)]
    rolls = [-25, 0, 25, 15, -15, 0, 25, -25, 10]
    flex = [0, -20, -10, -25, 0, -15, -20, -10, -25]   # 집게 기울기 변화 (손목 굽힘 한계 90도라 음수 쪽으로). 마커 높이와 카메라 높이 구분용
    for (x, y, z), r, f in zip(targets, rolls, flex):
        q5 = ik.solve(np.array([x, y, z]), env.home)
        q = np.append(q5, 0.0)
        q[4] += np.deg2rad(r)
        q[3] += np.deg2rad(f)
        q = np.clip(q, arm.q_lo, arm.q_hi)
        q[5] = 0.0
        out.append(q)
    return out


def gripper_pose(arm: RealArm, q):
    arm.fk_data.qpos[arm.fk_qadr] = q
    mujoco.mj_kinematics(arm.fk_model, arm.fk_data)
    b = arm.fk_model.body("gripper").id
    return arm.fk_data.xmat[b].reshape(3, 3).copy(), arm.fk_data.xpos[b].copy()


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--real", action="store_true")
    ap.add_argument("--speed", type=float, default=0.5)
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--allow-load", action="store_true", help="학습 중에도 실물 측정 허용 (권장하지 않음: 제어 주기가 흔들려 측정 오염)")
    args = ap.parse_args()
    if getattr(args, "real", False) and not args.allow_load:
        from envs.real_robot import busy_processes
        busy = busy_processes()
        if busy:
            raise SystemExit("학습/수집이 실행 중입니다. 끝난 뒤(또는 멈춘 뒤) 실행하세요:\n  " + "\n  ".join(busy))
    arm = RealArm(sim=args.dry_run, speed_scale=args.speed)
    Q = poses(arm)
    gp_local = np.array(arm.task["grasp_point_local"])
    o0 = gp_local + np.array([0, 0, BOX_HALF_H])   # 상자 중심이 파지점에 있다고 보고 윗면 = 위로 반 높이 (그리퍼 z = 위)
    for i, q in enumerate(Q):
        p = arm.grasp_point(q)
        if p[2] - BOX_HALF_H < MIN_BOX_BOTTOM:
            raise RuntimeError(f"자세 {i}: 쥔 상자 아래 끝 {100 * (p[2] - BOX_HALF_H):.1f} cm < {MIN_BOX_BOTTOM * 100:.0f} cm")
        why = arm.check(q)
        if why:
            raise RuntimeError(f"자세 {i}: {why}")
        print(f"[plan] 자세 {i}: 파지점 {np.round(p * 100, 1).tolist()} cm, 관절 {np.round(np.rad2deg(q)).tolist()}")

    if args.dry_run:
        # 가상 카메라: 로봇 좌표 (0.20, 0.35, 0.55)에서 작업 공간을 내려다봄. 검출 노이즈 0.5 mm
        rng = np.random.default_rng(0)
        R_true, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        R_true *= np.sign(np.linalg.det(R_true))
        t_true = np.array([0.20, 0.35, 0.55])
        o_true = o0 + np.array([0.004, -0.002, 0.006])   # 실제로는 쥔 깊이가 조금 다름
        Rg, tg, Pc = [], [], []
        for q in Q:
            R_g, t_g = gripper_pose(arm, q)
            p_rob = R_g @ o_true + t_g
            p_cam = R_true.T @ (p_rob - t_true) + rng.normal(0, 0.0005, 3)
            Rg.append(R_g); tg.append(t_g); Pc.append(p_cam)
        R, t, o, res = solve(np.array(Pc), np.array(Rg), np.array(tg), o0)
        rot_err = np.degrees(np.arccos(np.clip((np.trace(R_true.T @ R) - 1) / 2, -1, 1)))
        print(f"[dry-run 3D] 회전 오차 {rot_err:.3f} deg, 이동 오차 {np.linalg.norm(t - t_true) * 1000:.2f} mm, "
              f"마커 위치 오차 {np.linalg.norm(o - o_true) * 1000:.2f} mm, 잔차 RMS {np.sqrt((res ** 2).sum(1).mean()) * 1000:.2f} mm")
        # topface: 꼭짓점 픽셀 노이즈 0.3 px, PnP 깊이 노이즈 7 mm(실측 정지 흔들림 수준)
        from envs.topface import object_points
        import yaml as _y
        ic = _y.safe_load((PROJECT_ROOT / "configs/camera/intrinsics.yaml").read_text())
        K, dist = np.array(ic["K"]), np.array(ic["dist"])
        obj = object_points(0.038, 0.057, False)
        # 실제 카메라처럼 아래를 보게: 카메라 z = 로봇 -z, 약간 기울임
        Rz = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], float)
        tilt = cv2.Rodrigues(np.array([0.2, -0.1, 0.05]))[0]
        R_rc = Rz @ tilt; t_rc = np.array([0.20, 0.0, 0.53])
        T_rc_true = np.eye(4); T_rc_true[:3, :3] = R_rc; T_rc_true[:3, 3] = t_rc
        T_gt_true = _T(np.array([0.05, -0.03, 1.2]), o_true)
        C, Tl = [], []
        for i in range(len(Q)):
            T_rg = np.eye(4); T_rg[:3, :3] = Rg[i]; T_rg[:3, 3] = tg[i]
            T = np.linalg.inv(T_rc_true) @ T_rg @ T_gt_true
            uv, _ = cv2.projectPoints(obj, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], K, dist)
            C.append(uv.reshape(4, 2) + rng.normal(0, 0.3, (4, 2)))
            Tn = T.copy(); Tn[:3, 3] += T[:3, 3] / np.linalg.norm(T[:3, 3]) * rng.normal(0, 0.007)
            Tl.append(Tn)
        T_rc, T_gt, rpx, (R3, t3, _) = solve_reproj(np.array(C), np.array(Rg), np.array(tg), obj, K, dist, Tl)
        e_rot = np.degrees(np.arccos(np.clip((np.trace(R_rc.T @ T_rc[:3, :3]) - 1) / 2, -1, 1)))
        e_rot3 = np.degrees(np.arccos(np.clip((np.trace(R_rc.T @ R3) - 1) / 2, -1, 1)))
        # 테이블 위 평가 위치에서의 위치 오차 (윗면 높이 평면 교점): 참 카메라로 투영 -> 추정 카메라로 역투영
        errs = []
        for x in np.linspace(0.15, 0.24, 4):
            for y in np.linspace(-0.08, 0.08, 5):
                p = np.array([x, y, 0.057])
                pc = np.linalg.inv(T_rc_true) @ np.append(p, 1)
                uv, _ = cv2.projectPoints(pc[None, :3], np.zeros(3), np.zeros(3), K, dist)
                n = cv2.undistortPoints(uv, K, dist).reshape(2)
                d = T_rc[:3, :3] @ np.array([n[0], n[1], 1.0]); o_ = T_rc[:3, 3]
                q = o_ + d * (0.057 - o_[2]) / d[2]
                errs.append(np.linalg.norm(q[:2] - p[:2]) * 1000)
        print(f"[dry-run topface] 3D 초기값 회전 오차 {e_rot3:.2f} deg, 이동 {np.linalg.norm(t3 - t_rc) * 1000:.1f} mm -> "
              f"재투영 최적화 후 회전 {e_rot:.3f} deg, 이동 {np.linalg.norm(T_rc[:3, 3] - t_rc) * 1000:.2f} mm, "
              f"잔차 RMS {np.sqrt((rpx ** 2).sum(-1).mean()):.2f} px, 테이블 위 위치 오차 평균 {np.mean(errs):.2f} / 최대 {np.max(errs):.2f} mm")
        return

    from envs.perception import CubeDetector
    det = CubeDetector()
    if input("\n위 계획대로 실물 팔로워를 움직입니다(상자를 쥔 채 9곳). Enter (취소: q): ").strip().lower() == "q":
        print("취소했습니다.")
        return
    rows = []
    from envs.real_robot import busy_processes
    global BUSY
    BUSY = busy_processes()
    arm.connect()
    try:
        with EStop() as es:
            arm.estop = es
            q_open = np.array(arm.task["control"]["home_qpos"])
            arm.move_to(q_open)
            msg = "상자를 세워서, 3.8센티 폭을 집게 사이에 넣고 무늬 면이 위로 오게 한 뒤 손을 떼세요. 10초 뒤 집게가 닫힙니다"
            print("[hold] " + msg, flush=True)
            subprocess.Popen(["say", "-v", "Yuna", msg])
            t_end = time.time() + 10
            while time.time() < t_end:
                arm.command(q_open, 1 / HZ)
                time.sleep(1 / HZ)
            arm.move_to(np.append(q_open[:5], 0.0))
            for i, q in enumerate(Q):
                arm.move_to(q)
                time.sleep(1.5)
                pts, qs, cs, Ts = [], [], [], []
                for _ in range(args.frames):
                    img = det.grab()
                    if det.kind == "topface":
                        det.tf.last_corners = None
                        r = det.tf.detect(img) if img is not None else None
                        if r is not None and r.T_cam_top is not None:
                            pts.append(r.T_cam_top[:3, 3]); cs.append(r.corners_px); Ts.append(r.T_cam_top)
                    else:
                        p = det.marker_poses(img) if img is not None else {}
                        if det.cfg["cube_marker"]["id"] in p:
                            pts.append(p[det.cfg["cube_marker"]["id"]][:3, 3])
                    qs.append(arm.read_q())
                    time.sleep(1 / HZ)
                if len(pts) < args.frames // 2:
                    print(f"[{i}] 마커 검출 {len(pts)}/{args.frames} -> 제외", flush=True)
                    continue
                qm = np.mean(qs, 0)
                R_g, t_g = gripper_pose(arm, qm)
                row = {"pose": i, "p_cam": np.median(pts, 0).tolist(), "p_cam_std_mm": (np.std(pts, 0) * 1000).tolist(),
                       "q_meas": qm.tolist(), "R_g": R_g.tolist(), "t_g": t_g.tolist(), "detected": len(pts)}
                if cs:
                    row["corners_px"] = np.median(cs, 0).tolist()
                    row["corners_std_px"] = float(np.std(cs, 0).mean())
                    k = int(np.argmin([np.linalg.norm(T[:3, 3] - np.median(pts, 0)) for T in Ts]))
                    row["T_cam_top"] = Ts[k].tolist()
                rows.append(row)
                print(f"[{i}] 검출 {len(pts)}/{args.frames}, 흔들림 {np.round(np.std(pts, 0) * 1000, 2).tolist()} mm", flush=True)
            arm.move_to(np.append(q_open[:5], 0.0))
            msg = "상자를 손으로 잡으세요. 5초 뒤 집게가 열립니다"
            print("[release] " + msg, flush=True)
            subprocess.Popen(["say", "-v", "Yuna", msg])
            t_end = time.time() + 5
            while time.time() < t_end:
                arm.command(np.append(q_open[:5], 0.0), 1 / HZ)
                time.sleep(1 / HZ)
            arm.move_to(q_open)
    except KeyboardInterrupt as e:
        print(f"\n[중단] {e}")
        arm.hold()
    finally:
        arm.shutdown()
        det.close()
    if len(rows) < 5:
        print(f"사용 가능한 자세 {len(rows)}개 (5개 이상 필요). 보정하지 않았습니다.")
        return
    P = np.array([r["p_cam"] for r in rows]); Rg = np.array([r["R_g"] for r in rows]); tg = np.array([r["t_g"] for r in rows])
    extra = {}
    if det.kind == "topface":
        C = np.array([r["corners_px"] for r in rows])
        T, T_gt, rpx, _ = solve_reproj(C, Rg, tg, det.tf.obj, det.K, det.dist, [np.array(r["T_cam_top"]) for r in rows])
        rn_px = np.linalg.norm(rpx, axis=-1).mean(1)                      # 자세별 꼭짓점 평균 픽셀 잔차
        z = np.array([(np.linalg.inv(T) @ np.append(tg[i], 1))[2] for i in range(len(rows))])
        rn = rn_px * z / det.K[0, 0] * 1000                                # 픽셀 -> mm (자세별 카메라 거리)
        o = T_gt[:3, 3]
        extra = {"residual_px_per_pose": rn_px.round(3).tolist(), "T_gripper_top": T_gt.round(6).tolist(),
                 "detector": "topface (윗면 무늬 ORB, 꼭짓점 재투영 최소제곱)"}
    else:
        R, t, o, res = solve(P, Rg, tg, o0)
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
        rn = np.linalg.norm(res, axis=1) * 1000
    out = {"T_robot_cam": T.round(6).tolist(), "marker_in_gripper_m": o.round(5).tolist(),
           "residual_mm_per_pose": rn.round(2).tolist(), "residual_rms_mm": float(np.sqrt((rn ** 2).mean())),
           "residual_max_mm": float(rn.max()), "poses_used": len(rows), "camera_position_robot_m": T[:3, 3].round(4).tolist(), **extra,
           "method": "hand-eye (순기구학 기준: 관절 오프셋 오차가 변환에 섞임)",
           "control_timing": arm.timing_summary(), "busy_processes_at_start": BUSY, "date": time.strftime("%Y-%m-%d %H:%M")}
    (PROJECT_ROOT / "configs/camera/extrinsics.yaml").write_text(yaml.safe_dump(out, sort_keys=False, allow_unicode=True))
    (PROJECT_ROOT / "results/handeye_calib.json").write_text(json.dumps({**out, "rows": rows}, indent=2, ensure_ascii=False))
    print(f"제어 주기: {out['control_timing']}")
    print(f"잔차 RMS {out['residual_rms_mm']:.2f} mm, 최대 {out['residual_max_mm']:.2f} mm, 자세 {len(rows)}개")
    print(f"카메라 위치(로봇 좌표) {out['camera_position_robot_m']} m, 그리퍼 안 마커 위치 {out['marker_in_gripper_m']} m")


if __name__ == "__main__":
    main()
