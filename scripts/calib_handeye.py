"""카메라-로봇 외부 보정 (핸드-아이, eye-to-hand): 로봇이 상자(윗면 마커 id 1)를 쥐고 작업 공간 안 여러 자세로 이동.

모델: R p_cam_i + t = R_g_i o + t_g_i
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

import mujoco
import numpy as np
import yaml

from envs.common import PROJECT_ROOT
from envs.real_robot import EStop, RealArm
from envs.scripted import IKSolver
from envs.so101_pick_place import SO101PickPlaceEnv

HZ = 30.0
BOX_HALF_H = 0.0285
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
    args = ap.parse_args()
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
        print(f"[dry-run] 회전 오차 {rot_err:.3f} deg, 이동 오차 {np.linalg.norm(t - t_true) * 1000:.2f} mm, "
              f"마커 위치 오차 {np.linalg.norm(o - o_true) * 1000:.2f} mm, 잔차 RMS {np.sqrt((res ** 2).sum(1).mean()) * 1000:.2f} mm")
        return

    from envs.perception import CubeDetector
    det = CubeDetector()
    if input("\n위 계획대로 실물 팔로워를 움직입니다(상자를 쥔 채 9곳). Enter (취소: q): ").strip().lower() == "q":
        print("취소했습니다.")
        return
    rows = []
    arm.connect()
    try:
        with EStop() as es:
            arm.estop = es
            q_open = np.array(arm.task["control"]["home_qpos"])
            arm.move_to(q_open)
            msg = "상자의 3.8센티 쪽을 집게 사이에 넣고 손을 떼세요. 10초 뒤 집게가 닫힙니다"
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
                pts, qs = [], []
                for _ in range(args.frames):
                    img = det.grab()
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
                rows.append({"pose": i, "p_cam": np.median(pts, 0).tolist(), "p_cam_std_mm": (np.std(pts, 0) * 1000).tolist(),
                             "q_meas": qm.tolist(), "R_g": R_g.tolist(), "t_g": t_g.tolist(), "detected": len(pts)})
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
    R, t, o, res = solve(P, Rg, tg, o0)
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    rn = np.linalg.norm(res, axis=1) * 1000
    out = {"T_robot_cam": T.round(6).tolist(), "marker_in_gripper_m": o.round(5).tolist(),
           "residual_mm_per_pose": rn.round(2).tolist(), "residual_rms_mm": float(np.sqrt((rn ** 2).mean())),
           "residual_max_mm": float(rn.max()), "poses_used": len(rows), "camera_position_robot_m": t.round(4).tolist(),
           "method": "hand-eye (순기구학 기준: 관절 오프셋 오차가 변환에 섞임)", "date": time.strftime("%Y-%m-%d %H:%M")}
    (PROJECT_ROOT / "configs/camera/extrinsics.yaml").write_text(yaml.safe_dump(out, sort_keys=False, allow_unicode=True))
    (PROJECT_ROOT / "results/handeye_calib.json").write_text(json.dumps({**out, "rows": rows}, indent=2, ensure_ascii=False))
    print(f"잔차 RMS {out['residual_rms_mm']:.2f} mm, 최대 {out['residual_max_mm']:.2f} mm, 자세 {len(rows)}개")
    print(f"카메라 위치(로봇 좌표) {out['camera_position_robot_m']} m, 그리퍼 안 마커 위치 {out['marker_in_gripper_m']} m")


if __name__ == "__main__":
    main()
