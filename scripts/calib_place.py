"""카메라 외부 보정 (놓고 물러나서 검출, 2026-12-02): 로봇이 상자를 테이블 위 9곳에 내려놓고 물러난 뒤 윗면을 검출한다.

쥔 채 검출하는 핸드-아이(calib_handeye.py)는 집게 몸체가 윗면 무늬를 가려 0/20 검출 (2026-12-02 실물) -> 이 방식으로 대체.
대응점: 놓은 순간 측정 관절각의 순기구학 파지점 (x, y) + 윗면 높이 top_height_m  <->  윗면 중심 픽셀(꼭짓점 대각선 교점, 30프레임 중앙값)
풀이: 같은 평면 위 점 9개로 solvePnP -> T_robot_cam. 잔차와 한 점 빼고 맞춘 예측 오차(leave-one-out, mm)를 기록.
정의: 상자 중심 = 놓을 때 시뮬 파지점 위치 (시뮬과 같은 정의). 놓을 때 상자가 밀린 양은 잔차에 섞인다.
한계: 순기구학 기준이라 관절 오프셋 오차가 카메라 변환에 섞인다 (docs/workspace_layout.md).

동작 (속도 50%):
  홈 자세(집게 열림) -> 음성 안내 후 상자를 집게에 넣음(세워서, 무늬 면 위, 3.8 cm 폭) -> 10초 뒤 천천히 닫고 막히면 6도만 더 조임
  9곳마다: 위 4.5~6 cm -> 수직 하강(마지막 2 cm는 더 느리게) -> 바닥 4 mm 아래 목표(닿으면 멈춤)에서 집게 열기 -> 위로 -> 홈으로 물러남 -> 30프레임 검출
  (홈 자세의 팔이 상자 위를 가려서 검출 전 팬을 상자 반대쪽으로 80도 돌려 비킴, 2026-12-02 실물 검출 0/30)
  -> (실물 기본) 홈에서 사람이 상자를 다시 집게에 넣음 / (--regrasp robot) 로봇이 다시 집음
  마지막 위치에 상자를 둔 채 홈으로 물러나 끝.
예: python scripts/calib_place.py --dry-run           # 시뮬 + 가상 카메라
    python scripts/calib_place.py --real --speed 0.5  # 실물 (실행 전 설명/확인 필수, 학습 중이면 거부)
    python scripts/calib_place.py --real --check       # 보정 점검: 한 곳에 놓고 검출 위치와 비교 (평가 세션 시작 전)
출력: configs/camera/extrinsics.yaml, results/place_calib.json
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
import numpy as np
import yaml

from envs.common import PROJECT_ROOT, load_yaml
from envs.real_robot import EStop, RealArm, busy_processes
from envs.scripted import IKSolver
from envs.so101_pick_place import SO101PickPlaceEnv

HZ = 30.0
FRAME_DIR = PROJECT_ROOT / "data/calib_place"   # 위치별 저장 화면 (방이 찍혀 커밋하지 않음)
TARGETS = [(0.16, -0.08), (0.16, 0.0), (0.16, 0.08), (0.195, 0.08), (0.195, 0.0), (0.195, -0.08),
           (0.24, -0.08), (0.24, 0.0), (0.24, 0.08)]   # 평가 격자(x 0.15~0.24, y -0.08~0.08)를 덮는 3x3, 뱀 순서. 가까운 줄은 0.16 (0.15 가운데는 경유 4.5 cm까지만 닿음)
HOVER = 0.06
SETTLE = 0.2      # 경유점 도착 후 대기 (s). 놓기 직전과 검출 직전만 1초
RELEASE_GAP = -0.004   # 목표를 바닥 4 mm 아래로: 상자가 먼저 닿고 무른 서보+토크 한도로 멈춤 (3 mm 위에서 놓으면 실물에서 떨어뜨리는 느낌, 2026-12-02)
GRIP_OPEN = 1.0


def say(msg, real):
    print("[안내] " + msg, flush=True)
    if real:
        subprocess.Popen(["say", "-v", "Yuna", msg])


class Planner:
    def __init__(self, arm: RealArm):
        env = SO101PickPlaceEnv("configs/dr/c0.yaml")
        self.ik = IKSolver(env.model, env.joint_names)
        # 실물 관절 한계(캘리브레이션 범위 - 여유 5도) 안에서 풀게 함: 위치를 우선하고 집게가 조금 기울 수 있음
        self.ik.lo = np.maximum(self.ik.lo, arm.q_lo[:5])
        self.ik.hi = np.minimum(self.ik.hi, arm.q_hi[:5])
        self.rest_z = env.rest_z
        self.home = np.array(arm.task["control"]["home_qpos"], float)
        self.arm = arm

    def q_at(self, x, y, z, grip, q_init):
        q5 = self.ik.solve(np.array([x, y, z]), self.home[:5])   # 시작값을 항상 홈으로 (직전 자세에서 풀면 다른 해로 감)
        q = np.clip(np.append(q5, grip), self.arm.q_lo, self.arm.q_hi)   # 실물 관절 한계 안으로
        err = np.linalg.norm(self.arm.grasp_point(q) - [x, y, z])
        if err > 0.005:
            raise RuntimeError(f"({x:.3f}, {y:.3f}, {z:.3f}) 관절 한계 안에서 도달 오차 {err * 1000:.1f} mm")
        return q

    def hover_z(self, x, y):
        """그 위치에서 관절 한계 안으로 수직 도달 가능한 가장 높은 경유점 (4.5 -> 3 cm). 가까운 줄은 손목 한계 90도 때문에 낮음."""
        for h in (0.06, 0.055, 0.05, 0.045):   # 집게 끝이 상자 윗면(5.7 cm)을 넘으려면 4.5 cm 이상 필요
            try:
                self.q_at(x, y, self.rest_z + h, 0.3, self.home)
                return self.rest_z + h
            except RuntimeError:
                continue
        raise RuntimeError(f"({x}, {y}) 위 4.5 cm에도 관절 한계 안에서 닿지 못합니다")

    def descend(self, x, y, z_from, z_to, grip, q, settle_last: float = SETTLE):
        """거의 수직 하강/상승 (경유점 3개). 중간 경유점은 짧게 쉬고 마지막만 settle_last."""
        zs = np.linspace(z_from, z_to, 4)[1:]
        for k, z in enumerate(zs):
            q = self.q_at(x, y, z, grip, q)
            self.arm.move_to(q, hz=HZ, settle=settle_last if k == len(zs) - 1 else SETTLE)
        return q


TAG = "run2"


def save_partial(rows, real):
    """중간에 멈춰도 측정을 남긴다."""
    if TAG.startswith("check_"):
        return
    name = f"place_calib_partial_{TAG}.json" if real else "place_calib_partial_dryrun.json"
    (PROJECT_ROOT / "results" / name).write_text(json.dumps({"rows": rows, "run": TAG, "date": time.strftime("%Y-%m-%d %H:%M")},
                                                            indent=2, ensure_ascii=False))


def solve_extrinsics(P_robot, uv, K, dist):
    ok, rv, tv = cv2.solvePnP(P_robot.astype(np.float64), uv.astype(np.float64), K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    T_cr = np.eye(4)
    T_cr[:3, :3] = cv2.Rodrigues(rv)[0]
    T_cr[:3, 3] = tv.ravel()
    return np.linalg.inv(T_cr)


def plane_error_mm(T_rc, uv, P_robot, K, dist):
    n = cv2.undistortPoints(uv.reshape(-1, 1, 2).astype(np.float64), K, dist).reshape(-1, 2)
    d = (T_rc[:3, :3] @ np.c_[n, np.ones(len(n))].T).T
    o = T_rc[:3, 3]
    s = (P_robot[:, 2] - o[2]) / d[:, 2]
    Q = o + d * s[:, None]
    return (Q[:, :2] - P_robot[:, :2]) * 1000


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--real", action="store_true")
    ap.add_argument("--speed", type=float, default=0.5)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--allow-load", action="store_true")
    ap.add_argument("--check", action="store_true",
                    help="보정 점검: 한 곳(19.5, 0)에만 놓고 지금 외부 보정으로 검출한 위치와 놓은 위치를 비교 (평가 세션 시작 전)")
    ap.add_argument("--check-regrasp", action="store_true",
                    help="--check와 함께: 같은 곳에 두 번 놓는다 (1회째 사람이 넣은 상자, 2회째 로봇이 다시 집은 상자). 판정은 2회째 = 보정 9점과 같은 방법 (2026-12-03)")
    ap.add_argument("--tag", default="run2", help="저장 이름 (화면 data/calib_place/{tag}/, 결과 results/place_calib_partial_{tag}.json)")
    ap.add_argument("--regrasp", choices=["user", "robot"], default=None,
                    help="다음 위치로 갈 때 상자를 다시 쥐는 방법. robot(기본): 놓은 자리에서 로봇이 다시 집음, user: 홈에서 사람이 집게에 다시 넣음 "
                         "(2026-12-02 실물에서 로봇 다시 집기 중 상자가 앞으로 넘어질 뻔함)")
    args = ap.parse_args()
    if args.real and not args.allow_load and busy_processes():
        raise SystemExit("학습/수집이 실행 중입니다. 끝난 뒤 실행하세요:\n  " + "\n  ".join(busy_processes()))
    real = args.real
    global TAG, FRAME_DIR
    TAG = args.tag
    if args.check:
        TAG = "check_" + time.strftime("%m%d_%H%M")
        TARGETS[:] = [(0.195, 0.0)] * (2 if args.check_regrasp else 1)
    FRAME_DIR = PROJECT_ROOT / "data/calib_place" / TAG
    if real and not args.check and (PROJECT_ROOT / f"results/place_calib_partial_{TAG}.json").exists():
        raise SystemExit(f"results/place_calib_partial_{TAG}.json이 이미 있습니다. 다른 --tag를 쓰세요 (덮어쓰지 않음)")
    regrasp = args.regrasp or "robot"   # 받침대 고정 후 로봇이 다시 집기 (2026-12-02 사용자 요청). 첫 쥐기만 사람이 넣음
    if not real and regrasp == "user":
        raise SystemExit("시뮬에서는 사람이 넣는 단계를 흉내 낼 수 없습니다. --regrasp robot으로 검증하세요")
    arm = RealArm(sim=not real, speed_scale=args.speed)
    pl = Planner(arm)
    top_h = load_yaml("configs/aruco.yaml")["topface"]["top_height_m"]
    z_rel = pl.rest_z + RELEASE_GAP
    # 계획 검사 (안전 검사를 미리)
    q = pl.home.copy()
    hov = {}
    for (x, y) in TARGETS:
        hov[(x, y)] = pl.hover_z(x, y)
        for z in (hov[(x, y)], z_rel):
            q = pl.q_at(x, y, z, 0.3, q)
            why = arm.check(q)
            if why:
                raise RuntimeError(f"계획 ({x}, {y}, {z:.3f}): {why}")
        print(f"[plan] ({x * 100:.1f}, {y * 100:+.1f}) cm: 경유 높이 {100 * (hov[(x, y)] - pl.rest_z):.1f} cm, 놓는 관절 {np.round(np.rad2deg(q[:5])).tolist()}", flush=True)

    det = None
    if real:
        from envs.perception import CubeDetector
        det = CubeDetector()
        if input("\n위 계획대로 실물 팔로워를 움직입니다(상자를 9곳에 놓고 다시 집기). Enter (취소: q): ").strip().lower() == "q":
            print("취소했습니다.")
            det.close()
            return
    else:
        # 가상 카메라 (아래를 보는 자세, 기울기 약간), 꼭짓점 노이즈 0.3 px
        ic = yaml.safe_load((PROJECT_ROOT / "configs/camera/intrinsics.yaml").read_text())
        K, dist = np.array(ic["K"]), np.array(ic["dist"])
        Rz = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], float)
        T_rc_true = np.eye(4)
        T_rc_true[:3, :3] = Rz @ cv2.Rodrigues(np.array([0.2, -0.1, 0.05]))[0]
        T_rc_true[:3, 3] = [0.20, 0.0, 0.53]
        rng = np.random.default_rng(0)

    busy0 = busy_processes()
    rows = []
    arm.connect()
    try:
        with EStop() if real else _Null() as es:
            arm.estop = es if real else None
            q_open = np.append(pl.home[:5], GRIP_OPEN)
            arm.move_to(q_open, hz=HZ)

            def user_insert(first: bool):
                msg = ("무늬 면을 위로, 집게 안쪽 끝까지 밀어 넣고, 날의 가운데에 맞춘 뒤 손을 떼세요. 10초 뒤 집게가 닫힙니다" if first
                       else "상자를 다시, 무늬 면을 위로, 안쪽 끝까지, 가운데에 넣으세요. 10초 뒤 닫힙니다")
                say(msg, real)
                t_end = time.time() + 10
                while time.time() < t_end:
                    arm.command(q_open, 1 / HZ)
                    time.sleep(1 / HZ)
                return arm.grip_on_object(q_open)

            if real:
                hold = user_insert(True)
            else:
                # 시뮬: 첫 위치에 상자를 두고 집어서 시작
                x, y = TARGETS[0]
                z_hov = hov[(x, y)]
                e = arm.env
                pan = np.array(e.task["cube"]["pan_axis_xy"])
                yaw = np.arctan2(y - pan[1], x - pan[0])
                e.data.qpos[e.cube_qadr:e.cube_qadr + 7] = [x, y, pl.rest_z, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
                import mujoco
                mujoco.mj_forward(e.model, e.data)
                q = pl.q_at(x, y, z_hov, GRIP_OPEN, pl.home)
                arm.move_to(q, hz=HZ)
                q = pl.descend(x, y, z_hov, pl.rest_z, GRIP_OPEN, q)
                hold = arm.grip_on_object(q)
                q = pl.descend(x, y, pl.rest_z, z_hov, hold if hold is not None else 0.0, np.append(q[:5], hold or 0.0))
            if hold is None:
                raise RuntimeError("집게가 끝까지 닫혔습니다(상자 없음). 중단합니다.")
            q = arm.read_q()
            for i, (x, y) in enumerate(TARGETS):
                z_hov = hov[(x, y)]
                q = pl.q_at(x, y, z_hov, hold, q)
                arm.move_to(q, hz=HZ, settle=SETTLE)
                # 마지막 하강은 더 느리게 (상자가 흔들리지 않게)
                q = pl.q_at(x, y, z_rel + 0.02, hold, q)
                arm.move_to(q, hz=HZ, settle=SETTLE)
                sp = arm.speed_scale
                arm.speed_scale = sp * 0.4
                try:
                    q = pl.q_at(x, y, z_rel, hold, q)
                    arm.move_to(q, hz=HZ)
                finally:
                    arm.speed_scale = sp
                q_rel = arm.read_q()
                p_rel = arm.grasp_point(q_rel)
                arm.move_to(np.append(q[:5], GRIP_OPEN), hz=HZ, settle=0.5)   # 놓기
                q = pl.descend(x, y, z_rel, z_hov, GRIP_OPEN, np.append(q[:5], GRIP_OPEN))
                arm.move_to(q_open, hz=HZ, settle=SETTLE)                  # 홈으로
                # 홈 자세의 팔(손목 x 14~27 cm, 높이 15~25 cm)이 상자 위를 가리므로, 상자 반대쪽으로 팬을 80도 돌려 비킴
                q_aside = q_open.copy()
                q_aside[0] = np.deg2rad(-80.0) if y <= 0 else np.deg2rad(80.0)   # 팬 -80 -> 집게 y +22 cm (왼쪽), +80 -> y -22 cm
                arm.move_to(np.clip(q_aside, arm.q_lo, arm.q_hi), hz=HZ, settle=1.0)   # 검출 전 정지
                cs, inl = [], []
                row = {"i": i, "target": [x, y], "release_grasp_point_m": p_rel.round(5).tolist(), "q_release": q_rel.round(5).tolist()}
                if real:
                    # 화면 저장(꼭짓점 클릭 보정용, scripts/calib_place_click.py) + 검출 한 번 (참고용)
                    t_fl = time.time()
                    while time.time() - t_fl < 0.5:
                        det.grab()
                    frs = [f for f in (det.grab() for _ in range(15)) if f is not None]
                    med = np.median(np.array(frs), 0).astype(np.uint8)
                    FRAME_DIR.mkdir(parents=True, exist_ok=True)
                    fpath = FRAME_DIR / f"frame_{i}.png"
                    cv2.imwrite(str(fpath), med)
                    row["frame"] = str(fpath.relative_to(PROJECT_ROOT))
                    det.tf.last_corners = None
                    r = det.tf.detect(med)
                    if r.corners_px is not None:
                        cs, inl = [r.corners_px], [r.n_inliers]
                        if det.T_robot_cam is not None:
                            xyz, _ = det.topface_on_table(r.corners_px)
                            row["det_robot_m"] = xyz.round(5).tolist()
                            row["det_minus_release_mm"] = ((xyz[:2] - p_rel[:2]) * 1000).round(2).tolist()
                else:
                    for _ in range(args.frames):
                        top = arm.env.obj_pos() + [0, 0, top_h - pl.rest_z]
                        pc = np.linalg.inv(T_rc_true) @ np.append(top, 1)
                        uv, _ = cv2.projectPoints(pc[None, :3], np.zeros(3), np.zeros(3), K, dist)
                        cs.append(np.repeat(uv.reshape(1, 2), 4, 0) + rng.normal(0, 0.3, (4, 2)))
                        inl.append(0)
                    row["true_obj_m"] = arm.env.obj_pos().round(5).tolist()
                if cs:
                    C = np.median(np.array(cs), 0)
                    ctr = det.quad_center(C) if real else C.mean(0)
                    row.update({"uv_center": ctr.round(3).tolist(), "corners_px": C.round(2).tolist(), "detected": len(cs),
                                "inliers_median": float(np.median(inl))})
                rows.append(row)
                print(f"[{i}] ({x * 100:.1f}, {y * 100:+.1f}) cm: 검출 {len(cs)}/{args.frames}, 놓은 파지점 {np.round(p_rel * 100, 2).tolist()} cm", flush=True)
                if i == len(TARGETS) - 1:
                    break
                arm.move_to(q_open, hz=HZ, settle=SETTLE)                  # 다시 홈 (다음 쥐기)
                save_partial(rows, real)
                if regrasp == "user":
                    hold = user_insert(False)
                    if hold is None:
                        raise RuntimeError(f"[{i}] 집게가 끝까지 닫혔습니다(상자 없음). 중단합니다.")
                    q = arm.read_q()
                    continue
                # 다시 집기 (로봇): 처음 목표가 아니라 실제로 놓은 위치(놓을 때 측정 순기구학)로
                rx, ry = float(p_rel[0]), float(p_rel[1])
                z_hov = pl.hover_z(rx, ry)
                q = pl.q_at(rx, ry, z_hov, GRIP_OPEN, q_rel)
                arm.move_to(q, hz=HZ, settle=SETTLE)
                q = pl.descend(rx, ry, z_hov, pl.rest_z + 0.02, GRIP_OPEN, q)
                sp = arm.speed_scale
                arm.speed_scale = sp * 0.4          # 마지막 2 cm는 천천히 (상자를 밀지 않게)
                try:
                    q = pl.q_at(rx, ry, pl.rest_z, GRIP_OPEN, q)
                    arm.move_to(q, hz=HZ)
                finally:
                    arm.speed_scale = sp
                hold = arm.grip_on_object(q)
                if hold is None:
                    raise RuntimeError(f"[{i}] 다시 집기 실패(상자 없음). 중단합니다.")
                q = pl.descend(rx, ry, pl.rest_z, z_hov, hold, np.append(q[:5], hold))
            arm.move_to(q_open, hz=HZ)
    except KeyboardInterrupt as e:
        print(f"\n[중단] {e}")
        if real:
            arm.hold()
    except Exception as e:  # noqa: BLE001
        print(f"\n[오류로 중단] {e}")
        if real:
            try:
                arm.hold()
            except Exception:  # noqa: BLE001
                pass
    finally:
        save_partial(rows, real)
        timing = arm.timing_summary()
        arm.shutdown()
        if det is not None:
            det.close()
    if args.check:
        ok_rows = [r for r in rows if "det_minus_release_mm" in r]
        if not ok_rows:
            print("[점검] 검출 실패. 상자의 무늬 면이 위인지, 조명, 카메라를 확인하세요.")
            return
        if args.check_regrasp:
            for r in ok_rows:
                print(f"[점검] {'사람이 넣은 상자' if r['i'] == 0 else '로봇이 다시 집은 상자'}: {r['det_minus_release_mm']} mm (크기 {np.linalg.norm(r['det_minus_release_mm']):.1f})")
            if ok_rows[-1]["i"] != 1:
                print("[점검] 2회째(로봇이 다시 집은 상자) 검출 실패 -> 판정하지 않음")
                return
        e = np.array(ok_rows[-1]["det_minus_release_mm"])
        lim = 4.0   # 외부 보정의 한 점 빼고 예측 오차 최대 3.7 mm
        verdict = "정상" if np.linalg.norm(e) <= lim else "어긋남: 받침대나 카메라가 움직였을 수 있음. 보정을 다시 하세요"
        print(f"[점검] 검출 위치 - 놓은 위치 = {e.tolist()} mm (크기 {np.linalg.norm(e):.1f} mm, 기준 {lim} mm) -> {verdict}")
        p = PROJECT_ROOT / "results/calib_checks.json"
        hist = json.loads(p.read_text()) if p.exists() else []
        hist.append({"date": time.strftime("%Y-%m-%d %H:%M"), "det_minus_release_mm": e.tolist(), "norm_mm": float(np.linalg.norm(e)),
                     "ok": bool(np.linalg.norm(e) <= lim), "release_grasp_point_m": ok_rows[-1]["release_grasp_point_m"],
                     **({"method": "check-regrasp", "user_insert_mm": ok_rows[0]["det_minus_release_mm"] if ok_rows[0]["i"] == 0 else None} if args.check_regrasp else {})})
        p.write_text(json.dumps(hist, indent=2, ensure_ascii=False))
        return
    rows_uv = [r for r in rows if "uv_center" in r]
    if real:
        print(f"화면 {sum('frame' in r for r in rows)}장 저장 ({FRAME_DIR}). 검출된 위치 {len(rows_uv)}개."
              f" 꼭짓점 클릭 보정(모든 run 합쳐서): .venv/bin/python scripts/calib_place_click.py")
    rows = rows_uv
    if len(rows) < 6:
        print(f"사용 가능한 위치 {len(rows)}개 (6개 이상 필요). 보정하지 않았습니다.")
        return
    if real:
        K, dist = det.K, det.dist
    P = np.array([[r["release_grasp_point_m"][0], r["release_grasp_point_m"][1], top_h] for r in rows])
    uv = np.array([r["uv_center"] for r in rows])
    T_rc = solve_extrinsics(P, uv, K, dist)
    res = plane_error_mm(T_rc, uv, P, K, dist)
    loo = []
    for k in range(len(rows)):
        m = np.arange(len(rows)) != k
        Tk = solve_extrinsics(P[m], uv[m], K, dist)
        loo.append(plane_error_mm(Tk, uv[k:k + 1], P[k:k + 1], K, dist)[0])
    loo = np.array(loo)
    out = {"T_robot_cam": T_rc.round(6).tolist(), "camera_position_robot_m": T_rc[:3, 3].round(4).tolist(),
           "residual_mm_per_point": np.linalg.norm(res, axis=1).round(2).tolist(),
           "residual_rms_mm": float(np.sqrt((res ** 2).sum(1).mean())), "residual_max_mm": float(np.linalg.norm(res, axis=1).max()),
           "loo_err_mm_per_point": np.linalg.norm(loo, axis=1).round(2).tolist(),
           "loo_rms_mm": float(np.sqrt((loo ** 2).sum(1).mean())), "loo_max_mm": float(np.linalg.norm(loo, axis=1).max()),
           "points_used": len(rows), "method": "place-and-retreat: 놓은 파지점(순기구학) <-> 윗면 중심 픽셀, 평면 PnP. 관절 오프셋 오차와 놓을 때 밀림이 섞임",
           "control_timing": timing, "busy_processes_at_start": busy0, "date": time.strftime("%Y-%m-%d %H:%M"),
           "mode": "real" if real else "dry-run"}
    if not real:
        out["true_camera_err_mm"] = float(np.linalg.norm(T_rc[:3, 3] - T_rc_true[:3, 3]) * 1000)
        out["true_rot_err_deg"] = float(np.degrees(np.arccos(np.clip((np.trace(T_rc_true[:3, :3].T @ T_rc[:3, :3]) - 1) / 2, -1, 1))))
        out["release_vs_true_obj_mm"] = [round(float(np.linalg.norm(np.array(r["true_obj_m"][:2]) - np.array(r["release_grasp_point_m"][:2])) * 1000), 2) for r in rows]
    if real:
        (PROJECT_ROOT / "configs/camera/extrinsics.yaml").write_text(yaml.safe_dump(
            {k: out[k] for k in ["T_robot_cam", "camera_position_robot_m", "residual_rms_mm", "loo_rms_mm", "points_used", "method", "date"]},
            sort_keys=False, allow_unicode=True))
    name = "place_calib.json" if real else "place_calib_dryrun.json"
    (PROJECT_ROOT / "results" / name).write_text(json.dumps({**out, "rows": rows}, indent=2, ensure_ascii=False))
    print(f"잔차 RMS {out['residual_rms_mm']:.2f} mm (최대 {out['residual_max_mm']:.2f}), 한 점 빼고 예측 RMS {out['loo_rms_mm']:.2f} mm "
          f"(최대 {out['loo_max_mm']:.2f}), 점 {len(rows)}개")
    print(f"제어 주기: {timing}")
    if not real:
        print(f"[dry-run] 카메라 위치 오차 {out['true_camera_err_mm']:.2f} mm, 회전 {out['true_rot_err_deg']:.3f} deg, "
              f"놓은 파지점 vs 실제 상자 중심 {out['release_vs_true_obj_mm']} mm")


class _Null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


if __name__ == "__main__":
    main()
