"""실물 평가 (B-6): 조건별 정책을 평가 위치 20곳에서 zero-shot으로 실행하고 카메라 기준으로 성공을 판정한다.

- 순서: 위치 0..19마다 조건 순서를 섞음(시드 고정). 이미 기록된 시행은 건너뜀(이어하기)
- 한 시행: 배치 화면(윤곽이 초록이면 창에서 스페이스) -> 시작 검출 기록 -> 홈에서 30 Hz 정책 실행(최대 20 s)
          -> 팔을 위로 빼고 옆으로 비킴 -> 최종 검출 -> 자동 판정 -> 터미널에서 확인(Enter) 또는 수정
- 관측: 시뮬과 같은 13차원 (관절각 6 + 집게 열림 1 + 상자 위치 3 + 목표 3). 상자 위치 = 상단 카메라 검출(5프레임 중앙값),
        상자를 쥐고 있으면 파지점(순기구학). 팔이 상자를 가리면 마지막 검출값
- 성공: 최종 검출 위치가 목표 +-2 cm(축별) + 집게 열림 + 도중에 쥔 채 1 cm 이상 들어 올림 (시뮬과 같은 기준)
- 실패 유형: envs/failure.py와 같은 순서(도달 -> 파지 -> 낙하 -> 기타). 실물에서는 실제 위치를 모르므로 '인식' 유형은
        자동 판정하지 않는다(카메라 검출을 기준값으로 씀). 한계로 기록
- 비상정지: 터미널이나 카메라 창에서 아무 키. 그 시행은 중단으로 기록하고 다시 할 수 있다
예: python scripts/eval_real.py --dry-run --conds C0sysid --positions 0 7 19     # 시뮬로 절차 검증 (로봇/카메라 없음)
    python scripts/eval_real.py --real --conds C0sysid --positions 7 12           # 첫 실물 시험 (실행 전 설명/확인 필수)
    python scripts/eval_real.py --real                                            # 본 평가 (4조건 x 20곳)
출력: results/real_eval/trials.csv (커밋), data/real_eval/*.npz (시행별 기록, 커밋 안 함)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import termios
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from envs.common import PROJECT_ROOT, load_yaml
from envs.failure import classify_failure
from envs.policy import PolicyRunner
from envs.real_robot import EStop, RealArm, busy_processes
from envs.scripted import IKSolver
from envs.so101_pick_place import SO101PickPlaceEnv

HZ = 30.0
CONDS = ["C0raw", "C0sysid", "C1", "C2"]
OUT_CSV = PROJECT_ROOT / "results/real_eval/trials.csv"
OUT_NPZ = PROJECT_ROOT / "data/real_eval"


def pick_seed(cond: str, prefix: str = "BCcond") -> Path | None:
    """검증 롤아웃 성공률이 중앙값인 시드 (동률이면 번호가 작은 쪽). prefix: BCcond(v2) / BCcond3(v3, 실물 관측 방식 학습)."""
    root = PROJECT_ROOT / "checkpoints" / f"{prefix}_{cond}"
    dirs = sorted(p for p in root.glob("seed*") if (p / "final.zip").exists())
    if not dirs:
        return None
    vals = [json.loads((d / "train_meta.json").read_text())["selected"]["val_rollout_success"] for d in dirs]
    med = float(np.median(vals))
    k = int(np.argmin([abs(v - med) + 1e-6 * int(d.name[4:]) for v, d in zip(vals, dirs)]))
    return dirs[k]


def say(msg, real):
    print("[안내] " + msg, flush=True)
    if real:
        subprocess.Popen(["say", "-v", "Yuna", msg])


class CamWorker:
    """카메라 읽기 + 검출을 별도 스레드에서 계속 돌려 제어 루프(30 Hz)를 막지 않는다."""

    def __init__(self, det):
        self.det = det
        self.lock = threading.Lock()
        self.gp, self.holding = None, False
        self.latest, self.frame, self.n = None, None, 0
        self.run = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.run:
            img = self.det.grab()
            if img is None:
                continue
            with self.lock:
                gp, holding = self.gp, self.holding
            d = self.det.detect(img, grasp_point=gp, gripper_closed=holding)
            with self.lock:
                self.latest, self.frame, self.n = d, img, self.n + 1

    def set_state(self, gp, holding):
        with self.lock:
            self.gp, self.holding = gp, holding

    def get(self):
        with self.lock:
            return self.latest, self.frame, self.n

    def reset(self):
        with self.lock:
            self.det.last, self.det.hist = None, []
            self.det.tf.last_corners = None
            self.latest, self.gp, self.holding = None, None, False

    def fresh(self, n=15, timeout=4.0):
        """새 검출 n개(카메라로 직접 본 것만)의 중앙값. 못 보면 None."""
        self.reset()
        xs, ys, t0, last_n = [], [], time.time(), -1
        while len(xs) < n and time.time() - t0 < timeout:
            d, _, k = self.get()
            if d is not None and k != last_n and d.source == "camera":
                xs.append(d.xyz.copy()); ys.append(d.yaw)
            last_n = k
            time.sleep(0.01)
        if len(xs) < 3:
            return None, None
        return np.median(xs, 0), float(np.angle(np.mean(np.exp(2j * np.array(ys)))) / 2)

    def close(self):
        self.run = False
        time.sleep(0.1)
        self.det.close()


class SimCam:
    """--dry-run: 시뮬 상태를 검출값으로 (절차 검증용)."""

    def __init__(self, arm):
        self.arm = arm

    def set_state(self, gp, holding):
        pass

    def reset(self):
        pass

    def get(self):
        from envs.perception import Detection
        return Detection(self.arm.env.obj_pos(), 0.0, "camera", time.time()), None, 0

    def fresh(self, n=15, timeout=4.0):
        return self.arm.env.obj_pos(), 0.0

    def close(self):
        pass


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--real", action="store_true")
    ap.add_argument("--conds", nargs="+", default=CONDS)
    ap.add_argument("--positions", nargs="+", type=int, default=None, help="평가 위치 id (기본: 0~19 전부)")
    ap.add_argument("--round", type=int, default=1, help="같은 (위치, 조건)을 다시 할 때 2, 3 ...")
    ap.add_argument("--speed", type=float, default=0.5, help="속도 배율. 0.5 = 관절당 30 deg/s = 정책 최대 속도")
    ap.add_argument("--order-seed", type=int, default=2026)
    ap.add_argument("--allow-load", action="store_true")
    ap.add_argument("--policy-prefix", default="BCcond", help="BCcond(v2) 또는 BCcond3(v3, 실물 관측 방식으로 학습)")
    ap.add_argument("--tag", default="", help="출력 파일 접미사 (시험용: _test)")
    args = ap.parse_args()
    real = args.real
    if real and not args.allow_load and busy_processes():
        raise SystemExit("학습/수집이 실행 중입니다. 끝난 뒤 실행하세요:\n  " + "\n  ".join(busy_processes()))
    out_csv = OUT_CSV.with_name(f"trials{args.tag}{'' if real else '_dryrun'}.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    OUT_NPZ.mkdir(parents=True, exist_ok=True)

    task = load_yaml("configs/task.yaml")
    env0 = SO101PickPlaceEnv("configs/dr/c0.yaml")
    rest_z, goal_pos, goal_xy = env0.rest_z, env0.goal_pos.copy(), env0.goal_xy.copy()
    max_delta = env0.max_delta.copy()
    closed_max, open_min = task["failure"]["gripper_closed_max"], task["success"]["gripper_open_min"]
    tol_xy, lift_req = task["success"]["tol_xy"], task["success"]["require_lift_m"]
    max_steps = env0.max_steps
    home = np.array(task["control"]["home_qpos"], float)
    positions = {p["id"]: (p["x"], p["y"]) for p in load_yaml("configs/eval_positions.yaml")["positions"]}
    pos_ids = args.positions if args.positions is not None else sorted(positions)

    pols = {}
    for c in args.conds:
        d = pick_seed(c, args.policy_prefix)
        if d is None:
            print(f"[skip] {c}: 체크포인트 없음 (checkpoints/{args.policy_prefix}_{c})")
            continue
        pols[c] = (d.name, PolicyRunner(d))
        print(f"[policy] {c}: {d.parent.name}/{d.name}")
    # 시행 순서: 위치마다 조건을 섞음 (시드 고정, 위치 id에만 의존해 이어하기에도 같은 순서)
    trials = []
    for pid in pos_ids:
        order = list(np.random.default_rng(args.order_seed + pid).permutation(sorted(pols)))
        trials += [(pid, c) for c in order]
    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    done_keys = set(zip(done.pos_id, done.cond, done["round"])) if len(done) else set()
    todo = [(p, c) for p, c in trials if (p, c, args.round) not in done_keys]
    print(f"시행 {len(trials)}개 중 남은 것 {len(todo)}개 (기록: {out_csv})")
    if not todo:
        return

    arm = RealArm(sim=not real, speed_scale=args.speed)
    ik = IKSolver(env0.model, env0.joint_names)
    ik.lo, ik.hi = np.maximum(ik.lo, arm.q_lo[:5]), np.minimum(ik.hi, arm.q_hi[:5])
    if real:
        import cv2
        from envs.perception import CubeDetector
        from place_overlay import Overlay
        det = CubeDetector()
        ov = Overlay(det.K, det.dist, det.T_robot_cam)
        cam = CamWorker(det)
        if input(f"\n실물 팔로워로 {len(todo)}개 시행을 실행합니다 (속도 x{args.speed}). Enter (취소: q): ").strip().lower() == "q":
            cam.close()
            return
    busy0 = busy_processes()
    arm.connect()
    if not real:
        cam = SimCam(arm)
    q_home = home.copy()
    rows = []
    try:
        arm.move_to(q_home, hz=HZ, settle=0.3)
        for ti, (pid, cond) in enumerate(todo):
            x, y = positions[pid]
            seed_name, pol = pols[cond]
            print(f"\n=== [{ti + 1}/{len(todo)}] 위치 {pid} ({x * 100:.0f}, {y * 100:+.0f}) cm, 조건 {cond} ===", flush=True)
            # ---------- 배치 ----------
            if real:
                cam.reset()
                win = "eval_real: place the box (space: start, q: quit)"
                key = -1
                while True:
                    d, frame, _ = cam.get()
                    if frame is None:
                        time.sleep(0.02)
                        continue
                    img, ok = ov.draw(frame.copy(), pid, None if d is None or d.source != "camera" else d.xyz,
                                      None if d is None or d.source != "camera" else d.yaw)
                    cv2.imshow(win, img)
                    key = cv2.waitKey(20) & 0xFF
                    if key == ord("q") or (key == ord(" ") and ok) or key == ord("f"):   # f: 초록이 아니어도 강제 시작
                        break
                if key == ord("q"):
                    break
            else:
                import mujoco
                e = arm.env
                e.reset(seed=90_000 + pid, options={"object_xy": (x, y)})
                e.target = e._q_true()
                arm.last_cmd = None
            start_xyz, start_yaw = cam.fresh()
            if start_xyz is None:
                print("  시작 검출 실패 -> 이 시행은 건너뜀")
                continue
            place_err = (start_xyz[:2] - [x, y]) * 1000
            # ---------- 정책 실행 ----------
            log = {k: [] for k in ["t", "q", "target", "action", "obj", "source", "gp", "loop_ms"]}
            target = arm.read_q()
            arm.last_cmd = target.copy()
            arm.new_segment()
            held_ever = raised_ever = False
            released_at, status, note = None, "timeout", ""
            estop_cm = EStop() if real else None
            try:
                if estop_cm:
                    arm.estop = estop_cm.__enter__()
                t_ep = time.perf_counter()
                for step in range(max_steps):
                    t0 = time.perf_counter()
                    q = arm.read_q()
                    gp = arm.grasp_point(q)
                    # 쥐고 있음: 닫힘 범위인데 완전히 닫히지 못하고 명령보다 덜 닫힘 (상자가 날 사이에 있음)
                    holding = bool(q[5] <= closed_max and q[5] > np.deg2rad(4.0) and target[5] < q[5] - np.deg2rad(3.0))
                    cam.set_state(gp, holding)
                    d, _, _ = cam.get()
                    obj = d.xyz if d is not None and d.xyz is not None else start_xyz
                    src = d.source if d is not None else "none"
                    if not real and holding:
                        src = "fk_hold"
                    obs = env0.build_obs(q, obj, goal_pos, closed_max, open_min)
                    a = np.clip(pol(obs), -1, 1)
                    target = np.clip(target + a * max_delta, arm.q_lo, arm.q_hi)
                    arm.command(target, 1 / HZ, q_meas=q)
                    held_ever |= holding
                    if holding and gp[2] - rest_z >= lift_req:
                        raised_ever = True
                    for k, v in zip(log, [time.perf_counter() - t_ep, q, target.copy(), a, np.array(obj), src, gp, 0.0]):
                        log[k].append(v)
                    # 종료 조건
                    in_zone = bool(np.all(np.abs(np.array(obj)[:2] - goal_xy) <= tol_xy))
                    if raised_ever and q[5] >= open_min and in_zone and src == "camera":
                        status = "success_online"
                        break
                    if held_ever and not holding and q[5] >= open_min:
                        released_at = released_at or step
                        if step - released_at >= int(1.0 * HZ):
                            status = "released"
                            break
                    if real:
                        if cv2.waitKey(1) & 0xFF != 255:
                            raise KeyboardInterrupt("E-STOP (카메라 창 키)")
                        dt_used = time.perf_counter() - t0
                        time.sleep(max(0.0, 1 / HZ - dt_used))
                    log["loop_ms"][-1] = (time.perf_counter() - t0) * 1000
            except KeyboardInterrupt as ex:
                status, note = "estop", str(ex)
                print(f"  [중단] {ex}")
                if real:
                    arm.hold()
            except RuntimeError as ex:
                status, note = "safety", str(ex)
                print(f"  [안전 검사] {ex}")
                if real:
                    arm.hold()
            finally:
                if estop_cm:
                    estop_cm.__exit__(None, None, None)
                    arm.estop = None
            ep_time = log["t"][-1] if log["t"] else 0.0
            # ---------- 뒤처리: 쥐고 있으면 사람이 받고, 위로 빼고, 옆으로 비킴 ----------
            if status == "estop" and real:
                termios.tcflush(sys.stdin, termios.TCIFLUSH)
                if input("  비상정지. 계속하려면 Enter, 끝내려면 q: ").strip().lower() == "q":
                    break
            q_now = arm.read_q()
            arm.last_cmd = q_now.copy()
            still_holding = bool(q_now[5] <= closed_max and q_now[5] > np.deg2rad(4.0))
            if still_holding and arm.grasp_point(q_now)[2] - rest_z > 0.01:
                say("상자를 손으로 받치세요. 3초 뒤 집게가 열립니다", real)
                t_end = time.time() + (3 if real else 0)
                while time.time() < t_end:
                    arm.command(q_now, 1 / HZ)
                    time.sleep(1 / HZ)
            arm.move_to(np.append(q_now[:5], 1.0), hz=HZ, settle=0.3)
            gp = arm.grasp_point(arm.read_q())
            try:   # 위로 5 cm (상자를 치지 않게), 관절 한계 안에서 되는 만큼
                q_up = np.append(ik.solve(gp + [0, 0, 0.05], arm.read_q()[:5]), 1.0)
                arm.move_to(np.clip(q_up, arm.q_lo, arm.q_hi), hz=HZ, settle=0.2)
            except Exception:  # noqa: BLE001
                pass
            arm.move_to(q_home, hz=HZ, settle=0.2)
            q_aside = q_home.copy()
            q_aside[0] = np.deg2rad(80.0)       # 목표(y +16 cm) 반대쪽으로 비킴 (집게 y -22 cm)
            arm.move_to(np.clip(q_aside, arm.q_lo, arm.q_hi), hz=HZ, settle=0.5)
            final_xyz, _ = cam.fresh()
            arm.move_to(q_home, hz=HZ, settle=0.2)
            # ---------- 판정 ----------
            q_end = np.array(log["q"][-1]) if log["q"] else q_now
            in_zone_final = final_xyz is not None and bool(np.all(np.abs(final_xyz[:2] - goal_xy) <= tol_xy))
            success = bool(in_zone_final and raised_ever and status not in ("estop", "safety"))
            ftype = None
            if not success and log["q"]:
                obj_est = np.array(log["obj"])
                fcfg = dict(task["failure"], tol_xy=tol_xy, perception_err_m=1e9)   # 인식 유형은 실물에서 자동 판정하지 않음
                ftype = classify_failure(False, obj_est, obj_est, np.array(log["gp"]), np.array(log["q"])[:, 5], goal_xy, rest_z, 1 / HZ, fcfg)
            dmin = float(np.min(np.linalg.norm(np.array(log["gp"]) - np.array(log["obj"]), axis=1))) if log["gp"] else np.nan
            loop = np.array(log["loop_ms"][1:]) if len(log["loop_ms"]) > 2 else np.array([np.nan])
            row = {"pos_id": pid, "cond": cond, "round": args.round, "policy": f"{args.policy_prefix}_{cond}/{seed_name}", "x": x, "y": y,
                   "start_x": float(start_xyz[0]), "start_y": float(start_xyz[1]),
                   "start_yaw_deg": float(np.degrees(start_yaw)), "place_err_x_mm": float(place_err[0]), "place_err_y_mm": float(place_err[1]),
                   "status": status, "success_auto": success, "success": success, "failure_type": ftype or "",
                   "held_ever": bool(held_ever), "raised_ever": bool(raised_ever),
                   "final_x": float(final_xyz[0]) if final_xyz is not None else np.nan,
                   "final_y": float(final_xyz[1]) if final_xyz is not None else np.nan,
                   "final_err_mm": float(np.linalg.norm(final_xyz[:2] - goal_xy) * 1000) if final_xyz is not None else np.nan,
                   "min_grasp_obj_dist_mm": dmin * 1000, "time_s": float(ep_time) if real else len(log["q"]) / HZ, "steps": len(log["q"]),
                   "min_grasp_height_mm": float(np.min(np.array(log["gp"])[:, 2]) * 1000) if log["gp"] else np.nan,
                   "max_cmd_lead_deg": float(np.rad2deg(np.max(np.abs(np.array(log["target"])[:, :5] - np.array(log["q"])[:, :5])))) if log["q"] else np.nan,
                   "loop_ms_mean": float(np.nanmean(loop)), "loop_ms_max": float(np.nanmax(loop)),
                   "frac_camera": float(np.mean(np.array(log["source"]) == "camera")) if log["source"] else np.nan,
                   "frac_fk_hold": float(np.mean(np.array(log["source"]) == "fk_hold")) if log["source"] else np.nan,
                   "note": note, "speed": args.speed, "busy": len(busy0), "mode": "real" if real else "dry-run",
                   "date": time.strftime("%Y-%m-%d %H:%M:%S")}
            print(f"  결과: {'성공' if success else '실패 (' + (ftype or status) + ')'} | 상태 {status}, 들어 올림 {raised_ever}, "
                  f"최종 오차 {row['final_err_mm']:.0f} mm, 파지점-상자 최소 {dmin * 1000:.0f} mm, {ep_time:.1f} s, "
                  f"루프 {row['loop_ms_mean']:.1f}/{row['loop_ms_max']:.0f} ms", flush=True)
            if real:
                termios.tcflush(sys.stdin, termios.TCIFLUSH)
                ans = input("  Enter: 그대로 기록 | s: 성공으로 | f <유형>: 실패로(reach/grasp/drop/other/perception) | r: 이 시행 버리고 다시 | q: 종료 > ").strip().lower()
                if ans == "r":
                    todo.append((pid, cond))
                    continue
                if ans == "q":
                    break
                if ans == "s":
                    row.update(success=True, failure_type="", note=(note + " 사람이 성공으로 수정").strip())
                elif ans.startswith("f"):
                    row.update(success=False, failure_type=(ans.split() + ["other"])[1] if len(ans.split()) > 1 else (ftype or "other"),
                               note=(note + " 사람이 실패로 수정").strip())
            rows.append(row)
            name = f"r{args.round}_pos{pid:02d}_{cond}_{time.strftime('%m%d_%H%M%S')}{'' if real else '_dryrun'}"
            np.savez_compressed(OUT_NPZ / f"{name}.npz", **{k: np.array(v) for k, v in log.items()})
            row["log"] = name
            allr = pd.concat([done, pd.DataFrame(rows)]) if len(done) else pd.DataFrame(rows)
            allr.to_csv(out_csv, index=False)
    finally:
        try:
            arm.shutdown()
        finally:
            cam.close()
    if rows:
        df = pd.DataFrame(rows)
        print("\n이번 실행 요약 (성공/시행):")
        print(df.groupby("cond").success.agg(["sum", "count"]).to_string())


if __name__ == "__main__":
    main()
