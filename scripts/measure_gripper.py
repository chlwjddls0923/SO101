"""집게 각도 세 상태 비교 (2026-12-02): (a) 완전히 열기 (b) 빈 집게 닫기 (c) 상자 쥐기. 실물과 시뮬을 같은 절차로.

배경: 첫 실물 시험에서 상자를 쥔 집게가 실물 9.3 deg, 시뮬 17 deg (약 8 deg 차이). 시뮬에서 집게 읽음값만 -8 deg 어긋나게 하면
C0-sysid 성공률 0.975 -> 0.075 (results/gripper_gap.md). 보정 전에 원인을 구분한다:
  세 상태가 모두 비슷하게 어긋남 -> 캘리브레이션 0점(관절 변환) 문제 -> 상수 오프셋
  (c)만 어긋남 -> 손가락(커버) 두께/눌림 같은 물리 차이

절차 (각 상태 3회):
  (a) 집게 목표 = 최대 열림, 1.5 s 뒤 20회 읽어 평균
  (b) 빈 집게를 천천히 닫음 (RealArm.grip_on_object와 같은 규칙: 막히면 막힌 각도 - 6 deg로 고정, 과부하 방지)
      -> 막힌 각도와 고정 후 각도를 기록
  (c) 상자를 집게에 넣고(실물: 사람이 넣음, 3.8 cm 폭이 날 사이, calib_place.py와 같음) 같은 규칙으로 닫음
팔은 처음에 홈 자세로 천천히 간 뒤 움직이지 않는다 (집게만 움직임).
시뮬(--dry-run): 같은 함수(RealArm sim). (c)는 중력을 끈 채 상자를 파지점에 놓고 닫는다 (시뮬 전용, 상자가 떨어지지 않게).
예: python scripts/measure_gripper.py --dry-run
    python scripts/measure_gripper.py --real
출력: results/gripper_states_{real|sim}.json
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

from envs.common import PROJECT_ROOT
from envs.real_robot import EStop, RealArm, busy_processes

HZ = 30.0
REPS = 3


def say(msg, real):
    print("[안내] " + msg, flush=True)
    if real:
        subprocess.Popen(["say", "-v", "Yuna", msg])


def read_avg(arm, n=20):
    qs = []
    for _ in range(n):
        qs.append(arm.read_q()[5])
        if not arm.sim:
            time.sleep(1 / HZ)
        else:
            arm.command(arm.last_cmd, 1 / HZ)
    return float(np.rad2deg(np.mean(qs))), float(np.rad2deg(np.std(qs)))


def close_and_read(arm, q_home):
    """grip_on_object와 같은 규칙으로 닫고 (막힌 각도, 고정 후 평균, 고정 목표)."""
    dt = 1 / HZ
    arm.new_segment()
    q = np.append(q_home[:5], arm.q_lo[5])
    hist, blocked = [], None
    t_end = time.time() + 8.0
    for _ in range(int(8.0 * HZ)):
        t0 = time.time()
        cmd = arm.command(q, dt)
        g = float(arm.read_q()[5])
        hist.append(g)
        if cmd[5] <= arm.q_lo[5] + 1e-6 and g <= arm.q_lo[5] + np.deg2rad(3):
            break
        k = int(0.3 * HZ)
        if len(hist) > k and abs(hist[-1] - hist[-1 - k]) < np.deg2rad(0.5) and cmd[5] < g - np.deg2rad(3):
            blocked = g
            break
        if not arm.sim:
            time.sleep(max(0.0, dt - (time.time() - t0)))
        if time.time() > t_end:
            break
    hold = max((blocked if blocked is not None else float(arm.read_q()[5])) - np.deg2rad(6.0), arm.q_lo[5])
    arm.move_to(np.append(q_home[:5], hold), hz=HZ, settle=1.5)
    m, s = read_avg(arm)
    return (None if blocked is None else float(np.rad2deg(blocked))), m, s, float(np.rad2deg(hold))


def sim_teacher_hold(r: int):
    """시뮬 (c): 실제 학습 환경(정합 동역학, DR 없음)에서 IK 교사가 상자를 집어 2 cm 이상 들었을 때의 집게 각도.
    상자를 손으로 넣는 실물 절차 대신 학습 때 실제로 쥐는 방식 그대로. 평가 위치 r번째부터 몇 곳 평균."""
    from envs.scripted import ScriptedPickPlace
    from envs.so101_pick_place import SO101PickPlaceEnv
    from envs.common import load_yaml
    env = SO101PickPlaceEnv("configs/dr/c0.yaml")
    sp = ScriptedPickPlace(env)
    pos = [(p["x"], p["y"]) for p in load_yaml("configs/eval_positions.yaml")["positions"]]
    vals, cmds = [], []
    for x, y in pos[r::REPS]:
        env.reset(seed=0, options={"object_xy": (x, y)})
        sp.reset()
        rest = env.obj_pos()[2]
        for _ in range(env.max_steps):
            env.step(sp.teacher())
            if env.obj_pos()[2] - rest > 0.02:
                vals.append(env._q_reported()[5])
                cmds.append(env.target[5])
                break
    return None, float(np.rad2deg(np.mean(vals))), float(np.rad2deg(np.std(vals))), float(np.rad2deg(np.mean(cmds)))


def sim_insert_box(arm):
    """시뮬 (c): 중력을 끄고 상자를 집게 파지점에 날 방향으로 3.8 cm 폭이 오게 놓는다."""
    e = arm.env
    m, d = e.model, e.data
    m.opt.gravity[:] = 0.0
    mujoco.mj_forward(m, d)
    gp = d.site_xpos[e.grasp_site].copy()
    R = d.site_xmat[e.grasp_site].reshape(3, 3)
    best = None
    for yaw in (0.0, np.pi / 2):   # 상자 x축(3.8 cm)을 집게 쪽 축에 맞추는 두 후보 중 처음 닿는 각도가 큰 쪽
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (R @ Rz).ravel())
        best = best or []
        best.append(quat)
    return gp, best


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--real", action="store_true")
    ap.add_argument("--speed", type=float, default=0.5)
    args = ap.parse_args()
    real = args.real
    if real:
        busy = busy_processes()
        if busy:
            raise SystemExit("학습/수집이 실행 중입니다:\n  " + "\n  ".join(busy))
    arm = RealArm(sim=not real, speed_scale=args.speed)
    q_home = np.array(arm.task["control"]["home_qpos"], float)
    q_home = np.clip(q_home, arm.q_lo, arm.q_hi)
    print(f"팔: 홈 자세 {np.round(np.rad2deg(q_home[:5]), 1).tolist()} deg 로 천천히 이동 후 고정. 이후 집게만 움직임.")
    print(f"집게 범위(시뮬 기준) {np.rad2deg(arm.q_lo[5]):.1f} ~ {np.rad2deg(arm.q_hi[5]):.1f} deg. 상태마다 {REPS}회")
    if real and input("\n실물 팔로워를 움직입니다. Enter (취소: q): ").strip().lower() == "q":
        return
    out = {"date": time.strftime("%Y-%m-%d %H:%M"), "mode": "real" if real else "sim", "a_open": [], "b_empty_close": [], "c_box": []}
    arm.connect()
    try:
        with (EStop() if real else _Null()) as es:
            arm.estop = es if real else None
            arm.move_to(np.append(q_home[:5], arm.q_hi[5]), hz=HZ, settle=0.5)
            for r in range(REPS):
                # (a) 완전히 열기
                arm.move_to(np.append(q_home[:5], arm.q_hi[5]), hz=HZ, settle=1.5)
                m, s = read_avg(arm)
                out["a_open"].append({"cmd_deg": float(np.rad2deg(arm.q_hi[5])), "meas_deg": m, "std_deg": s})
                print(f"[{r + 1}/{REPS}] (a) 열기: 명령 {np.rad2deg(arm.q_hi[5]):.1f}, 측정 {m:.2f} deg", flush=True)
                # (b) 빈 집게 닫기
                blk, m, s, hold = close_and_read(arm, q_home)
                out["b_empty_close"].append({"blocked_deg": blk, "hold_cmd_deg": hold, "meas_deg": m, "std_deg": s})
                print(f"[{r + 1}/{REPS}] (b) 빈 집게 닫기: 막힌 각도 {blk}, 고정 목표 {hold:.1f}, 측정 {m:.2f} deg", flush=True)
                arm.move_to(np.append(q_home[:5], arm.q_hi[5]), hz=HZ, settle=0.5)
            for r in range(REPS):
                # (c) 상자 쥐기
                arm.move_to(np.append(q_home[:5], arm.q_hi[5]), hz=HZ, settle=0.5)
                if real:
                    say("상자를 세워서 무늬 면을 위로, 짧은 변 3.8센티가 날 사이에 오게, 안쪽 끝까지 넣고 손을 떼지 말고 받쳐 주세요. 10초 뒤 닫힙니다", real)
                    time.sleep(10)
                    blk, m, s, hold = close_and_read(arm, q_home)
                else:
                    blk, m, s_, hold = sim_teacher_hold(r)
                    s = s_
                out["c_box"].append({"blocked_deg": blk, "hold_cmd_deg": hold, "meas_deg": m, "std_deg": s})
                print(f"[{r + 1}/{REPS}] (c) 상자 쥐기: 막힌 각도 {blk}, 고정 목표 {hold:.1f}, 측정 {m:.2f} deg", flush=True)
                if real:
                    say("상자를 잡아 주세요. 5초 뒤 집게가 열립니다", real)
                    time.sleep(5)
                arm.move_to(np.append(q_home[:5], arm.q_hi[5]), hz=HZ, settle=0.5)
    finally:
        arm.shutdown()
    f = lambda L, k: [x[k] for x in L]
    summ = {k: {"meas_mean_deg": float(np.mean(f(out[k], "meas_deg"))),
                "blocked_mean_deg": (float(np.mean([b for b in f(out[k], "blocked_deg") if b is not None])) if k != "a_open" and any(b is not None for b in f(out[k], "blocked_deg")) else None)}
            for k in ("a_open", "b_empty_close", "c_box")}
    out["summary"] = summ
    p = PROJECT_ROOT / f"results/gripper_states_{out['mode']}.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(summ, indent=2, ensure_ascii=False))


class _Null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


if __name__ == "__main__":
    main()
