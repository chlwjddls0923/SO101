"""4-3 사전 정합: 같은 관절 명령 궤적을 시뮬과 실물에서 재생하고 관절별 추종 오차(RMSE, deg)와 지연(ms)을 비교한다.

궤적 (시뮬 관절 기준, 시작 자세 Q0 주변):
  sine_seq   : 관절을 하나씩 15도, 0.25 Hz, 2주기
  sine_all   : 6관절 동시 10도, 0.5 Hz, 4주기
  sine_large : 2~4번(어깨/팔꿈치/손목) 동시 20도, 0.15 Hz, 2주기 (중력 부하)
  pickplace  : IK 규칙 정책이 시뮬(C0)에서 낸 관절 목표 (큐브 없이 재생)
  pickplace_high : pickplace와 같되 모든 목표 높이 +1.5 cm (100% 속도용, 집게 끝 최저 약 2 cm)
  sine_large_hold : 상자를 쥔 채 2~4번 동시 8도 (집게를 열고 10초 대기 -> 2초 동안 닫기 -> 사인파). 파지점 7 cm 이상
속도: speed_scale만큼 시간을 늘린다(0.25면 4배 느리게). 명령 열은 속도 제한을 미리 적용해 시뮬/실물에 똑같이 보낸다.

예:
  python scripts/replay_compare.py --dry-run --speed 0.25            # 실물 대신 시뮬로 전체 절차 검증 (로봇 안 움직임)
  python scripts/replay_compare.py --real --speed 0.25 --traj sine_seq   # 실물 (실행 전 설명/확인 필수)
출력: results/replay/{traj}_{speed}_{real|dryrun}.npz, 표준 출력에 관절별 RMSE/지연
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np

from envs.common import PROJECT_ROOT
from envs.real_robot import NAMES, EStop, RealArm
from envs.so101_pick_place import SO101PickPlaceEnv

HZ = 30.0
Q0 = np.array([0.0, -0.8, 0.6, 0.9, 0.0, 0.8])   # 정합 시작 자세: 파지점 높이 15.2 cm, 반경 26 cm (관절 하나 ±25도에도 5 cm 이상)


def base_traj(name: str) -> np.ndarray:
    """100% 속도 기준 명령 궤적 (T, 6), 30 Hz."""
    def sine(amp_deg, f, cycles, mask):
        t = np.arange(0, cycles / f, 1 / HZ)
        s = np.deg2rad(amp_deg) * np.sin(2 * np.pi * f * t)
        return Q0 + np.outer(s, mask)
    if name == "sine_seq":
        return np.vstack([sine(15, 0.25, 2, np.eye(6)[j]) for j in range(6)])
    if name == "sine_all":
        return sine(10, 0.5, 4, np.ones(6))
    if name == "sine_large":
        return sine(20, 0.15, 2, np.array([0, 1, 1, 1, 0, 0.0]))
    if name == "sine_large_hold":
        # 상자를 쥔 상태의 중력 부하 비교: 앞 2초 동안 집게를 닫고(상자에 닿으면 멈춤), 이후 sine_large (집게 닫힘 유지)
        base = sine(8, 0.15, 2, np.array([0, 1, 1, 1, 0, 0.0]))   # 상자(높이 6 cm)가 테이블에 닿지 않게 진폭 8도
        base[:, 5] = 0.0
        close = np.linspace(Q0, np.append(Q0[:5], 0.0), 60)
        return np.vstack([close, base])
    if name in ("pickplace", "pickplace_high"):
        from envs.scripted import ScriptedPickPlace
        env = SO101PickPlaceEnv("configs/dr/c0.yaml", task_config="configs/task_raw.yaml")   # 정합 때 쓴 궤적 그대로 고정
        sp = ScriptedPickPlace(env, z_offset=0.015 if name == "pickplace_high" else 0.0)
        obs, _ = env.reset(seed=0, options={"object_xy": (0.20, 0.0)})
        sp.reset()
        out = []
        while True:
            obs, r, te, tr, info = env.step(sp(obs))
            out.append(env.target.copy())
            if te or tr:
                break
        q = np.array(out)
        return np.vstack([np.linspace(Q0, q[0], 60), q])     # Q0에서 2초 동안 시작점으로
    raise ValueError(name)


def make_commands(name: str, speed: float, arm: RealArm) -> np.ndarray:
    q = base_traj(name)
    T = len(q)
    t_new = np.arange(0, (T - 1) / speed + 1e-9, 1.0)        # 시간을 1/speed 배로 늘림
    q = np.stack([np.interp(t_new * speed, np.arange(T), q[:, j]) for j in range(6)], 1)
    q = np.clip(q, arm.q_lo, arm.q_hi)
    step = arm.max_step(1 / HZ)                               # 속도 제한을 미리 적용 (시뮬/실물 같은 명령)
    out = [q[0]]
    for k in range(1, len(q)):
        out.append(out[-1] + np.clip(q[k] - out[-1], -step, step))
    cmds = np.array(out)
    if name.endswith("_hold"):   # 쥔 물체는 안전 검사가 모르므로 파지점 최저 7 cm를 따로 요구
        hmin = min(arm.grasp_point(c)[2] for c in cmds)
        if hmin < 0.07:
            raise RuntimeError(f"궤적 {name}: 물체를 쥔 상태에서 파지점 {hmin * 100:.1f} cm < 7 cm")
    for k, c in enumerate(cmds):
        why = arm.check(c, cmds[k - 1] if k else None)
        if why:
            raise RuntimeError(f"궤적 {name} 스텝 {k}: {why}")
    return cmds


def run_sim(cmds: np.ndarray, kp_scale=1.0, delay_s=0.0, fric_scale=1.0, payload_kg=0.0, force_scale=1.0) -> np.ndarray:
    # kp_scale/fric_scale은 Menagerie 기본값(정합 전, configs/task_raw.yaml) 대비 배율
    env = SO101PickPlaceEnv(task_config="configs/task_raw.yaml", dr_config={"name": "A", "params": {
        "kp_scale": {"type": "constant", "value": kp_scale, "unit": "scale"},
        "control_delay": {"type": "constant", "value": delay_s * 1000, "unit": "ms"}}})
    env.reset(seed=0, options={"object_xy": (0.35, -0.25)})
    m, d = env.model, env.data
    m.dof_frictionloss[env.dadr] = env._fric0 * fric_scale if hasattr(env, "_fric0") else m.dof_frictionloss[env.dadr] * fric_scale
    if force_scale != 1.0:   # 실물 Torque_Limit(몸체 600/1000)에 해당하는 모터 힘 상한 배율 (그리퍼 제외)
        m.actuator_forcerange[env.act_ids[:5]] *= force_scale
    if payload_kg > 0:   # 쥔 물체 질량을 그리퍼 바디의 파지점 위치에 더함 (질량 중심 이동 포함)
        b = m.body("gripper").id
        site_local = m.site_pos[m.site("grasp_point").id]
        m0 = m.body_mass[b]
        m.body_ipos[b] = (m.body_ipos[b] * m0 + site_local * payload_kg) / (m0 + payload_kg)
        m.body_mass[b] = m0 + payload_kg
        mujoco.mj_setConst(m, d)
    d.qpos[env.qadr] = cmds[0]
    d.qvel[:] = 0
    d.ctrl[env.act_ids] = cmds[0]
    env.ctrl_queue.clear()
    env.ctrl_queue.extend([cmds[0].copy()] * env.delay_steps)
    mujoco.mj_forward(m, d)
    meas = []
    for c in cmds:
        for _ in range(env.n_substeps):
            env.ctrl_queue.append(c)
            d.ctrl[env.act_ids] = env.ctrl_queue.popleft()
            mujoco.mj_step(m, d)
        meas.append(d.qpos[env.qadr].copy())
    return np.array(meas)


def run_arm(arm: RealArm, cmds: np.ndarray, insert_wait: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    print(f"[move] 시작 자세로 천천히 이동 (최대 {np.rad2deg(arm.max_step(1)):.0f} deg/s)", flush=True)
    arm.move_to(cmds[0])
    if insert_wait > 0:
        import subprocess
        msg = f"상자를 집게 사이에 넣고 손을 떼세요. {insert_wait:.0f}초 뒤 집게가 닫힙니다"
        print("[hold] " + msg, flush=True)
        if not arm.sim:
            subprocess.Popen(["say", "-v", "Yuna", msg])
        t_end = time.time() + insert_wait
        while time.time() < t_end:
            arm.command(cmds[0], 1 / HZ)
            if not arm.sim:
                time.sleep(1 / HZ)
    meas, ts = [], []
    dt = 1 / HZ
    t_start = time.time()
    for k, c in enumerate(cmds):
        arm.command(c, dt)
        meas.append(arm.read_q())
        ts.append(time.time() - t_start)
        if not arm.sim or arm.realtime:
            time.sleep(max(0.0, t_start + (k + 1) * dt - time.time()))
    return np.array(meas), np.array(ts)


def delay_ms(cmd: np.ndarray, meas: np.ndarray, dt=1 / HZ, max_ms=300) -> float:
    """명령 대비 측정의 시간 지연 (1 ms 해상도 교차상관). 움직임이 작으면 nan."""
    if np.ptp(cmd) < np.deg2rad(3):
        return float("nan")
    t = np.arange(len(cmd)) * dt
    tf = np.arange(0, t[-1], 0.001)
    c, m = np.interp(tf, t, cmd), np.interp(tf, t, meas)
    best, best_e = 0, np.inf
    for lag in range(0, max_ms + 1):
        e = np.mean((c[:len(c) - lag] - m[lag:]) ** 2) if lag else np.mean((c - m) ** 2)
        if e < best_e:
            best, best_e = lag, e
    return float(best)


def metrics(cmds, meas) -> dict:
    err = np.rad2deg(meas - cmds)
    return {"rmse_deg": np.sqrt((err ** 2).mean(0)), "delay_ms": np.array([delay_ms(cmds[:, j], meas[:, j]) for j in range(6)])}


def fmt(v):
    return " ".join("   nan" if np.isnan(x) else f"{x:6.2f}" for x in v)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true", help="실물 대신 시뮬로 실행 (로봇 안 움직임)")
    g.add_argument("--real", action="store_true", help="실물 팔로워 구동")
    ap.add_argument("--speed", type=float, required=True)
    ap.add_argument("--traj", nargs="+", default=["sine_seq", "sine_all", "sine_large", "pickplace"])
    ap.add_argument("--realtime", action="store_true", help="dry-run도 실제 시간 속도로 (비상정지 시험용)")
    args = ap.parse_args()

    arm = RealArm(sim=args.dry_run, speed_scale=args.speed)
    arm.realtime = args.realtime
    plans = {n: make_commands(n, args.speed, arm) for n in args.traj}
    print(f"관절 한계(sim deg, 여유 포함): {np.round(np.rad2deg(arm.q_lo)).tolist()} ~ {np.round(np.rad2deg(arm.q_hi)).tolist()}")
    for n, c in plans.items():
        p = np.array([arm.grasp_point(q) for q in c])
        print(f"[plan] {n}: {len(c) / HZ:.1f} s, 관절 변화폭(deg) {np.round(np.rad2deg(np.ptp(c, 0))).tolist()}, "
              f"파지점 높이 {p[:, 2].min() * 100:.1f}~{p[:, 2].max() * 100:.1f} cm, 반경 최대 {np.linalg.norm(p[:, :2], axis=1).max() * 100:.1f} cm")
    out_dir = PROJECT_ROOT / "results" / "replay"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "real" if args.real else "dryrun"

    if args.real:
        ans = input("\n위 계획대로 실물 팔로워를 움직입니다. 팔 주변을 비웠으면 Enter, 취소하려면 q 입력 후 Enter: ")
        if ans.strip().lower() == "q":
            print("취소했습니다. 로봇은 움직이지 않았습니다.")
            return
    arm.connect()
    try:
        with EStop() as es:
            arm.estop = es
            for n, cmds in plans.items():
                print(f"\n=== {n} ({len(cmds) / HZ:.1f} s) — 멈추려면 아무 키나 누르세요", flush=True)
                meas_r, ts = run_arm(arm, cmds, insert_wait=10.0 if n.endswith("_hold") and not arm.sim else 0.0)
                meas_s = run_sim(cmds)
                mr, ms = metrics(cmds, meas_r), metrics(cmds, meas_s)
                sr = np.sqrt((np.rad2deg(meas_r - meas_s) ** 2).mean(0))
                print("joint      :", " ".join(f"{x[:6]:>6s}" for x in NAMES))
                print(f"{tag:6s} RMSE:", fmt(mr["rmse_deg"]), " (명령 대비, deg)")
                print("sim    RMSE:", fmt(ms["rmse_deg"]))
                print(f"{tag:6s} 지연:", fmt(mr["delay_ms"]), " (ms)")
                print("sim    지연:", fmt(ms["delay_ms"]))
                print(f"{tag}-sim  :", fmt(sr), " (측정끼리, deg)")
                if not args.dry_run:
                    jit = np.diff(ts)
                    print(f"주기: 평균 {jit.mean() * 1000:.1f} ms, 최대 {jit.max() * 1000:.1f} ms")
                np.savez(out_dir / f"{n}_{args.speed:.2f}_{tag}.npz", cmds=cmds, meas=meas_r, sim=meas_s, t=ts)
            arm.move_to(Q0)
    except KeyboardInterrupt as e:
        print(f"\n[중단] {e}. 현재 자세 유지", flush=True)
        arm.hold()
    finally:
        arm.shutdown()


if __name__ == "__main__":
    main()
