"""C2용 관절 반복 정확도 측정 (실물 구동, 사용자가 터미널에서 실행. 실행 전 설명/확인 필수).
같은 목표 자세 Q_T에 두 방향(Q_A, Q_B)에서 번갈아 10회 접근 -> 도착 2초 뒤 엔코더 20회 평균 -> (측정 - 목표) 관절별 분포.
예: python scripts/measure_repeatability.py --dry-run     # 시뮬로 절차 검증
    python scripts/measure_repeatability.py --real --speed 0.5
출력: data/c2_measured/joint_repeat.csv, joint_repeat_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from envs.common import PROJECT_ROOT
from envs.real_robot import busy_processes, NAMES, EStop, RealArm
from envs.scripted import IKSolver
from envs.so101_pick_place import SO101PickPlaceEnv

HZ = 30.0
DELTA = np.deg2rad([15, -10, 10, -10, 10, 0])   # 접근 방향을 바꾸기 위한 출발 자세 차이


def target_pose():
    env = SO101PickPlaceEnv("configs/dr/c0.yaml")
    ik = IKSolver(env.model, env.joint_names)
    q5 = ik.solve(np.array([0.20, 0.0, 0.06]), env.home)   # 파지점 (0.20, 0, 0.06) m, 집게 아래 방향
    return np.append(q5, 0.8)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--real", action="store_true")
    ap.add_argument("--speed", type=float, default=0.5)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--allow-load", action="store_true", help="학습 중에도 실물 측정 허용 (권장하지 않음: 제어 주기가 흔들려 측정 오염)")
    args = ap.parse_args()
    if getattr(args, "real", False) and not args.allow_load:
        busy = busy_processes()
        if busy:
            raise SystemExit("학습/수집이 실행 중입니다. 끝난 뒤(또는 멈춘 뒤) 실행하세요:\n  " + "\n  ".join(busy))
    arm = RealArm(sim=args.dry_run, speed_scale=args.speed)
    qT = target_pose()
    starts = [qT + DELTA, qT - DELTA]
    for q in [qT] + starts:
        why = arm.check(np.clip(q, arm.q_lo, arm.q_hi))
        if why:
            raise RuntimeError(f"자세 검사 실패: {why}")
    print("목표 자세(deg):", np.round(np.rad2deg(qT), 1).tolist(), " 파지점(cm):", np.round(arm.grasp_point(qT) * 100, 1).tolist())
    print(f"출발 자세 A/B: 목표 ± {np.round(np.rad2deg(DELTA)).tolist()} deg, {args.trials}회 번갈아")
    if args.real:
        if input("\n위 계획대로 실물 팔로워를 움직입니다. Enter (취소: q): ").strip().lower() == "q":
            print("취소했습니다.")
            return
    rows = []
    arm.connect()
    try:
        with EStop() as es:
            arm.estop = es
            for k in range(args.trials):
                side = "A" if k % 2 == 0 else "B"
                arm.move_to(starts[k % 2])
                arm.move_to(qT)
                if not arm.sim:
                    time.sleep(2.0)
                reads = []
                for _ in range(20):
                    reads.append(arm.read_q())
                    if not arm.sim:
                        time.sleep(1 / HZ)
                err = np.rad2deg(np.mean(reads, 0) - qT)
                rows.append({"trial": k, "from": side, **{f"err_{n}_deg": e for n, e in zip(NAMES, err)}})
                print(f"[{k + 1}/{args.trials}] from {side}: 오차(deg) {np.round(err, 2).tolist()}", flush=True)
    except KeyboardInterrupt as e:
        print(f"\n[중단] {e}")
        arm.hold()
    finally:
        arm.shutdown()
    if not rows:
        return
    df = pd.DataFrame(rows)
    cols = [f"err_{n}_deg" for n in NAMES]
    summ = {"trials": len(df), "speed": args.speed, "target_deg": np.rad2deg(qT).round(2).tolist(),
            "mean_deg": df[cols].mean().round(3).tolist(), "std_deg": df[cols].std().round(3).tolist(),
            "mean_by_side_deg": {s: df[df["from"] == s][cols].mean().round(3).tolist() for s in ["A", "B"]},
            "mode": "dry-run" if args.dry_run else "real", "control_timing": arm.timing_summary(),
            "busy_processes": busy_processes(), "date": time.strftime("%Y-%m-%d %H:%M")}
    out = PROJECT_ROOT / "data/c2_measured"
    out.mkdir(parents=True, exist_ok=True)
    tag = "" if args.real else "_dryrun"
    df.to_csv(out / f"joint_repeat{tag}.csv", index=False)
    (out / f"joint_repeat_summary{tag}.json").write_text(json.dumps(summ, indent=2))
    print("제어 주기:", summ["control_timing"])
    print("평균(deg):", summ["mean_deg"], "\n표준편차(deg):", summ["std_deg"], "\n방향별 평균:", summ["mean_by_side_deg"])


if __name__ == "__main__":
    main()
