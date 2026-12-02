"""4-5 시뮬 평가. 각 조건의 정책을 C0 환경(기본값)과 C2 환경(실측 분포)에서 각각 N회 평가한다.

예: python scripts/eval_sim.py                # 모든 조건/시드 x 평가 환경(C0raw, C0, C1, C2), 기본 200회
    python scripts/eval_sim.py --conds C0 --episodes 50
출력: results/sim_eval.csv (조건x시드x평가환경 요약), results/sim_eval_episodes.csv (에피소드별)
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from envs.common import PROJECT_ROOT
from envs.failure import FAILURE_TYPES
from envs.policy import PolicyRunner, checkpoint_dirs
from envs.so101_pick_place import SO101PickPlaceEnv, load_yaml

# 평가 환경 이름: (DR 설정, 동역학 설정)
#  C0raw : Menagerie 기본 동역학 (C0-raw 정책의 학습 분포)
#  C0    : 정합 동역학, DR 없음 (실물에 가장 가까운 시뮬)
#  C1    : 정합 동역학 + 추측 DR (참고용)
#  C2    : 정합 동역학 + 실측 DR (실측 데이터가 생기면)
EVAL_ENVS = {"C0raw": ("configs/dr/c0.yaml", "configs/task_raw.yaml"),
             "C0": ("configs/dr/c0.yaml", "configs/task.yaml"),
             "C1": ("configs/dr/c1_guess.yaml", "configs/task.yaml"),
             "C2": ("configs/dr/c2_measured.yaml", "configs/task.yaml"),
             "C2prov": ("configs/dr/c2_provisional.yaml", "configs/task.yaml")}


def run(policy, env, positions, episodes, seed0=50_000):
    rows = []
    for k in range(episodes):
        pid = k % len(positions)
        obs, _ = env.reset(seed=seed0 + k, options={"object_xy": positions[pid]})
        while True:
            obs, r, te, tr, info = env.step(policy(obs))
            if te or tr:
                break
        rows.append({"episode": k, "pos_id": pid, "success": bool(info["is_success"]),
                     "final_err_mm": info["final_err_mm"], "failure_type": info["failure_type"] or "",
                     "time_s": info["episode_time_s"]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", nargs="+", default=["C0raw", "C0sysid", "C1", "C2"])
    ap.add_argument("--envs", nargs="+", default=None, help="평가 환경 일부만 (기본: 전부)")
    ap.add_argument("--tag", default="", help="출력 파일 접미사 (병렬 실행용)")
    ap.add_argument("--episodes", type=int, default=200)
    args = ap.parse_args()
    pos_cfg = load_yaml("configs/eval_positions.yaml")["positions"]
    positions = [(p["x"], p["y"]) for p in pos_cfg]

    envs = {}
    for name, (cfg, task_cfg) in EVAL_ENVS.items():
        if args.envs and name not in args.envs:
            continue
        try:
            envs[name] = SO101PickPlaceEnv(cfg, task_config=task_cfg)
        except (ValueError, FileNotFoundError) as e:
            print(f"[skip] eval env {name}: {e}")

    ep_rows, summary = [], []
    for cond in args.conds:
        dirs = checkpoint_dirs(cond)
        if not dirs:
            print(f"[skip] {cond}: 체크포인트 없음")
            continue
        for d in dirs:
            pol = PolicyRunner(d)
            for ename, env in envs.items():
                rows = run(pol, env, positions, args.episodes)
                for r in rows:
                    r.update(cond=cond, seed=d.name, eval_env=ename)
                ep_rows += rows
                n = len(rows)
                s = sum(r["success"] for r in rows)
                fc = Counter(r["failure_type"] for r in rows if not r["success"])
                summary.append({"cond": cond, "seed": d.name, "eval_env": ename, "n": n, "successes": s,
                                "success_rate": s / n,
                                "final_err_mm_median": float(np.median([r["final_err_mm"] for r in rows])),
                                **{f"fail_{t}": fc.get(t, 0) for t in FAILURE_TYPES}})
                print(f"{cond} {d.name} on {ename}: {s}/{n} = {s / n:.3f}  fails={dict(fc)}", flush=True)
    out = PROJECT_ROOT / "results"
    pd.DataFrame(ep_rows).to_csv(out / f"sim_eval{args.tag}_episodes.csv", index=False)
    pd.DataFrame(summary).to_csv(out / f"sim_eval{args.tag}.csv", index=False)
    print(f"wrote {out / f'sim_eval{args.tag}.csv'}")


if __name__ == "__main__":
    main()
