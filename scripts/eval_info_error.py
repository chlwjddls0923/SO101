"""학습된 정책이 어떤 정보 오차에 약한지: 관측 노이즈만 / 관절 오프셋만 켠 환경에서 평가.
예: python scripts/eval_info_error.py --root checkpoints/_grid026 --episodes 100
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from envs.common import PROJECT_ROOT, load_yaml
from envs.policy import PolicyRunner
from envs.so101_pick_place import SO101PickPlaceEnv

C1 = load_yaml("configs/dr/c1_guess.yaml")["params"]
ENVS = {"C0": {}, "obs_noise_only": {"obs_noise": C1["obs_noise"]}, "joint_offset_only": {"joint_offset": C1["joint_offset"]},
        "C1": C1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="checkpoints")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--out", default="results/info_error_eval.csv")
    args = ap.parse_args()
    pos = [(p["x"], p["y"]) for p in load_yaml("configs/eval_positions.yaml")["positions"]]
    rows = []
    for cond in ["C0", "C1"]:
        for d in sorted((PROJECT_ROOT / args.root / cond).glob("seed*")):
            pol = PolicyRunner(d)
            for en, params in ENVS.items():
                env = SO101PickPlaceEnv({"name": en, "params": params} if params else "configs/dr/c0.yaml")
                s = 0
                for k in range(args.episodes):
                    obs, _ = env.reset(seed=9000 + k, options={"object_xy": pos[k % len(pos)]})
                    while True:
                        obs, r, te, tr, info = env.step(pol(obs))
                        if te or tr:
                            break
                    s += info["is_success"]
                rows.append({"policy": cond, "seed": d.name, "eval_env": en, "n": args.episodes, "success_rate": s / args.episodes})
                print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(PROJECT_ROOT / args.out, index=False)
    print(df.groupby(["policy", "eval_env"]).success_rate.mean().unstack().round(3))


if __name__ == "__main__":
    main()
