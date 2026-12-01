"""IK 규칙(정답) 정책의 조건별 성공률. DR이 정답 정책에도 영향을 준다는 근거 자료.
예: python scripts/eval_scripted.py --episodes 200
출력: results/ik_scripted_by_condition.csv
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from envs.common import PROJECT_ROOT, load_yaml
from envs.failure import FAILURE_TYPES
from envs.scripted import ScriptedPickPlace
from envs.so101_pick_place import SO101PickPlaceEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    args = ap.parse_args()
    pos = [(p["x"], p["y"]) for p in load_yaml("configs/eval_positions.yaml")["positions"]]
    rows = []
    for cond, cfg in [("C0", "configs/dr/c0.yaml"), ("C1", "configs/dr/c1_guess.yaml"), ("C2", "configs/dr/c2_measured.yaml")]:
        try:
            env = SO101PickPlaceEnv(cfg)
        except ValueError as e:
            print(f"[skip] {cond}: {e}")
            rows.append({"cond": cond, "n": 0, "note": "c2_measured.yaml 비어 있음 (주제 A 데이터 대기)"})
            continue
        sp = ScriptedPickPlace(env)
        res, errs = Counter(), []
        for k in range(args.episodes):
            obs, _ = env.reset(seed=7000 + k, options={"object_xy": pos[k % len(pos)]})
            sp.reset()
            while True:
                obs, r, te, tr, info = env.step(sp(obs))
                if te or tr:
                    break
            res[info["failure_type"] or "success"] += 1
            errs.append(info["final_err_mm"])
        n = args.episodes
        row = {"cond": cond, "n": n, "successes": res["success"], "success_rate": res["success"] / n,
               "final_err_mm_median": float(np.median(errs)),
               **{f"fail_{t}": res.get(t, 0) for t in FAILURE_TYPES}, "note": "평가 격자 20개 위치 순환, 개루프 IK 정책"}
        rows.append(row)
        print(row)
    out = PROJECT_ROOT / "results" / "ik_scripted_by_condition.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
