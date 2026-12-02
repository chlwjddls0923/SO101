"""시뮬: '쥐고 있는 동안' 집게 읽음값만 어긋나게 해 조건별 민감도를 잰다 (2026-12-02 감사의 확장, 시드 10개 x 3회).
실물 보정표 v1이 세게 조일 때 만든 값(17.1 -> 14.7도 = -2.4도)과 가볍게 쥘 때 값(+1.4도)을 흉내. 판정 = 21도 규칙.
예: python scripts/sim_held_offset.py --conds BCcond3_C2 --tag _C2
출력: results/held_offset{tag}.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from envs.common import PROJECT_ROOT, load_yaml
from envs.policy import PolicyRunner, checkpoint_dirs
from eval_obs_pipeline import RealObsEnv
from eval_sim_release_rule import judge

OFFSETS = (0.0, -1.2, -2.4, -3.6, 1.4)


class HeldOffsetEnv(RealObsEnv):
    off = 0.0

    def _blocked(self):
        q = self._q_true()
        return bool(q[5] <= self.closed_max and q[5] > np.deg2rad(4.0) and self.target[5] < q[5] - np.deg2rad(3.0))

    def _q_reported(self):
        q = super()._q_reported()
        if self._blocked():
            q[5] += np.deg2rad(self.off)
        return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", nargs="+", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    task = load_yaml("configs/task.yaml")
    goal, tol, lift = np.array(task["goal"]["pos"][:2]), task["success"]["tol_xy"], task["success"]["require_lift_m"]
    pos = [(p["x"], p["y"]) for p in load_yaml("configs/eval_positions.yaml")["positions"]]
    env = HeldOffsetEnv("configs/dr/c0.yaml", task_config="configs/task.yaml", delay=True, occlusion=True, fkhold=True)
    rows = []
    for cond in a.conds:
        for d in checkpoint_dirs(cond):
            pol = PolicyRunner(d)
            for off in OFFSETS:
                env.off = off
                n, s = len(pos) * a.reps, 0
                for k in range(n):
                    obs, _ = env.reset(seed=80_000 + k, options={"object_xy": pos[k % len(pos)]})
                    rest = env.obj_pos()[2]
                    Q, GP, OBJ, H = [], [], [], []
                    while True:
                        obs, r, te, tr, info = env.step(pol(obs))
                        Q.append(env._q_reported()[5]); GP.append(env.grasp_pos()); OBJ.append(env.obj_pos()); H.append(env._holding())
                        if te or tr:
                            break
                    s += judge(*map(np.array, (Q, GP, OBJ, H)), goal, tol, rest, lift, 21.0)
                rows.append({"cond": cond, "seed": d.name, "offset_deg": off, "n": n, "successes": s, "rate": s / n})
                print(cond, d.name, off, s, "/", n, flush=True)
    pd.DataFrame(rows).to_csv(PROJECT_ROOT / f"results/held_offset{a.tag}.csv", index=False)


if __name__ == "__main__":
    main()
