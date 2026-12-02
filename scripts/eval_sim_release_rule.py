"""시뮬(실물 대리 환경: 정합 동역학 + 실물 관측 방식 all)을 실물과 같은 성공 규칙(docs/success_rule.md)으로 다시 판정.
매 스텝 집게 각도(보고값, 시뮬 기준 = 실물 보정값과 같은 기준), 파지점, 실제 상자 위치를 기록해
  놓은 시점 = 들어 올린 뒤 집게가 처음으로 놓기 각도(21/25도) 이상 열린 시점, 그때 파지점이 목표 구역 안,
  에피소드 끝에 실제 상자가 목표 구역 안 테이블 위(= 실물의 사람 확인)
을 판정한다. 시뮬 원래 판정(집게 34.4도 이상 + 구역 안 + 정지)도 함께 기록.
예: python scripts/eval_sim_release_rule.py --conds BCcond3_C0raw --tag _C0raw
출력: results/sim_release_rule{tag}.csv (정책 시드별)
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

ANGLES = (21.0, 25.0)


def judge(Q, GP, OBJ, HELD, goal, tol, rest_z, lift, ang):
    raised = np.where(HELD & (OBJ[:, 2] - rest_z >= lift))[0]
    if not len(raised):
        return False
    k0 = raised[0]
    rel = np.where(np.rad2deg(Q[k0:]) >= ang)[0]
    if not len(rel):
        return False
    p = GP[k0 + rel[0]]
    if not np.all(np.abs(p[:2] - goal) <= tol):
        return False
    o = OBJ[-1]
    return bool(np.all(np.abs(o[:2] - goal) <= tol) and o[2] - rest_z <= 0.01)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", nargs="+", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    task = load_yaml("configs/task.yaml")
    goal = np.array(task["goal"]["pos"], float)
    tol = task["success"]["tol_xy"]
    lift = task["success"]["require_lift_m"]
    positions = [(p["x"], p["y"]) for p in load_yaml("configs/eval_positions.yaml")["positions"]]
    env = RealObsEnv("configs/dr/c0.yaml", task_config="configs/task.yaml", delay=True, occlusion=True, fkhold=True)
    rows = []
    for cond in a.conds:
        for d in checkpoint_dirs(cond):
            pol = PolicyRunner(d)
            n = len(positions) * a.reps
            cnt = {"native": 0, **{f"rule{int(x)}": 0 for x in ANGLES}}
            for k in range(n):
                obs, _ = env.reset(seed=80_000 + k, options={"object_xy": positions[k % len(positions)]})
                rest_z = env.obj_pos()[2]
                Q, GP, OBJ, HELD = [], [], [], []
                while True:
                    obs, r, te, tr, info = env.step(pol(obs))
                    Q.append(env._q_reported()[5]); GP.append(env.grasp_pos()); OBJ.append(env.obj_pos()); HELD.append(env._holding())
                    if te or tr:
                        break
                Q, GP, OBJ, HELD = map(np.array, (Q, GP, OBJ, HELD))
                cnt["native"] += bool(info["is_success"])
                for x in ANGLES:
                    cnt[f"rule{int(x)}"] += judge(Q, GP, OBJ, HELD, goal, tol, rest_z, lift, x)
            rows.append({"cond": cond, "seed": d.name, "n": n, **{f"{kk}_rate": v / n for kk, v in cnt.items()}, **cnt})
            print(cond, d.name, {kk: v for kk, v in cnt.items()}, flush=True)
    pd.DataFrame(rows).to_csv(PROJECT_ROOT / f"results/sim_release_rule{a.tag}.csv", index=False)


if __name__ == "__main__":
    main()
