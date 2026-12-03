"""저장된 두 체크포인트(final.zip = 검증 최고 에폭, last.zip = 60에폭)를 시뮬 두 환경에서 비교하고, 최종 정책의 C2(실측 DR) 환경 평가를 함께 한다 (2026-12-03).
환경: proxy = 실물 대리(정합 동역학, DR 없음, 관측 방식 all, 평가 위치 20곳 x 1회. 결정론적이라 반복하지 않음)
      c2env = configs/dr/c2_measured.yaml + 관측 방식 all, 평가 위치 20곳 x 10회 = 200회 (계획서 4-5)
가림 계산의 카메라 위치는 12/2 시뮬 수치와 같게 configs/camera/extrinsics_1202.yaml을 쓴다 (12/3에 extrinsics.yaml이 바뀜).
판정: native(시뮬 원래), rule21(docs/success_rule.md). 실패 모양: no_lift(들어 올리지 못함), no_release(들었지만 끝까지 21도 이상 열지 않음).
40~55에폭 체크포인트는 저장되어 있지 않아 비교하지 못한다.
예: python scripts/eval_epoch_c2env.py --jobs 8
출력: results/epoch_c2env.csv, results/epoch_c2env.md
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from envs.common import PROJECT_ROOT, load_yaml

CONDS = ["C0raw", "C0sysid", "C1", "C2"]
DEPLOYED = {"C0raw": 2, "C0sysid": 8, "C1": 2, "C2": 0}
ENVS = {"proxy": ("configs/dr/c0.yaml", 1), "c2env": ("configs/dr/c2_measured.yaml", 10)}


def run(job):
    cond, seed, model, envname = job
    import torch
    torch.set_num_threads(1)
    from envs.policy import PolicyRunner
    from eval_obs_pipeline import RealObsEnv
    from eval_sim_release_rule import judge
    task = load_yaml("configs/task.yaml")
    goal, tol, lift = np.array(task["goal"]["pos"], float), task["success"]["tol_xy"], task["success"]["require_lift_m"]
    pos = [(p["x"], p["y"]) for p in load_yaml("configs/eval_positions.yaml")["positions"]]
    dr, reps = ENVS[envname]
    env = RealObsEnv(dr, task_config="configs/task.yaml", delay=True, occlusion=True, fkhold=True)
    env.cam_pos = np.array(load_yaml("configs/camera/extrinsics_1202.yaml")["T_robot_cam"], float)[:3, 3]
    d = PROJECT_ROOT / f"checkpoints/BCcond3_{cond}/seed{seed}"
    pol = PolicyRunner(d, model)
    c = dict(native=0, rule21=0, no_lift=0, no_release=0)
    n = len(pos) * reps
    for k in range(n):
        obs, _ = env.reset(seed=80_000 + k, options={"object_xy": pos[k % len(pos)]})
        rest = env.obj_pos()[2]
        Q, GP, OBJ, H = [], [], [], []
        while True:
            obs, r, te, tr, info = env.step(pol(obs))
            Q.append(env._q_reported()[5]); GP.append(env.grasp_pos()); OBJ.append(env.obj_pos()); H.append(env._holding())
            if te or tr:
                break
        Q, GP, OBJ, H = map(np.array, (Q, GP, OBJ, H))
        c["native"] += bool(info["is_success"])
        c["rule21"] += judge(Q, GP, OBJ, H, goal, tol, rest, lift, 21.0)
        up = H & (OBJ[:, 2] - rest >= lift)
        if not up.any():
            c["no_lift"] += 1
        elif not (np.rad2deg(Q[int(np.argmax(up)):]) >= 21.0).any():
            c["no_release"] += 1
    sel = json.loads((d / "train_meta.json").read_text())["selected"]
    ep = sel.get("epoch") if isinstance(sel, dict) else sel
    return dict(cond=cond, seed=seed, deployed=seed == DEPLOYED[cond], model=model.replace(".zip", ""), epoch=ep if model == "final.zip" else 60,
                env=envname, n=n, **c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    jobs = [(c, s, m, e) for e in ENVS for c in CONDS for s in range(10) for m in ("final.zip", "last.zip")]
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, f in enumerate(as_completed([ex.submit(run, j) for j in jobs])):
            rows.append(f.result())
            if (i + 1) % 20 == 0:
                print(i + 1, "/", len(jobs), flush=True)
    d = pd.DataFrame(rows).sort_values(["env", "cond", "seed", "model"])
    d.to_csv(PROJECT_ROOT / "results/epoch_c2env.csv", index=False)
    L = ["# 고른 에폭(final) 대 60에폭(last), 최종 정책의 C2 환경 평가 (시뮬)", "", (__doc__.split("예:")[0]).strip().replace("\n", "  \n"), ""]
    for e in ENVS:
        g = d[d.env == e]
        n = int(g.n.iloc[0])
        L += [f"## {e} (정책마다 {n}회, rule21 성공 수)", "",
              "| 조건 | 실물에 쓴 시드 (고른 에폭) | 고른 에폭 | 60에폭 | 시드 10개 중앙값 고른 에폭 | 60에폭 | 고른 에폭이 높은/같은/낮은 시드 | no_lift 고름/60 (쓴 시드) | no_release 고름/60 (쓴 시드) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for c in CONDS:
            f, l = (g[(g.cond == c) & (g.model == m)].set_index("seed") for m in ("final", "last"))
            s = DEPLOYED[c]
            diff = f.rule21 - l.rule21
            L.append(f"| {c} | seed{s} ({f.epoch[s]}) | {f.rule21[s]}/{n} | {l.rule21[s]}/{n} | {f.rule21.median() / n:.3f} | {l.rule21.median() / n:.3f} | "
                     f"{(diff > 0).sum()}/{(diff == 0).sum()}/{(diff < 0).sum()} | {f.no_lift[s]}/{l.no_lift[s]} | {f.no_release[s]}/{l.no_release[s]} |")
        L.append("")
    (PROJECT_ROOT / "results/epoch_c2env.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
