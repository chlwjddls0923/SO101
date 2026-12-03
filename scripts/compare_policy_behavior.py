"""두 정책 집합의 행동 크기 분포와 실패 유형 비교 (같은 평가 환경, 같은 에피소드 시드).
예: python scripts/compare_policy_behavior.py --a checkpoints/_bccond_v1/BCcond_C0raw --b checkpoints/_bccond_v1/BCcond_C1 --env C1
출력: results/policy_behavior_{tag}.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from envs.common import PROJECT_ROOT, load_yaml
from envs.policy import PolicyRunner
from envs.so101_pick_place import SO101PickPlaceEnv
from eval_sim import EVAL_ENVS

NAMES = ["pan", "lift", "elbow", "wflex", "roll", "grip"]


def run(pol_dirs, env, positions, episodes):
    A, fails, succ, close_t, mind, steps = [], Counter(), 0, [], [], []
    for d in pol_dirs:
        pol = PolicyRunner(d)
        for k in range(episodes):
            obs, _ = env.reset(seed=50_000 + k, options={"object_xy": positions[k % len(positions)]})
            t_close, md = None, 1.0
            while True:
                a = pol(obs)
                A.append(np.clip(a, -1, 1))
                obs, r, te, tr, info = env.step(a)
                md = min(md, float(np.linalg.norm(env.grasp_pos() - env.obj_pos())))
                if t_close is None and obs[6] < 0.5:
                    t_close = env.steps / 30
                if te or tr:
                    break
            succ += info["is_success"]
            fails[info["failure_type"] or "success"] += 1
            close_t.append(t_close if t_close is not None else np.nan)
            mind.append(md)
            steps.append(env.steps)
    A = np.abs(np.array(A))
    n = len(pol_dirs) * episodes
    return {"episodes": n, "success_rate": succ / n, "outcomes": dict(fails),
            "abs_action_mean": dict(zip(NAMES, A.mean(0).round(3).tolist())),
            "abs_action_p90": dict(zip(NAMES, np.percentile(A, 90, axis=0).round(3).tolist())),
            "saturated_frac": dict(zip(NAMES, (A >= 0.99).mean(0).round(3).tolist())),
            "first_close_s_median": float(np.nanmedian(close_t)) if not np.all(np.isnan(close_t)) else None,
            "never_closed_frac": float(np.mean(np.isnan(close_t))),
            "min_grasp_obj_dist_cm_median": float(np.median(mind) * 100), "episode_len_s_median": float(np.median(steps) / 30)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--env", default="C1")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--tag", default="v1_C0raw_vs_C1")
    args = ap.parse_args()
    cfg, task = EVAL_ENVS[args.env]
    env = SO101PickPlaceEnv(cfg, task_config=task)
    positions = [(p["x"], p["y"]) for p in load_yaml("configs/eval_positions.yaml")["positions"]]
    out = {"env": args.env}
    for key in ["a", "b"]:
        root = PROJECT_ROOT / getattr(args, key)
        dirs = sorted(p for p in root.glob("seed*") if (p / "final.zip").exists())
        out[root.name] = run(dirs, env, positions, args.episodes)
        print(root.name, json.dumps(out[root.name], ensure_ascii=False), flush=True)
    # 교사 시연의 행동 크기 (같은 조건 시연 데이터)
    for key in ["a", "b"]:
        name = Path(getattr(args, key)).name.replace("BCcond_", "")
        for f in [PROJECT_ROOT / f"data/demos/_v1/{name}_ik_success.npz", PROJECT_ROOT / f"data/demos/{name}_ik_success.npz"]:
            if f.exists():
                act = np.abs(np.clip(np.load(f)["act"], -1, 1))
                out.setdefault("demo_abs_action_mean", {})[f"{name} ({f.parent.name})"] = dict(zip(NAMES, act.mean(0).round(3).tolist()))
    (PROJECT_ROOT / f"results/policy_behavior_{args.tag}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out.get("demo_abs_action_mean"), ensure_ascii=False))


if __name__ == "__main__":
    main()
