"""B-4 전 진단: (1) IK 규칙 정책 성공률, (2) 학습 정책의 단계별 도달 정도, (3) 학습 속도, (4) nq.
예: python scripts/diagnose.py --ckpt checkpoints/C0/seed0 --episodes 50
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np

from envs.common import PROJECT_ROOT, load_yaml
from envs.policy import PolicyRunner
from envs.scripted import ScriptedPickPlace
from envs.so101_pick_place import SO101PickPlaceEnv


def rollout(env, act, seed, options=None, reset_hook=None):
    obs, _ = env.reset(seed=seed, options=options)
    if reset_hook:
        reset_hook()
    st = dict(min_reach=9.0, grasped=False, lifted=False, max_h=0.0, min_goal=9.0, ret=0.0)
    while True:
        obs, r, te, tr, info = env.step(act(obs))
        st["ret"] += r
        obj = env.obj_pos()
        st["min_reach"] = min(st["min_reach"], float(np.linalg.norm(env.grasp_pos() - obj)))
        st["grasped"] |= info["grasped"]
        h = obj[2] - env.rest_z
        st["max_h"] = max(st["max_h"], h)
        st["lifted"] |= info["grasped"] and h >= 0.02
        st["min_goal"] = min(st["min_goal"], float(np.linalg.norm(obj[:2] - env.goal_xy)))
        if te or tr:
            break
    st["success"] = bool(info["is_success"])
    st["failure"] = info["failure_type"] or "success"
    st["end_grip_open"] = bool(env._q_reported()[5] >= env.task["success"]["gripper_open_min"])
    return st


def summarize(name, rows):
    n = len(rows)
    f = Counter(r["failure"] for r in rows)
    out = {
        "n": n,
        "success_rate": sum(r["success"] for r in rows) / n,
        "failure_types": dict(f),
        "reach_within_1cm_rate": sum(r["min_reach"] <= 0.01 for r in rows) / n,
        "reach_within_3cm_rate": sum(r["min_reach"] <= 0.03 for r in rows) / n,
        "min_reach_mm_median": float(np.median([r["min_reach"] * 1000 for r in rows])),
        "grasped_rate": sum(r["grasped"] for r in rows) / n,
        "lifted_2cm_rate": sum(r["lifted"] for r in rows) / n,
        "obj_within_2cm_of_goal_rate": sum(r["min_goal"] <= 0.02 for r in rows) / n,
        "end_gripper_open_rate": sum(r["end_grip_open"] for r in rows) / n,
        "return_mean": float(np.mean([r["ret"] for r in rows])),
    }
    print(f"\n== {name}")
    for k, v in out.items():
        print(f"  {k}: {round(v, 3) if isinstance(v, float) else v}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/C0/seed0")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--tag", default=None, help="출력 파일 이름 (기본: 체크포인트 경로에서 만듦)")
    args = ap.parse_args()
    N = args.episodes
    pos = [(p["x"], p["y"]) for p in load_yaml("configs/eval_positions.yaml")["positions"]]
    report = {}

    # (4) nq
    arm = mujoco.MjModel.from_xml_path(str(PROJECT_ROOT / "third_party/robotstudio_so101/so101.xml"))
    env = SO101PickPlaceEnv("configs/dr/c0.yaml")
    report["nq"] = {"arm_only_so101.xml": arm.nq, "env_with_cube": env.model.nq}
    print("nq:", report["nq"])

    # (1) IK 규칙 정책
    sp = ScriptedPickPlace(env)
    report["scripted_eval_grid"] = summarize(
        "IK 규칙 정책, C0, 평가 격자(yaw 0)",
        [rollout(env, sp, 1000 + k, {"object_xy": pos[k % 20]}, sp.reset) for k in range(N)])
    report["scripted_train_dist"] = summarize(
        "IK 규칙 정책, C0, 학습 분포(작업 공간 랜덤 위치 + yaw +-45도)",
        [rollout(env, sp, 2000 + k, None, sp.reset) for k in range(N)])

    # (2) 학습 정책
    pol = PolicyRunner(args.ckpt)
    report["ppo_det_eval_grid"] = summarize("PPO 결정론적, C0, 평가 격자",
                                            [rollout(env, pol, 3000 + k, {"object_xy": pos[k % 20]}) for k in range(N)])
    report["ppo_det_train_dist"] = summarize("PPO 결정론적, C0, 학습 분포",
                                             [rollout(env, pol, 4000 + k) for k in range(N)])

    def stoch(obs):
        o = pol.vn.normalize_obs(obs[None].astype(np.float32))
        return pol.model.predict(o, deterministic=False)[0][0]
    report["ppo_stoch_train_dist"] = summarize("PPO 확률적(학습 때와 같은 방식), C0, 학습 분포",
                                               [rollout(env, stoch, 5000 + k) for k in range(N)])

    # (3) 학습 속도
    meta_p = PROJECT_ROOT / args.ckpt / "train_meta.json"
    if meta_p.exists():
        m = json.loads(meta_p.read_text())
        report["train_speed"] = {k: m[k] for k in ("timesteps", "wall_s", "steps_per_s", "pairs", "epochs") if k in m}
        print("\ntrain:", report["train_speed"])
    tag = args.tag or "_".join(Path(args.ckpt).parts[-2:])
    out = PROJECT_ROOT / "results" / f"diagnose_{tag}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
