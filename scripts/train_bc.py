"""IK 시연으로 BC 학습 -> PPO와 같은 구조의 체크포인트(final.zip + vecnormalize.pkl)로 저장.
예: python scripts/train_bc.py
    python scripts/train_bc.py --demos data/demos/C1_ik_success.npz --out checkpoints/BCcond_C1   # 대안: 조건별 BC
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from envs.common import PROJECT_ROOT, load_yaml
from envs.so101_pick_place import SO101PickPlaceEnv

FROZEN_COUNT = 1e8   # 관측 정규화 통계를 사실상 고정 (PPO 중 DR 환경에서 바뀌지 않게)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", default=None, help="기본: configs/bc.yaml demos.out (조건별 BC: data/demos/{cond}_ik_success.npz)")
    ap.add_argument("--out", default=None, help="기본: configs/bc.yaml train.out")
    ap.add_argument("--seed", type=int, default=None, help="기본: configs/bc.yaml train.seed (조건별 BC는 시드 0~4)")
    args = ap.parse_args()
    bc = load_yaml("configs/bc.yaml")
    tr = load_yaml("configs/train.yaml")
    demos = args.demos or bc["demos"]["out"]
    d = np.load(PROJECT_ROOT / demos)
    obs, act = d["obs"], np.clip(d["act"], -1, 1)
    seed = bc["train"]["seed"] if args.seed is None else args.seed
    torch.manual_seed(seed)

    venv = VecNormalize(DummyVecEnv([lambda: SO101PickPlaceEnv("configs/dr/c0.yaml", task_config=tr.get("task_config", "configs/task.yaml"))]),
                        norm_obs=True, norm_reward=tr["normalize_reward"], gamma=tr["ppo"]["gamma"])
    venv.obs_rms.mean = obs.mean(0).astype(np.float64)
    venv.obs_rms.var = (obs.var(0) + 1e-6).astype(np.float64)
    venv.obs_rms.count = FROZEN_COUNT
    model = PPO("MlpPolicy", venv, seed=seed, device="cpu", **tr["ppo"])
    pol = model.policy
    params = list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())
    opt = torch.optim.Adam(params, lr=bc["train"]["learning_rate"])
    x = torch.as_tensor(venv.normalize_obs(obs), dtype=torch.float32)
    y = torch.as_tensor(act, dtype=torch.float32)
    n, bs = len(x), bc["train"]["batch_size"]
    t0 = time.time()
    hist = []
    for ep in range(bc["train"]["epochs"]):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            lat = pol.mlp_extractor.forward_actor(pol.extract_features(x[idx], pol.pi_features_extractor))
            loss = ((pol.action_net(lat) - y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        hist.append(tot / n)
        if ep % 10 == 0 or ep == bc["train"]["epochs"] - 1:
            print(f"epoch {ep} mse {tot / n:.4f}", flush=True)
    with torch.no_grad():
        pol.log_std.fill_(bc["init_log_std"])
    out = PROJECT_ROOT / (args.out or bc["train"]["out"])
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "final.zip")
    venv.save(str(out / "vecnormalize.pkl"))
    meta = {"demos": demos, "seed": seed, "pairs": int(n), "episodes": int(len(np.unique(d["ep"]))), "epochs": bc["train"]["epochs"],
            "final_mse": hist[-1], "wall_s": round(time.time() - t0, 1), "init_log_std": bc["init_log_std"]}
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
