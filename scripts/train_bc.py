"""IK 시연으로 BC 학습 -> PPO와 같은 구조의 체크포인트(final.zip + vecnormalize.pkl)로 저장.
예: python scripts/train_bc.py
    python scripts/train_bc.py --demos data/demos/C1_ik_success.npz --out checkpoints/BCcond_C1/seed0 --seed 0 --cond C1   # 조건별 BC

--cond를 주면 (조건별 BC, 2026-12-01 v2):
- 시연 에피소드의 10%를 검증 손실용으로 떼어 둔다 (에피소드 단위, 시드와 무관하게 고정)
- select_every 에폭마다 그 조건 환경의 랜덤 검증 위치(학습 분포, 고정 시드 20000+k) val_episodes회 롤아웃 성공률을 재고,
  가장 높은 에폭(동률이면 검증 손실이 낮은 쪽)을 final.zip으로 쓴다. 평가 격자 20곳은 최종 평가에만 쓴다.
- 에폭별 학습/검증 손실, 행동 출력 범위, 롤아웃 성공률을 train_meta.json에 기록
"""
from __future__ import annotations

import argparse
import copy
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


def rollout_success(model, vn, env, episodes: int, seed0: int = 20_000) -> float:
    succ = 0
    for k in range(episodes):
        obs, _ = env.reset(seed=seed0 + k)
        while True:
            a, _ = model.predict(vn.normalize_obs(obs[None]), deterministic=True)
            obs, r, te, tr, info = env.step(a[0])
            if te or tr:
                succ += info["is_success"]
                break
    return succ / episodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", default=None, help="기본: configs/bc.yaml demos.out (조건별 BC: data/demos/{cond}_ik_success.npz)")
    ap.add_argument("--out", default=None, help="기본: configs/bc.yaml train.out")
    ap.add_argument("--seed", type=int, default=None, help="기본: configs/bc.yaml train.seed")
    ap.add_argument("--cond", default=None, help="조건별 BC: 검증 손실 + 자기 조건 환경 롤아웃으로 에폭 선택")
    ap.add_argument("--select-every", type=int, default=5)
    ap.add_argument("--val-episodes", type=int, default=100)
    ap.add_argument("--obs-pipeline", action="store_true", help="검증 롤아웃도 실물 관측 방식 환경에서 (시연을 그렇게 모았을 때)")
    args = ap.parse_args()
    bc = load_yaml("configs/bc.yaml")
    tr = load_yaml("configs/train.yaml")
    demos = args.demos or bc["demos"]["out"]
    d = np.load(PROJECT_ROOT / demos)
    obs, act, ep = d["obs"], np.clip(d["act"], -1, 1), d["ep"]
    seed = bc["train"]["seed"] if args.seed is None else args.seed
    torch.manual_seed(seed)
    torch.set_num_threads(2)   # 조건 3개를 병렬로 돌림
    np.random.seed(seed)

    venv = VecNormalize(DummyVecEnv([lambda: SO101PickPlaceEnv("configs/dr/c0.yaml", task_config=tr.get("task_config", "configs/task.yaml"))]),
                        norm_obs=True, norm_reward=tr["normalize_reward"], gamma=tr["ppo"]["gamma"])
    venv.obs_rms.mean = obs.mean(0).astype(np.float64)
    venv.obs_rms.var = (obs.var(0) + 1e-6).astype(np.float64)
    venv.obs_rms.count = FROZEN_COUNT
    model = PPO("MlpPolicy", venv, seed=seed, device="cpu", **tr["ppo"])
    pol = model.policy
    params = list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())
    opt = torch.optim.Adam(params, lr=bc["train"]["learning_rate"])

    # 검증 손실용 에피소드 (조건별 BC일 때만, 시드와 무관하게 고정)
    if args.cond:
        eps = np.unique(ep)
        val_eps = np.random.default_rng(999).choice(eps, max(1, len(eps) // 10), replace=False)
        is_val = np.isin(ep, val_eps)
    else:
        is_val = np.zeros(len(ep), bool)
    X = torch.as_tensor(venv.normalize_obs(obs), dtype=torch.float32)
    Y = torch.as_tensor(act, dtype=torch.float32)
    m_val = torch.as_tensor(is_val)
    x, y, xv, yv = X[~m_val], Y[~m_val], X[m_val], Y[m_val]

    def actor(xb):
        return pol.action_net(pol.mlp_extractor.forward_actor(pol.extract_features(xb, pol.pi_features_extractor)))

    env = None
    if args.cond:
        dr_cfg = tr["conditions"][args.cond]
        task_cfg = (tr.get("task_overrides") or {}).get(args.cond, tr.get("task_config", "configs/task.yaml"))
        if args.obs_pipeline:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from eval_obs_pipeline import make_env
            env = make_env(dr_cfg, task_cfg, True)
        else:
            env = SO101PickPlaceEnv(dr_cfg, task_config=task_cfg)

    with torch.no_grad():
        pol.log_std.fill_(bc["init_log_std"])
    n, bs = len(x), bc["train"]["batch_size"]
    t0 = time.time()
    hist, best = [], None
    g = torch.Generator().manual_seed(seed)
    for e in range(bc["train"]["epochs"]):
        perm = torch.randperm(n, generator=g)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss = ((actor(x[idx]) - y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        row = {"epoch": e + 1, "train_mse": tot / n}
        if len(xv):
            with torch.no_grad():
                mu = torch.cat([actor(xv[i:i + 65536]) for i in range(0, len(xv), 65536)])
            row["val_mse"] = float(((mu.clamp(-1, 1) - yv) ** 2).mean())
            row["act_min"], row["act_max"] = float(mu.min()), float(mu.max())
            row["act_abs_mean"] = float(mu.abs().mean())
            row["act_out_of_range_frac"] = float((mu.abs() > 1).float().mean())
        if env is not None and ((e + 1) % args.select_every == 0 or e + 1 == bc["train"]["epochs"]):
            row["val_rollout_success"] = rollout_success(model, venv, env, args.val_episodes)
            key = (row["val_rollout_success"], -row["val_mse"])
            if best is None or key > best[0]:
                best = (key, e + 1, copy.deepcopy(pol.state_dict()))
        hist.append(row)
        if (e + 1) % 10 == 0 or e == 0 or "val_rollout_success" in row:
            print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)

    out = PROJECT_ROOT / (args.out or bc["train"]["out"])
    out.mkdir(parents=True, exist_ok=True)
    selected = None
    if best is not None:
        model.save(out / "last.zip")
        pol.load_state_dict(best[2])
        selected = {"epoch": best[1], "val_rollout_success": best[0][0], "val_mse": -best[0][1]}
    model.save(out / "final.zip")
    venv.save(str(out / "vecnormalize.pkl"))
    meta = {"obs_pipeline": bool(args.obs_pipeline), "demos": demos, "seed": seed, "cond": args.cond, "pairs_train": int(n), "pairs_val": int(len(xv)),
            "episodes": int(len(np.unique(ep))), "epochs": bc["train"]["epochs"], "final_mse": hist[-1]["train_mse"],
            "selected": selected, "val_episodes": args.val_episodes if env is not None else None,
            "wall_s": round(time.time() - t0, 1), "init_log_std": bc["init_log_std"], "history": hist}
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != "history"}))


if __name__ == "__main__":
    main()
