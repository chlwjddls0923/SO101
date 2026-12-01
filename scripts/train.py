"""4-4 PPO 학습. 예: python scripts/train.py --cond C0 --seed 0 [--timesteps 50000]"""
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
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from envs.common import PROJECT_ROOT
from envs.so101_pick_place import SO101PickPlaceEnv, load_yaml


TASK_CFG = "configs/task.yaml"


def make_env(dr_cfg: str, seed: int, rank: int, task_cfg: str = "configs/task.yaml"):
    def _f():
        env = Monitor(SO101PickPlaceEnv(dr_cfg, task_config=task_cfg), info_keywords=("is_success",))
        env.reset(seed=seed * 1000 + rank)
        return env
    return _f


class SimSuccessCallback(BaseCallback):
    """eval_every 스텝마다 C0(기본값) 환경에서 결정론적 정책 성공률을 측정해 기록한다."""

    def __init__(self, every: int, episodes: int, seed: int):
        super().__init__()
        self.every, self.episodes, self.seed = every, episodes, seed
        self.next = every
        self.env = SO101PickPlaceEnv("configs/dr/c0.yaml", task_config=TASK_CFG)
        self.history = []

    def _on_step(self) -> bool:
        if self.num_timesteps < self.next:
            return True
        self.next += self.every
        vn = self.model.get_env()
        succ = 0
        for k in range(self.episodes):
            obs, _ = self.env.reset(seed=10_000 + k)
            while True:
                o = vn.normalize_obs(obs[None]) if isinstance(vn, VecNormalize) else obs[None]
                a, _ = self.model.predict(o, deterministic=True)
                obs, r, te, tr, info = self.env.step(a[0])
                if te or tr:
                    succ += info["is_success"]
                    break
        rate = succ / self.episodes
        self.logger.record("eval/c0_sim_success", rate)
        self.history.append((self.num_timesteps, rate))
        print(f"[eval] step={self.num_timesteps} c0_sim_success={rate:.3f}", flush=True)
        return True


class CriticWarmup(BaseCallback):
    """처음 warmup 스텝 동안 actor(정책 평균망과 log_std)를 고정한다. 랜덤 critic이 BC 정책을 망가뜨리는 것 방지."""

    def __init__(self, warmup: int):
        super().__init__()
        self.warmup = warmup
        self.frozen = False

    def _actor_params(self):
        p = self.model.policy
        return list(p.mlp_extractor.policy_net.parameters()) + list(p.action_net.parameters()) + [p.log_std]

    def _set(self, frozen: bool):
        for prm in self._actor_params():
            prm.requires_grad_(not frozen)
        self.frozen = frozen
        print(f"[warmup] actor {'frozen' if frozen else 'unfrozen'} at step {self.num_timesteps}", flush=True)

    def _on_training_start(self):
        if self.warmup > 0:
            self._set(True)

    def _on_step(self) -> bool:
        if self.frozen and self.num_timesteps >= self.warmup:
            self._set(False)
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, help="configs/train.yaml conditions의 이름 (C0sysid, C1, C2)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--timesteps", type=int, default=None, help="기본: configs/train.yaml total_timesteps")
    ap.add_argument("--config", default="configs/train.yaml")
    ap.add_argument("--out", default=None, help="기본: checkpoints/{cond}/seed{n}")
    ap.add_argument("--no-init", action="store_true", help="BC 초기화 없이 무작위 초기화")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    global TASK_CFG
    TASK_CFG = (cfg.get("task_overrides") or {}).get(args.cond, cfg.get("task_config", "configs/task.yaml"))
    total = args.timesteps or cfg["total_timesteps"]
    dr_cfg = cfg["conditions"][args.cond]
    out = Path(args.out) if args.out else PROJECT_ROOT / "checkpoints" / args.cond / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    SO101PickPlaceEnv(dr_cfg, task_config=TASK_CFG)  # 설정 오류(예: C2 비어 있음)를 서브프로세스 전에 잡는다
    fns = [make_env(dr_cfg, args.seed, i, TASK_CFG) for i in range(cfg["n_envs"])]
    venv = SubprocVecEnv(fns, start_method="spawn") if cfg["n_envs"] > 1 else DummyVecEnv(fns)
    venv = VecNormalize(venv, norm_obs=cfg["normalize_obs"], norm_reward=cfg["normalize_reward"], gamma=cfg["ppo"]["gamma"])

    init = (cfg.get("init") or {}).get("checkpoint") if not args.no_init else None
    if init:
        # BC 체크포인트의 관측 정규화 통계(고정)를 그대로 쓴다
        import pickle
        with open(PROJECT_ROOT / init / "vecnormalize.pkl", "rb") as f:
            bc_vn = pickle.load(f)
        venv.obs_rms = bc_vn.obs_rms
    model = PPO("MlpPolicy", venv, seed=args.seed, device=cfg["device"], verbose=0,
                tensorboard_log=str(PROJECT_ROOT / "runs"), **cfg["ppo"])
    callbacks = []
    if init:
        model.set_parameters(str(PROJECT_ROOT / init / "final.zip"), exact_match=True, device=cfg["device"])
        with torch.no_grad():
            model.policy.log_std.fill_(load_yaml("configs/bc.yaml")["init_log_std"])
        callbacks.append(CriticWarmup(cfg["init"]["critic_warmup_steps"]))
        print(f"[init] from {init}, log_std={model.policy.log_std.mean().item():.2f}", flush=True)
    sim_cb = SimSuccessCallback(cfg["eval_every"], cfg["eval_episodes"], args.seed)
    ckpt_cb = CheckpointCallback(max(cfg["checkpoint_every"] // cfg["n_envs"], 1), str(out), name_prefix="ppo",
                                 save_vecnormalize=True)
    t0 = time.time()
    model.learn(total, callback=CallbackList(callbacks + [sim_cb, ckpt_cb]), tb_log_name=f"{args.cond}_seed{args.seed}",
                progress_bar=False)
    wall = time.time() - t0
    model.save(out / "final.zip")
    venv.save(str(out / "vecnormalize.pkl"))
    meta = {"cond": args.cond, "seed": args.seed, "dr_config": dr_cfg, "task_config": TASK_CFG, "init": init, "timesteps": int(model.num_timesteps),
            "wall_s": round(wall, 1), "steps_per_s": round(model.num_timesteps / wall, 1),
            "sim_success_history": sim_cb.history,
            "last_ep_success_mean": float(np.mean([e["is_success"] for e in model.ep_info_buffer])) if model.ep_info_buffer else None}
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    venv.close()


if __name__ == "__main__":
    main()
