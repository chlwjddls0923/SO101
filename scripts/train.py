"""4-4 PPO 학습. 예: python scripts/train.py --cond C0sysid --seed 0 [--timesteps 50000]

- 자기 조건 환경의 랜덤 검증 위치(100회)로 100k마다 검증, 최고 시점(학습 시작 = BC 포함)을 final.zip으로 저장
- curriculum.conditions(C1, C2)는 DR 범위를 0에서 ramp_frac 동안 선형으로 넓힘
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


class ValidationCallback(BaseCallback):
    """자기 조건 환경(조건의 DR 목표 범위 전체, 커리큘럼 없음)에서 랜덤 검증 위치 episodes회로 결정론적 성공률을 잰다.
    검증 위치는 학습 분포(reset 기본: 랜덤 위치 + yaw)에서 고정 시드로 뽑으며, 최종 평가 격자(configs/eval_positions.yaml)와 별개.
    학습 시작 시점(= BC 출발점)도 측정하고, 가장 높은 시점의 정책을 best.zip으로 저장한다 (동률이면 앞선 시점)."""

    def __init__(self, dr_cfg: str, task_cfg: str, every: int, episodes: int, out: Path):
        super().__init__()
        self.every, self.episodes, self.out = every, episodes, out
        self.next = every
        self.env = SO101PickPlaceEnv(dr_cfg, task_config=task_cfg)
        self.history, self.best = [], (-1.0, -1)

    def _evaluate(self):
        vn = self.model.get_env()
        succ = 0
        for k in range(self.episodes):
            obs, _ = self.env.reset(seed=20_000 + k)
            while True:
                o = vn.normalize_obs(obs[None]) if isinstance(vn, VecNormalize) else obs[None]
                a, _ = self.model.predict(o, deterministic=True)
                obs, r, te, tr, info = self.env.step(a[0])
                if te or tr:
                    succ += info["is_success"]
                    break
        rate = succ / self.episodes
        self.logger.record("eval/val_success", rate)
        self.history.append((int(self.num_timesteps), rate))
        if rate > self.best[0]:
            self.best = (rate, int(self.num_timesteps))
            self.model.save(self.out / "best.zip")
            vn.save(str(self.out / "best_vecnormalize.pkl"))
        print(f"[val] step={self.num_timesteps} val_success={rate:.3f} best={self.best[0]:.3f}@{self.best[1]}", flush=True)

    def _on_training_start(self):
        self._evaluate()

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next:
            self.next += self.every
            self._evaluate()
        return True


class DRCurriculum(BaseCallback):
    """DR 범위를 0에서 시작해 ramp_steps 동안 목표 범위까지 선형으로 넓힌다 (롤아웃마다 갱신)."""

    def __init__(self, ramp_steps: int):
        super().__init__()
        self.ramp = max(int(ramp_steps), 1)
        self.history = []

    def _set(self):
        s = min(1.0, self.num_timesteps / self.ramp)
        self.training_env.env_method("set_dr_scale", s)
        if not self.history or s - self.history[-1][1] >= 0.1 or (s == 1.0 and self.history[-1][1] < 1.0):
            self.history.append((int(self.num_timesteps), round(s, 3)))
            print(f"[curriculum] step={self.num_timesteps} dr_scale={s:.2f}", flush=True)

    def _on_training_start(self):
        self._set()

    def _on_rollout_start(self):
        self._set()

    def _on_step(self) -> bool:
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
    val_cb = ValidationCallback(dr_cfg, TASK_CFG, cfg["validation"]["every"], cfg["validation"]["episodes"], out)
    cur = cfg.get("curriculum") or {}
    cur_cb = DRCurriculum(int(cur["ramp_frac"] * total)) if args.cond in (cur.get("conditions") or []) else None
    if cur_cb:
        callbacks.append(cur_cb)
    ckpt_cb = CheckpointCallback(max(cfg["checkpoint_every"] // cfg["n_envs"], 1), str(out), name_prefix="ppo",
                                 save_vecnormalize=True)
    t0 = time.time()
    model.learn(total, callback=CallbackList(callbacks + [val_cb, ckpt_cb]), tb_log_name=f"{args.cond}_seed{args.seed}",
                progress_bar=False)
    wall = time.time() - t0
    # 마지막 시점은 last*, 최종 정책(final.zip, vecnormalize.pkl)은 검증 성공률 최고 시점
    import shutil
    model.save(out / "last.zip")
    venv.save(str(out / "last_vecnormalize.pkl"))
    shutil.copy(out / "best.zip", out / "final.zip")
    shutil.copy(out / "best_vecnormalize.pkl", out / "vecnormalize.pkl")
    meta = {"cond": args.cond, "seed": args.seed, "dr_config": dr_cfg, "task_config": TASK_CFG, "init": init, "timesteps": int(model.num_timesteps),
            "wall_s": round(wall, 1), "steps_per_s": round(model.num_timesteps / wall, 1),
            "val_success_history": val_cb.history, "val_episodes": cfg["validation"]["episodes"],
            "selected": {"step": val_cb.best[1], "val_success": val_cb.best[0]},
            "curriculum": cur_cb.history if cur_cb else None, "ppo": cfg["ppo"],
            "last_ep_success_mean": float(np.mean([e["is_success"] for e in model.ep_info_buffer])) if model.ep_info_buffer else None}
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    venv.close()


if __name__ == "__main__":
    main()
