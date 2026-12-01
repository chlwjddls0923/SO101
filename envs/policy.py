"""학습된 PPO 정책 로더. 시뮬 평가와 실물 평가가 같은 코드로 관측 정규화와 추론을 한다."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from envs.common import PROJECT_ROOT


class PolicyRunner:
    def __init__(self, ckpt_dir: str | Path, model_file: str = "final.zip"):
        d = Path(ckpt_dir)
        d = d if d.is_absolute() else PROJECT_ROOT / d
        self.model = PPO.load(d / model_file, device="cpu")
        vn_path = d / "vecnormalize.pkl"
        self.vn = None
        if vn_path.exists():
            with open(vn_path, "rb") as f:
                self.vn = pickle.load(f)
            self.vn.training = False

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        o = obs[None].astype(np.float32)
        if self.vn is not None:
            o = self.vn.normalize_obs(o)
        a, _ = self.model.predict(o, deterministic=True)
        return a[0]


def checkpoint_dirs(cond: str) -> list[Path]:
    root = PROJECT_ROOT / "checkpoints" / cond
    return sorted(p for p in root.glob("seed*") if (p / "final.zip").exists())
