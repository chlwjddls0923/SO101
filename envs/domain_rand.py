"""도메인 랜덤화(DR). configs/dr/*.yaml에서 조건(C0/C1/C2)을 읽어 에피소드별 물리 파라미터를 샘플링한다."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from envs.common import PROJECT_ROOT

UNIT_TO_SI = {"deg": np.pi / 180.0, "rad": 1.0, "cm": 0.01, "mm": 0.001, "m": 1.0,
              "ms": 1e-3, "s": 1.0, "scale": 1.0}

# 파라미터 이름 -> (샘플 차원, 랜덤화가 없을 때의 값)
PARAM_SPECS = {
    "joint_offset": (6, 0.0),       # rad, 관절별
    "object_pos_error": (2, 0.0),   # m, x/y
    "obs_noise": (3, 0.0),          # m, x/y/z, 매 스텝 독립 (흩어짐)
    "obs_bias": (3, 0.0),           # m, x/y/z, 에피소드마다 고정 (편향). C2 실측용
    "friction_scale": (1, 1.0),
    "control_delay": (1, 0.0),      # s
    "kp_scale": (1, 1.0),
}


class Distribution:
    def __init__(self, cfg: dict, root: Path = PROJECT_ROOT):
        self.type = cfg["type"]
        unit = cfg.get("unit", "scale")
        if unit not in UNIT_TO_SI:
            raise ValueError(f"unknown unit {unit!r}")
        self.k = UNIT_TO_SI[unit]
        if self.type == "uniform":
            self.low, self.high = float(cfg["low"]), float(cfg["high"])
        elif self.type == "normal":
            self.mean, self.std = float(cfg["mean"]), float(cfg["std"])
        elif self.type == "constant":
            self.value = float(cfg["value"])
        elif self.type == "empirical":
            path = Path(cfg["samples_csv"])
            path = path if path.is_absolute() else root / path
            col = cfg.get("column")
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))
            col = col or next(iter(rows[0]))
            self.samples = np.array([float(r[col]) for r in rows if r[col] != ""])
            if len(self.samples) == 0:
                raise ValueError(f"no samples in {path}:{col}")
        else:
            raise ValueError(f"unknown distribution type {self.type!r}")

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        if self.type == "uniform":
            x = rng.uniform(self.low, self.high, size)
        elif self.type == "normal":
            x = rng.normal(self.mean, self.std, size)
        elif self.type == "constant":
            x = np.full(size, self.value)
        else:
            x = rng.choice(self.samples, size, replace=True)
        return x * self.k


class AxisDistribution:
    """축(관절)마다 다른 분포: {per_axis: [dist0, dist1, ...]}. 실측처럼 축별 편향/흩어짐이 다를 때."""

    def __init__(self, cfg: dict, root: Path = PROJECT_ROOT):
        self.dists = [Distribution(c, root) for c in cfg["per_axis"]]

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        if size != len(self.dists):
            raise ValueError(f"per_axis 길이 {len(self.dists)} != {size}")
        return np.array([d.sample(rng, 1)[0] for d in self.dists])


@dataclass
class EpisodeParams:
    joint_offset: np.ndarray = field(default_factory=lambda: np.zeros(6))
    obs_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    object_pos_error: np.ndarray = field(default_factory=lambda: np.zeros(2))
    friction_scale: float = 1.0
    control_delay: float = 0.0
    kp_scale: float = 1.0


class DomainRandomizer:
    def __init__(self, cfg: dict | str | Path, root: Path = PROJECT_ROOT):
        if not isinstance(cfg, dict):
            path = Path(cfg)
            path = path if path.is_absolute() else root / path
            cfg = yaml.safe_load(path.read_text())
        self.name = cfg.get("name", "?")
        params = cfg.get("params") or {}
        unknown = set(params) - set(PARAM_SPECS)
        if unknown:
            raise ValueError(f"unknown DR params: {sorted(unknown)}")
        if not params and self.name != "C0":
            raise ValueError(f"DR condition {self.name} has no params (c2_measured.yaml가 아직 비어 있음)")
        self.dists = {k: (AxisDistribution(v, root) if "per_axis" in v else Distribution(v, root)) for k, v in params.items()}
        self.scale = 1.0   # DR 커리큘럼: 샘플을 기본값 쪽으로 줄이는 배율 (0 = DR 없음, 1 = 목표 범위)

    def set_scale(self, s: float):
        self.scale = float(np.clip(s, 0.0, 1.0))

    def _draw(self, name: str, rng: np.random.Generator) -> np.ndarray:
        n, default = PARAM_SPECS[name]
        if name not in self.dists:
            return np.full(n, default, dtype=float)
        x = self.dists[name].sample(rng, n)
        return default + self.scale * (x - default)   # 범위가 기본값을 중심으로 선형으로 넓어짐

    def sample_episode(self, rng: np.random.Generator) -> EpisodeParams:
        return EpisodeParams(
            joint_offset=self._draw("joint_offset", rng),
            obs_bias=self._draw("obs_bias", rng),
            object_pos_error=self._draw("object_pos_error", rng),
            friction_scale=float(self._draw("friction_scale", rng)[0]),
            control_delay=max(0.0, float(self._draw("control_delay", rng)[0])),
            kp_scale=max(1e-3, float(self._draw("kp_scale", rng)[0])),
        )

    def sample_obs_noise(self, rng: np.random.Generator) -> np.ndarray:
        return self._draw("obs_noise", rng)
