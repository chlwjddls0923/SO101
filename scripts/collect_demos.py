"""IK 규칙 정책 시연 수집 (C0, 학습 분포: 랜덤 위치 + yaw). configs/bc.yaml의 demos 설정 사용.
예: python scripts/collect_demos.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from envs.common import PROJECT_ROOT, load_yaml
from envs.scripted import ScriptedPickPlace
from envs.so101_pick_place import SO101PickPlaceEnv


def main():
    cfg = load_yaml("configs/bc.yaml")["demos"]
    env = SO101PickPlaceEnv(cfg["dr_config"], task_config=cfg.get("task_config", "configs/task.yaml"))
    sp = ScriptedPickPlace(env)
    rng = np.random.default_rng(cfg["seed"])
    noise = float(cfg.get("exec_noise_std", 0.0))
    O, A, E = [], [], []
    n_ok, t0 = 0, time.time()
    for k in range(cfg["episodes"]):
        obs, _ = env.reset(seed=cfg["seed"] + k)
        sp.reset()
        eo, ea = [], []
        while True:
            a = sp(obs)
            eo.append(obs)
            ea.append(a)
            a_exec = np.clip(a + rng.normal(0, noise, a.shape), -1, 1) if noise > 0 else a
            obs, r, te, tr, info = env.step(a_exec)
            if te or tr:
                break
        n_ok += 0
        if info["is_success"] or cfg.get("keep_failed", False):
            O += eo
            A += ea
            E += [k] * len(eo)
        n_ok += int(info["is_success"])
    out = PROJECT_ROOT / cfg["out"]
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"exec_noise_std={noise}")
    np.savez_compressed(out, obs=np.array(O, np.float32), act=np.array(A, np.float32), ep=np.array(E))
    print(f"attempts={cfg['episodes']} successes={n_ok} ({n_ok / cfg['episodes']:.3f}) pairs={len(O)} "
          f"time={time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
