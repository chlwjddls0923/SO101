"""C1에서 IK 정답 정책 실패 원인 분석.
(a) DR 파라미터를 하나씩만 켠 환경, (b) 오라클(물리 조건은 C1, 정보 오차(관절 오프셋, 관측 노이즈)는 0) 에서 IK 정책 성공률.
(c) C1 실패 에피소드별 DR 샘플 값과 실패의 관계.
출력: results/ik_c1_analysis.csv, results/ik_c1_episodes.csv
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from envs.common import PROJECT_ROOT, load_yaml
from envs.scripted import ScriptedPickPlace
from envs.so101_pick_place import SO101PickPlaceEnv

N = 200
C1 = load_yaml("configs/dr/c1_guess.yaml")["params"]
POS = [(p["x"], p["y"]) for p in load_yaml("configs/eval_positions.yaml")["positions"]]


def run(params: dict, name: str, keep_eps=False):
    env = SO101PickPlaceEnv({"name": name, "params": params} if params else "configs/dr/c0.yaml")
    sp = ScriptedPickPlace(env)
    res, eps = Counter(), []
    for k in range(N):
        obs, info0 = env.reset(seed=7000 + k, options={"object_xy": POS[k % len(POS)]})
        sp.reset()
        while True:
            obs, r, te, tr, info = env.step(sp(obs))
            if te or tr:
                break
        res[info["failure_type"] or "success"] += 1
        if keep_eps:
            d = info0["dr"]
            row = {"episode": k, "pos_id": k % len(POS), "x": POS[k % len(POS)][0], "y": POS[k % len(POS)][1],
                   "result": info["failure_type"] or "success", **{f"off_{j}": v for j, v in zip(
                       ["pan", "lift", "elbow", "wflex", "roll", "grip"], d["joint_offset_deg"])},
                   "place_err_x_cm": d["object_pos_error_cm"][0], "place_err_y_cm": d["object_pos_error_cm"][1],
                   "init_det_err_mm": float(np.linalg.norm(np.array(env.log["obj_det"][0]) - np.array(env.log["obj_true"][0])) * 1000),
                   "friction_scale": d["friction_scale"], "delay_ms": d["control_delay_ms"], "kp_scale": d["kp_scale"]}
            eps.append(row)
    out = {"setting": name, "n": N, "success_rate": res["success"] / N, **{f"n_{t}": res.get(t, 0) for t in
           ["success", "reach", "grasp", "drop", "other", "perception"]}}
    print(out, flush=True)
    return out, eps


def main():
    rows = []
    rows.append(run({}, "C0 (DR 없음)")[0])
    full, eps = run(C1, "C1 전체", keep_eps=True)
    rows.append(full)
    for k in C1:
        rows.append(run({k: C1[k]}, f"C1 중 {k}만")[0])
    oracle = {k: v for k, v in C1.items() if k not in ("joint_offset", "obs_noise")}
    rows.append(run(oracle, "오라클: C1에서 관절 오프셋·관측 노이즈 제외 (물리 조건만)")[0])
    tag = sys.argv[1] if len(sys.argv) > 1 else ""
    pd.DataFrame(rows).to_csv(PROJECT_ROOT / f"results/ik_c1_analysis{tag}.csv", index=False)
    pd.DataFrame(eps).to_csv(PROJECT_ROOT / f"results/ik_c1_episodes{tag}.csv", index=False)


if __name__ == "__main__":
    main()
