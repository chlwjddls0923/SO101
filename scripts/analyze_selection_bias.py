"""조건별 BC 시연의 선택 편향: IK 성공 에피소드만 쓰면 DR 샘플이 쉬운 쪽으로 치우친다.
수집과 같은 시드(123 + k), 같은 DART 노이즈로 IK를 돌려 에피소드별 DR 값과 성공 여부를 기록하고
전체 시도 분포 vs 성공 에피소드 분포를 비교한다 (평균, 표준편차, KS 통계량).
예: python scripts/analyze_selection_bias.py --cond C1 --episodes 1500
출력: results/selection_bias_{cond}.json, .csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from envs.common import PROJECT_ROOT, load_yaml
from envs.scripted import ScriptedPickPlace
from envs.so101_pick_place import SO101PickPlaceEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="C1")
    ap.add_argument("--episodes", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()
    tr, bc = load_yaml("configs/train.yaml"), load_yaml("configs/bc.yaml")
    env = SO101PickPlaceEnv(tr["conditions"][args.cond],
                            task_config=(tr.get("task_overrides") or {}).get(args.cond, tr.get("task_config")))
    sp = ScriptedPickPlace(env)
    noise = bc["demos"]["exec_noise_std"]
    rng = np.random.default_rng(args.seed)
    rows = []
    for k in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + k)
        sp.reset()
        p = env.params
        nz = []
        while True:
            a = sp(obs)
            obs, r, te, tr_, info = env.step(np.clip(a + rng.normal(0, noise, a.shape), -1, 1))
            nz.append(np.linalg.norm(env._obj_det - env.obj_pos()) if hasattr(env, "_obj_det") else np.nan)
            if te or tr_:
                break
        row = {"k": k, "success": bool(info["is_success"]), "failure": info["failure_type"] or "",
               "friction_scale": p.friction_scale, "control_delay_ms": p.control_delay * 1000, "kp_scale": p.kp_scale,
               "joint_offset_abs_mean_deg": float(np.degrees(np.abs(p.joint_offset[:5]).mean())),
               "object_pos_error_cm": float(np.linalg.norm(p.object_pos_error) * 100),
               "obs_err_mean_cm": float(np.nanmean(nz) * 100)}
        for j in range(5):
            row[f"joint_offset_{j}_deg"] = float(np.degrees(p.joint_offset[j]))
        rows.append(row)
    df = pd.DataFrame(rows)
    s = df[df.success]
    cols = ["friction_scale", "control_delay_ms", "kp_scale", "joint_offset_abs_mean_deg", "object_pos_error_cm", "obs_err_mean_cm"]
    comp = {}
    for c in cols:
        ks = ks_2samp(df[c], s[c])
        comp[c] = {"all_mean": round(float(df[c].mean()), 4), "success_mean": round(float(s[c].mean()), 4),
                   "all_std": round(float(df[c].std()), 4), "success_std": round(float(s[c].std()), 4),
                   "ks_stat": round(float(ks.statistic), 4), "ks_p": float(ks.pvalue)}
        # 구간별 성공률 (사분위)
        q = pd.qcut(df[c], 4, duplicates="drop")
        comp[c]["success_rate_by_quartile"] = {str(k): round(float(v), 3) for k, v in df.groupby(q, observed=True).success.mean().items()}
    out = {"cond": args.cond, "episodes": len(df), "success_rate": float(df.success.mean()), "params": comp,
           "note": "성공 에피소드만 시연으로 쓰면 이 분포(success_*)로 학습된다. ks_stat이 클수록 치우침이 크다."}
    (PROJECT_ROOT / f"results/selection_bias_{args.cond}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    df.to_csv(PROJECT_ROOT / f"results/selection_bias_{args.cond}.csv", index=False)
    print(f"{args.cond}: 성공률 {df.success.mean():.3f} ({len(df)}회)")
    for c, v in comp.items():
        print(f"  {c:28s} 전체 {v['all_mean']:8.3f}  성공 {v['success_mean']:8.3f}  KS {v['ks_stat']:.3f} (p={v['ks_p']:.2g})  사분위별 성공률 {list(v['success_rate_by_quartile'].values())}")


if __name__ == "__main__":
    main()
