"""시드별 성공률 요약: 중앙값 + 95% 신뢰구간(시드 부트스트랩, 10000회, 백분위) + 시드별 값 + 최소~최대.
예: python scripts/summarize_seeds.py results/sim_eval_bccond_v2.csv --out results/bccond_v2_summary.md --title "조건별 BC v2"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(x, (n, len(x)), replace=True), axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    args = ap.parse_args()
    d = pd.concat([pd.read_csv(f) for f in args.csv])
    d["seed_n"] = d["seed"].str.replace("seed", "").astype(int)
    lines = [f"# {args.title}", "",
             "중앙값 [95% CI: 시드 부트스트랩 10000회 백분위] / 최소~최대 / 시드별 값(시드 번호 순). 정책마다 평가 격자 20곳 x 10회 = 200회.", ""]
    envs = [e for e in ["C0", "C0raw", "C1", "C2"] if e in set(d.eval_env)]
    lines.append("| 정책 | 시드 수 | " + " | ".join(f"{e} 환경" for e in envs) + " |")
    lines.append("|---|---|" + "---|" * len(envs))
    per_seed = []
    for cond, g in d.groupby("cond", sort=False):
        cells = []
        for e in envs:
            x = g[g.eval_env == e].sort_values("seed_n")["success_rate"].to_numpy()
            if len(x) == 0:
                cells.append("-")
                continue
            lo, hi = boot_ci(x)
            cells.append(f"**{np.median(x):.3f}** [{lo:.3f}, {hi:.3f}] / {x.min():.2f}~{x.max():.2f}")
            per_seed.append(f"- {cond} on {e}: " + ", ".join(f"{v:.2f}" for v in x))
        lines.append(f"| {cond} | {g.seed_n.nunique()} | " + " | ".join(cells) + " |")
    lines += ["", "## 시드별 값", ""] + per_seed
    Path(args.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
