"""실물 평가 분석 (B-7): 조건별 성공률 + Wilson 95% 신뢰구간, 조건 쌍 Fisher 정확 검정, 실패 유형, 위치(줄)별 성공률, 그래프.
예: python scripts/analyze_real.py                      # results/real_eval/trials.csv
    python scripts/analyze_real.py --csv results/real_eval/trials_test_dryrun.csv --out results/real_eval/summary_test_dryrun
출력: {out}.md, {out}.png
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from envs.common import PROJECT_ROOT

ORDER = ["C0raw", "C0sysid", "C1", "C2"]
LABEL = {"C0raw": "C0-raw (no correction)", "C0sysid": "C0-sysid (dynamics matched)", "C1": "C1 (guessed DR)", "C2": "C2 (measured DR)"}
FTYPES = ["perception", "reach", "grasp", "drop", "other"]


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/real_eval/trials.csv")
    ap.add_argument("--out", default="results/real_eval/summary")
    args = ap.parse_args()
    d = pd.read_csv(PROJECT_ROOT / args.csv)
    d = d[~d.status.isin(["estop"])]          # 비상정지로 중단한 시행은 제외 (다시 한 시행이 따로 기록됨)
    conds = [c for c in ORDER if c in set(d.cond)]
    L = [f"# 실물 평가 요약 ({args.csv})", "",
         f"시행 {len(d)}개, 조건 {len(conds)}개, 위치 {d.pos_id.nunique()}곳, 기간 {d.date.min()} ~ {d.date.max()}", "",
         "## 조건별 성공률", "", "| 조건 | 성공/시행 | 성공률 | Wilson 95% CI | 평균 소요 (s) |", "|---|---|---|---|---|"]
    stats = {}
    for c in conds:
        g = d[d.cond == c]
        k, n = int(g.success.sum()), len(g)
        lo, hi = wilson(k, n)
        stats[c] = (k, n, lo, hi)
        L.append(f"| {c} | {k}/{n} | {k / n:.2f} | [{lo:.2f}, {hi:.2f}] | {g.time_s.mean():.1f} |")
    L += ["", "## 조건 쌍 비교 (Fisher 정확 검정, 양측)", "", "| 비교 | 성공률 차이 | p |", "|---|---|---|"]
    for a, b in itertools.combinations(conds, 2):
        (ka, na, _, _), (kb, nb, _, _) = stats[a], stats[b]
        p = fisher_exact([[ka, na - ka], [kb, nb - kb]])[1]
        L.append(f"| {a} vs {b} | {kb / nb - ka / na:+.2f} | {p:.3f}{' *' if p < 0.05 else ''} |")
    L += ["", "검정이 여러 개라 p < 0.05 하나만으로 결론 내리지 않는다 (비교 수 " + str(len(conds) * (len(conds) - 1) // 2) + "개).", "",
          "## 실패 유형 (실패한 시행 수)", "", "| 조건 | " + " | ".join(FTYPES) + " | 안전 검사 중단 |", "|---|" + "---|" * (len(FTYPES) + 1)]
    for c in conds:
        g = d[(d.cond == c) & (~d.success)]
        L.append(f"| {c} | " + " | ".join(str(int((g.failure_type == t).sum())) for t in FTYPES) + f" | {int((g.status == 'safety').sum())} |")
    L += ["", "인식(perception) 유형은 실물에서 자동 판정하지 않는다(실제 위치를 모름). 사람이 수정한 경우만 집계된다.", "",
          "## 위치별 성공률 (앞쪽 거리 x 줄)", "", "| 조건 | " + " | ".join(f"x={x * 100:.0f} cm" for x in sorted(d.x.unique())) + " |",
          "|---|" + "---|" * d.x.nunique()]
    for c in conds:
        g = d[d.cond == c]
        L.append(f"| {c} | " + " | ".join(f"{int(g[g.x == x].success.sum())}/{len(g[g.x == x])}" for x in sorted(d.x.unique())) + " |")
    L += ["", "## 실행 조건", "",
          f"- 배치 오차(시작 검출 - 목표): x {d.place_err_x_mm.mean():+.1f} ± {d.place_err_x_mm.std():.1f} mm, y {d.place_err_y_mm.mean():+.1f} ± {d.place_err_y_mm.std():.1f} mm",
          f"- 제어 루프: 평균 {d.loop_ms_mean.mean():.1f} ms, 시행별 최대의 최댓값 {d.loop_ms_max.max():.0f} ms",
          f"- 관측에서 카메라 직접 검출 비율 평균 {d.frac_camera.mean():.2f}, 파지점 대체 비율 {d.frac_fk_hold.mean():.2f}",
          f"- 사람이 판정을 수정한 시행 {int((d.success != d.success_auto).sum())}개"]
    out = PROJECT_ROOT / args.out
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    # 그래프
    fig, ax = plt.subplots(figsize=(6, 3.6))
    xs = np.arange(len(conds))
    rate = [stats[c][0] / stats[c][1] for c in conds]
    err = [[r - stats[c][2] for r, c in zip(rate, conds)], [stats[c][3] - r for r, c in zip(rate, conds)]]
    ax.bar(xs, rate, yerr=err, capsize=5, color=["#888888", "#4c72b0", "#dd8452", "#55a868"][:len(conds)])
    ax.set_xticks(xs)
    ax.set_xticklabels([LABEL[c].replace(" (", "\n(") for c in conds], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("real success rate (Wilson 95% CI)")
    for x, c, r in zip(xs, conds, rate):
        ax.text(x, min(r + 0.03, 0.97), f"{stats[c][0]}/{stats[c][1]}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=150)
    print("\n".join(L))


if __name__ == "__main__":
    main()
