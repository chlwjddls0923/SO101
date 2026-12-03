"""보고서 그림: (1) 실물 실패 유형 누적 막대, (2) 놓은 순간 위치 오차 상자그림 + 점 (12/2 본 평가, 12/3 세션).
실패 유형은 두 세션을 같은 기준으로 다시 묶는다 (주 판정 기준):
  no grasp or lift = 들어 올리지 못함 또는 기록 유형 grasp. 12/2 C1의 other 4개(위치 3, 7, 9, 19)는 기록상 빈 집게라 grasp로 센다 (docs/limitations.md)
  no release = 들었지만 집게를 실물 15.83도 이상 열지 않음 (시간 초과, 안전 정지)
  off target = 열었지만 놓은 순간 파지점 또는 상자가 목표 밖, 옮기다 떨어뜨림
위치 오차 = 놓은 순간 파지점과 목표의 x, y 차이 중 큰 쪽 (판정이 축마다 20 mm). grasp 실패는 상자가 없으므로 뺀다.
출력: results/real_eval/fig_failure_types.png, fig_release_error.png, fig_real_failures.csv
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from envs.common import PROJECT_ROOT

R = PROJECT_ROOT / "results/real_eval"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
TYPES = [("no grasp or lift", "#257de0"), ("no release", "#f47230"), ("off target", "#00b894")]
CONDS = ["C0raw", "C0sysid", "C1", "C2"]


def kind(r):
    if r.rule_success:
        return "success"
    if r.rule_failure_type == "grasp" or not r.raised_ever or (r.session == "12/2" and r.cond == "C1"):
        return "no grasp or lift"
    return "no release" if pd.isna(r.release_xy_err_mm) else "off target"


def main():
    D = []
    for tag, s in (("", "12/2"), ("_v2", "12/3"), ("_v2c0", "12/3")):
        t = pd.read_csv(R / f"trials{tag}.csv")
        D.append(pd.read_csv(R / f"rejudge{tag}.csv").merge(t[["log", "raised_ever"]], on="log").assign(session=s))
    d = pd.concat(D, ignore_index=True)
    d["kind"] = d.apply(kind, axis=1)
    d["err_mm"] = [np.nan if pd.isna(e) else max(abs(v) for v in ast.literal_eval(e)) for e in d.release_xy_err_mm]
    d.loc[d.kind == "no grasp or lift", "err_mm"] = np.nan
    d[["session", "pos_id", "cond", "kind", "err_mm", "log"]].to_csv(R / "fig_real_failures.csv", index=False)
    groups = [(s, c) for s in ("12/2", "12/3") for c in CONDS]
    ys = np.array([0, 1, 2, 3, 4.6, 5.6, 6.6, 7.6])
    names = [f"{c}  {s}  (n={int(((d.session == s) & (d.cond == c)).sum())})" for s, c in groups]

    def base(w, h):
        fig, ax = plt.subplots(figsize=(w, h))
        ax.set_yticks(ys, names, fontsize=9, color=INK)
        ax.invert_yaxis()
        ax.tick_params(length=0, labelcolor=INK)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for k in ("top", "right", "left", "bottom"):
            ax.spines[k].set_visible(False)
        return fig, ax
    fig, ax = base(7.6, 4.4)
    for y, (s, c) in zip(ys, groups):
        g = d[(d.session == s) & (d.cond == c)]
        x = 0.0
        for t, col in TYPES:
            v = int((g.kind == t).sum())
            if v:
                ax.barh(y, 100 * v / len(g), left=x, height=0.55, color=col, edgecolor="white", linewidth=1.5, label=t)
                ax.text(x + 50 * v / len(g), y, str(v), ha="center", va="center", fontsize=9, color=INK)
                x += 100 * v / len(g)
        if x == 0:
            ax.text(1, y, "no failures", va="center", fontsize=8, color=MUTED)
    ax.set_xlim(0, 100)
    ax.set_ylim(8.1, -0.5)
    ax.set_xlabel("failed trials (% of trials, number = count)", fontsize=9, color=MUTED)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c in TYPES], [t for t, _ in TYPES], loc="upper center", bbox_to_anchor=(0.45, 1.11), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(R / "fig_failure_types.png", dpi=160)
    fig, ax = base(7.6, 4.4)
    rng = np.random.default_rng(0)
    for y, (s, c) in zip(ys, groups):
        v = d[(d.session == s) & (d.cond == c)].err_mm.dropna().to_numpy()
        ax.boxplot(v, positions=[y], orientation="horizontal", widths=0.5, showfliers=False, manage_ticks=False, medianprops=dict(color=INK, lw=2),
                   boxprops=dict(color=MUTED), whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
        ax.scatter(v, y + rng.uniform(-0.14, 0.14, len(v)), s=26, color="#257de0", edgecolor="white", linewidth=0.8, zorder=3)
        ax.text(1.01, y, f"{len(v)} released", transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=MUTED)
    ax.axvline(20, color=INK, lw=1, ls="--")
    ax.text(20.4, -0.62, "tolerance 20 mm", fontsize=8, color=INK)
    ax.set_xlim(0, None)
    ax.set_xlabel("gripper offset from goal at release, larger of |dx|, |dy| (mm)", fontsize=9, color=MUTED)
    fig.tight_layout()
    fig.savefig(R / "fig_release_error.png", dpi=160)
    print(d.groupby(["session", "cond", "kind"]).size().unstack(fill_value=0).to_string())
    print(d.groupby(["session", "cond"]).err_mm.describe()[["count", "50%", "max"]].round(1).to_string())


if __name__ == "__main__":
    main()
