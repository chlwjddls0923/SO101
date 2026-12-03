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

ORDER = ["C0raw", "C0sysid", "C1", "C2", "C2prov"]
LABEL = {"C0raw": "C0-raw (no correction)", "C0sysid": "C0-sysid (dynamics matched)", "C1": "C1 (guessed DR)",
         "C2": "C2 (measured DR)", "C2prov": "C2-prov (provisional DR)"}
COLORS = {"C0raw": "#888888", "C0sysid": "#4c72b0", "C1": "#dd8452", "C2": "#55a868", "C2prov": "#8fbf9a"}
FTYPES = ["perception", "reach", "grasp", "drop", "other"]


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def sim_reference(prefix: str, policies: dict) -> pd.DataFrame:
    """실물 대리 환경(정합 동역학 + 실물 관측 방식 all, scripts/eval_obs_pipeline.py) 시뮬 성공률.
    - deployed: 실물에서 쓰는 시드(eval_real.pick_seed) 하나의 k/n + Wilson CI  <- 실물 성공률과 직접 비교할 값
    - seeds: 시드 10개 중앙값 + 시드 부트스트랩 95% CI (학습 운의 퍼짐)"""
    from eval_real import pick_seed
    f = PROJECT_ROOT / "results/obs_pipeline.csv"
    d = pd.read_csv(f)
    d = d[d["mode"] == "all"]
    rows, rng = [], np.random.default_rng(0)
    for c in ORDER:
        g = d[d.cond == f"{prefix}_{c}"]
        if not len(g):
            continue
        seed = policies.get(c) or (pick_seed(c, prefix).name if pick_seed(c, prefix) else None)
        dep = g[g.seed == seed]
        k, n = (int(dep.successes.iloc[0]), int(dep.n.iloc[0])) if len(dep) else (np.nan, np.nan)
        div = 1
        if len(dep):   # DR/노이즈가 없는 결정론적 환경이라 같은 위치의 3회 반복은 완전히 같은 결과 -> 유효 시행은 위치 20곳 (2026-12-03 감사)
            fl = [int(dep[f"fail_{t}"].iloc[0]) for t in FTYPES]
            assert n == 60 and all(x % 3 == 0 for x in [k, *fl]), (c, k, n, fl)
            div, k, n = 3, k // 3, n // 3
        lo, hi = wilson(k, n) if len(dep) else (np.nan, np.nan)
        v = g.success_rate.to_numpy()
        b = np.median(rng.choice(v, (10000, len(v))), 1)
        fails = {t: int(g[f"fail_{t}"].sum()) for t in FTYPES}
        rows.append({"cond": c, "seed": seed, "k": k, "n": n, "rate": k / n if len(dep) else np.nan, "lo": lo, "hi": hi,
                     "seed_median": float(np.median(v)), "seed_lo": float(np.percentile(b, 2.5)), "seed_hi": float(np.percentile(b, 97.5)),
                     "seed_min": float(v.min()), "seed_max": float(v.max()), "n_seeds": len(v),
                     "occluded_frac": float(dep.occluded_frac.iloc[0]) if len(dep) else np.nan,
                     "fk_hold_frac": float(dep.fk_hold_frac.iloc[0]) if len(dep) else np.nan,
                     **{f"sim_fail_{t}": int(dep[f"fail_{t}"].iloc[0]) // div if len(dep) else 0 for t in FTYPES}})
    return pd.DataFrame(rows)


def sim_vs_real(prefix: str, real: pd.DataFrame | None, out: Path):
    """시뮬(실물 대리 환경) vs 실물 표와 그래프. 실물이 없으면 실물 칸은 비워 둔다."""
    pol = {}
    if real is not None and "policy" in real:
        for c, g in real.groupby("cond"):
            pol[c] = str(g.policy.iloc[0]).split("/")[-1]
    s = sim_reference(prefix, pol)
    L = [f"# 시뮬 vs 실물 ({prefix}, 실물 대리 환경 = 정합 동역학 + 실물 관측 방식)", "",
         "시뮬 = 실물에서 쓰는 시드 하나의 성공/시행 (평가 격자 20곳, 결정론적 환경이라 3회 반복은 같은 결과여서 n = 20) + Wilson 95% CI. 참고로 시드 10개 중앙값 [부트스트랩 CI].",
         "gap = 시뮬 - 실물 (같은 정책). 실물 칸이 비어 있으면 아직 평가 전.", "",
         "| 조건 | 정책 시드 | 시뮬 성공/시행 | 시뮬 성공률 [CI] | 시드 10개 중앙값 [CI] | 실물 성공/시행 | 실물 성공률 [CI] | gap (시뮬-실물) |",
         "|---|---|---|---|---|---|---|---|"]
    rr = {}
    for _, r in s.iterrows():
        c = r.cond
        if real is not None and c in set(real.cond):
            g = real[real.cond == c]
            k, n = int(g.success.sum()), len(g)
            lo, hi = wilson(k, n)
            rr[c] = (k, n, lo, hi)
            rcell, rate_cell, gap = f"{k}/{n}", f"{k / n:.2f} [{lo:.2f}, {hi:.2f}]", f"{r.rate - k / n:+.2f}"
        else:
            rcell, rate_cell, gap = "", "", ""
        L.append(f"| {c} | {r.seed} | {r.k}/{r.n} | {r.rate:.2f} [{r.lo:.2f}, {r.hi:.2f}] | "
                 f"{r.seed_median:.2f} [{r.seed_lo:.2f}, {r.seed_hi:.2f}] | {rcell} | {rate_cell} | {gap} |")
    L += ["", "## 실패 유형: 시뮬(실물 쓰는 시드, 위치 20곳) vs 실물", "", "| 조건 | " + " | ".join(f"{t} 시뮬/실물" for t in FTYPES) + " |",
          "|---|" + "---|" * len(FTYPES)]
    for _, r in s.iterrows():
        g = real[(real.cond == r.cond) & (~real.success)] if real is not None and r.cond in set(real.cond) else None
        L.append(f"| {r.cond} | " + " | ".join(f"{r[f'sim_fail_{t}']}/{'' if g is None else int((g.failure_type == t).sum())}" for t in FTYPES) + " |")
    L += ["", "## 관측 경로 점검: 카메라 직접 검출 비율 (시뮬 가림 모델 vs 실물)", "",
          "| 조건 | 시뮬 가림 비율 | 시뮬 파지점 대체 비율 | 실물 카메라 비율 | 실물 파지점 대체 비율 |", "|---|---|---|---|---|"]
    for _, r in s.iterrows():
        g = real[real.cond == r.cond] if real is not None and r.cond in set(real.cond) else None
        L.append(f"| {r.cond} | {r.occluded_frac:.2f} | {r.fk_hold_frac:.2f} | {'' if g is None else f'{g.frac_camera.mean():.2f}'} | "
                 f"{'' if g is None else f'{g.frac_fk_hold.mean():.2f}'} |")
    L += ["", "시뮬 가림 모델은 로봇 몸체 근처에서 가림을 실제보다 많게 판정한다는 근거가 있다(docs/limitations.md). "
          "실물의 '마지막 값' 비율 = 1 - 카메라 - 파지점 대체."]
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    # 그래프: 조건마다 시뮬(진한 색) / 실물(옅은 색, 없으면 빈 칸 + '미실시')
    fig, ax = plt.subplots(figsize=(7, 3.8))
    xs = np.arange(len(s))
    w = 0.38
    for i, (_, r) in enumerate(s.iterrows()):
        col = COLORS[r.cond]
        ax.bar(i - w / 2, r.rate, w, yerr=[[max(r.rate - r.lo, 0)], [max(r.hi - r.rate, 0)]], capsize=4, color=col, edgecolor="black", linewidth=0.5)
        ax.text(i - w / 2, min(r.hi + 0.02, 1.0), f"{r.k}/{r.n}", ha="center", fontsize=7)
        if r.cond in rr:
            k, n, lo, hi = rr[r.cond]
            ax.bar(i + w / 2, k / n, w, yerr=[[max(k / n - lo, 0)], [max(hi - k / n, 0)]], capsize=4, color=col, alpha=0.45, hatch="//",
                   edgecolor="black", linewidth=0.5)
            ax.text(i + w / 2, min(hi + 0.02, 1.0), f"{k}/{n}", ha="center", fontsize=7)
        else:
            ax.bar(i + w / 2, 1.0, w, fill=False, edgecolor="#bbbbbb", linestyle="--", linewidth=0.8)
            ax.text(i + w / 2, 0.5, "real\nnot yet", ha="center", va="center", fontsize=7, color="#888888")
    ax.set_xticks(xs)
    ax.set_xticklabels([LABEL[c].replace(" (", "\n(") for c in s.cond], fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("success rate (Wilson 95% CI)")
    ax.set_title(f"sim (real-proxy env, solid) vs real (hatched) - {prefix}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=150)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/real_eval/trials.csv")
    ap.add_argument("--out", default="results/real_eval/summary")
    ap.add_argument("--policy-prefix", default="BCcond3", help="시뮬 비교에 쓸 정책 묶음 (BCcond3 = v3)")
    ap.add_argument("--rule", choices=["rule21", "human"], default="rule21",
                    help="성공 판정: rule21 = docs/success_rule.md (놓기 각도 21도, scripts/rejudge_real.py), human = 사람 판정")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    real_path = PROJECT_ROOT / args.csv
    sim_out = PROJECT_ROOT / f"{args.out}_sim_vs_real"
    if not real_path.exists():
        print(f"[알림] 실물 기록 없음 ({args.csv}) -> 시뮬 vs 실물 표/그래프만 실물 칸을 비운 채로 만듭니다")
        sim_out.parent.mkdir(parents=True, exist_ok=True)
        sim_vs_real(args.policy_prefix, None, sim_out)
        return
    d = pd.read_csv(real_path)
    if args.rule == "rule21":
        rj_path = real_path.with_name(real_path.name.replace("trials", "rejudge"))
        if not rj_path.exists():
            raise SystemExit(f"{rj_path.name} 없음: 먼저 python scripts/rejudge_real.py --csv {args.csv}")
        rj = pd.read_csv(rj_path)[["log", "rule_success", "rule_failure_type"]]
        d = d.merge(rj, on="log", how="left")
        miss = d[d["rule_success"].isna() & ~d.status.isin(["estop"])]
        if len(miss):   # 판정이 없는 시행은 NaN -> bool 변환에서 성공으로 세어지므로 멈춘다 (2026-12-03 감사)
            raise SystemExit(f"{rj_path.name} 에 판정이 없는 시행 {len(miss)}개 (예: {miss.log.iloc[0]}): 먼저 python scripts/rejudge_real.py --csv {args.csv}")
        d["success_human"] = d["success"]
        d["success"] = d["rule_success"].astype(bool)
        d["failure_type"] = d["rule_failure_type"].where(~d["success"], np.nan)
    d = d[~d.status.isin(["estop"])]          # 비상정지로 중단한 시행은 제외 (다시 한 시행이 따로 기록됨)
    conds = [c for c in ORDER if c in set(d.cond)]
    L = [f"# 실물 평가 요약 ({args.csv}, 판정: {'놓기 각도 21도 규칙 (docs/success_rule.md)' if args.rule == 'rule21' else '사람 판정'})", "",
         f"시행 {len(d)}개, 조건 {len(conds)}개, 위치 {d.pos_id.nunique()}곳, 기간 {d.date.min()} ~ {d.date.max()}", "",
         "## 조건별 성공률", "", "| 조건 | 성공/시행 | 성공률 | Wilson 95% CI | 평균 소요 (s) |", "|---|---|---|---|---|"]
    stats = {}
    for c in conds:
        g = d[d.cond == c]
        k, n = int(g.success.sum()), len(g)
        lo, hi = wilson(k, n)
        stats[c] = (k, n, lo, hi)
        L.append(f"| {c} | {k}/{n} | {k / n:.2f} | [{lo:.2f}, {hi:.2f}] | {g.time_s.mean():.1f} |")
    L += ["", "## 조건 쌍 비교 (Fisher 정확 검정, 양측, Holm 보정)", "", "| 비교 | 성공률 차이 | p | Holm 보정 p |", "|---|---|---|---|"]
    pairs = list(itertools.combinations(conds, 2))
    ps = []
    for a, b in pairs:
        (ka, na, _, _), (kb, nb, _, _) = stats[a], stats[b]
        ps.append(fisher_exact([[ka, na - ka], [kb, nb - kb]])[1])
    m = len(ps)
    order = np.argsort(ps)
    holm = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):          # Holm: 작은 p부터 (m - rank)배, 단조 증가로 맞춤, 1로 자름
        run = max(run, min(1.0, (m - rank) * ps[i]))
        holm[i] = run
    for (a, b), p, ph in zip(pairs, ps, holm):
        (ka, na, _, _), (kb, nb, _, _) = stats[a], stats[b]
        L.append(f"| {a} vs {b} | {kb / nb - ka / na:+.2f} | {p:.3f} | {ph:.3f}{' *' if ph < 0.05 else ''} |")
    L += ["", f"비교 {m}개에 Holm 보정 적용 (* = 보정 p < 0.05).", "",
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
    err = [[max(r - stats[c][2], 0) for r, c in zip(rate, conds)], [max(stats[c][3] - r, 0) for r, c in zip(rate, conds)]]
    ax.bar(xs, rate, yerr=err, capsize=5, color=[COLORS[c] for c in conds])
    ax.set_xticks(xs)
    ax.set_xticklabels([LABEL[c].replace(" (", "\n(") for c in conds], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("real success rate (Wilson 95% CI)")
    for x, c, r in zip(xs, conds, rate):
        ax.text(x, min(r + 0.03, 0.97), f"{stats[c][0]}/{stats[c][1]}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=150)
    print("\n".join(L))
    sim_vs_real(args.policy_prefix, d, sim_out)


if __name__ == "__main__":
    main()
