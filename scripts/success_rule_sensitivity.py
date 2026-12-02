"""성공 판정 기준 민감도 분석: 실물(사람 판정 / 놓기 각도 21도 / 25도)과 시뮬(원래 판정 / 21도 / 25도)을 조건별로 한 표에.
시뮬 = 실물 대리 환경(정합 동역학 + 실물 관측 방식 all), 실물에서 쓰는 시드의 60회 + 시드 10개 중앙값 (scripts/eval_sim_release_rule.py).
gap = 시뮬 - 실물 (주 기준 21도끼리).
예: python scripts/success_rule_sensitivity.py
출력: results/real_eval/success_rule_sensitivity.md
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from envs.common import PROJECT_ROOT, load_yaml
import rejudge_real as rj
from eval_real import pick_seed

CONDS = ["C0raw", "C0sysid", "C1", "C2"]


def real_counts(csv="results/real_eval/trials.csv"):
    task = load_yaml("configs/task.yaml")
    goal, tol = np.array(task["goal"]["pos"], float), task["success"]["tol_xy"]
    d = pd.read_csv(PROJECT_ROOT / csv)
    d = d[d.status != "estop"]
    out = {c: {"n": 0, "human": 0, "r21": 0, "r25": 0} for c in CONDS}
    for _, r in d.iterrows():
        z = np.load(PROJECT_ROOT / f"data/real_eval/{r.log}.npz", allow_pickle=True)
        o = out[r.cond]
        o["n"] += 1
        o["human"] += bool(r.success)
        for ang, key in ((21.0, "r21"), (25.0, "r25")):
            rj.RELEASE_DEG = ang
            k, p, inz, _ = rj.release_event(z, goal, tol)
            o[key] += bool(r.raised_ever and k is not None and inz and r.success)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/real_eval/trials.csv")
    ap.add_argument("--out", default="results/real_eval/success_rule_sensitivity.md")
    a = ap.parse_args()
    rc = real_counts(a.csv)
    s = pd.concat([pd.read_csv(f) for f in sorted((PROJECT_ROOT / "results").glob("sim_release_rule_*.csv"))])
    L = ["# 성공 판정 기준 민감도 (2026-12-02)", "",
         "주 기준 = 놓기 각도 21도 (docs/success_rule.md, 짝수 40시행 결과를 본 뒤 정한 기준). 실물 사람 판정 = 정책이 스스로 놓고 상자가 목표 안인지 눈으로 확인.",
         "시뮬 = 실물 대리 환경(정합 동역학 + 실물 관측 방식 all), 실물에서 쓰는 시드 60회 / 괄호 = 시드 10개 중앙값. 시뮬 원래 판정 = 집게 34.4도 이상 + 구역 안 + 정지.", "",
         "| 조건 | 실물 사람 | 실물 21도 | 실물 25도 | 시뮬 원래 | 시뮬 21도 | 시뮬 25도 | gap 21도 (시뮬-실물) |",
         "|---|---|---|---|---|---|---|---|"]
    for c in CONDS:
        o = rc[c]
        g = s[s.cond == f"BCcond3_{c}"]
        seed = pick_seed(c, "BCcond3").name
        dep = g[g.seed == seed].iloc[0]
        cell = lambda col: f"{dep[col + '_rate']:.2f} ({g[col + '_rate'].median():.2f})"
        n = max(o["n"], 1)
        L.append(f"| {c} ({seed}) | {o['human']}/{o['n']} | {o['r21']}/{o['n']} | {o['r25']}/{o['n']} | {cell('native')} | {cell('rule21')} | {cell('rule25')} | "
                 f"{dep['rule21_rate'] - o['r21'] / n:+.2f} |")
    (PROJECT_ROOT / a.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
