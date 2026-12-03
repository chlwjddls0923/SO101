"""성공 판정 기준 민감도 분석: 실물(사람 판정 / 놓기 각도 21도 / 21도 v2 환산 / 25도)과 시뮬(원래 판정 / 21도 / 25도)을 조건별로 한 표에.
시뮬 = 실물 대리 환경(정합 동역학 + 실물 관측 방식 all), 실물에서 쓰는 시드의 60회 + 시드 10개 중앙값 (scripts/eval_sim_release_rule.py).
gap = 시뮬 - 실물 (주 기준 21도끼리).
예: python scripts/success_rule_sensitivity.py                                        # 12/2 본 평가 -> results/real_eval/success_rule_sensitivity.md
    python scripts/success_rule_sensitivity.py --csv results/real_eval/trials_v2.csv  # -> success_rule_sensitivity_v2.md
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
    """실물 판정 수. 문턱은 실물 집게 각도 기준(세션 보정표와 무관, scripts/rejudge_real.py judge_angle_deg):
    r21 = 주 기준(실물 15.83도 = v1 환산 21도), r21v2 = 실물 17.46도(v2 세션에서 정책이 본 값 21도), r25 = 25도(두 보정표 공통)."""
    task = load_yaml("configs/task.yaml")
    goal, tol = np.array(task["goal"]["pos"], float), task["success"]["tol_xy"]
    d = pd.read_csv(PROJECT_ROOT / csv)
    d = d[d.status != "estop"]
    out = {c: {"n": 0, "human": 0, "r21": 0, "r21v2": 0, "r25": 0} for c in CONDS}
    keep = rj.RELEASE_DEG
    for _, r in d.iterrows():
        z = np.load(PROJECT_ROOT / f"data/real_eval/{r.log}.npz", allow_pickle=True)
        ang = rj.judge_angle_deg(z, rj.used_map(r))
        o = out[r.cond]
        o["n"] += 1
        o["human"] += bool(r.success)
        for thr, key in ((21.0, "r21"), (rj.raw_to_rule_deg(rj.RAW_V2_EQUIV_DEG), "r21v2"), (25.0, "r25")):
            rj.RELEASE_DEG = thr
            k, p, inz, _ = rj.release_event(z, goal, tol, ang)
            o[key] += bool(r.raised_ever and k is not None and inz and r.success)
    rj.RELEASE_DEG = keep
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/real_eval/trials.csv")
    ap.add_argument("--out", default=None, help="기본: csv 이름의 trials -> success_rule_sensitivity (trials_v2.csv -> success_rule_sensitivity_v2.md). 다른 기록의 표를 덮어쓰지 않게")
    a = ap.parse_args()
    out_path = a.out or str(Path(a.csv).with_name(Path(a.csv).stem.replace("trials", "success_rule_sensitivity") + ".md"))
    rc = real_counts(a.csv)
    s = pd.concat([pd.read_csv(f) for f in sorted((PROJECT_ROOT / "results").glob("sim_release_rule_*.csv"))])
    L = [f"# 성공 판정 기준 민감도 ({a.csv})", "",
         "주 기준 = 놓기 각도 21도 (docs/success_rule.md, 12/2 짝수 40시행 결과를 본 뒤 정한 기준). 실물 사람 판정 = 정책이 스스로 놓고 상자가 목표 안인지 눈으로 확인.",
         "실물 문턱은 실물 집게 읽음값 기준이라 세션의 보정표와 무관하다: 21도 = 실물 15.83도(v1 환산 21도, 주 기준), 21도(v2 환산) = 실물 17.46도(보정표 v2에서 정책이 본 값 21도), 25도 = 두 보정표 공통.",
         "시뮬 = 실물 대리 환경(정합 동역학 + 실물 관측 방식 all), 실물에서 쓰는 시드, 위치 20곳 (결정론적이라 3회 반복은 같은 결과) / 괄호 = 시드 10개 중앙값. 시뮬 원래 판정 = 집게 34.4도 이상 + 구역 안 + 정지.", "",
         "| 조건 | 실물 사람 | 실물 21도 (주 기준) | 실물 21도 (v2 환산) | 실물 25도 | 시뮬 원래 | 시뮬 21도 | 시뮬 25도 | gap 21도 (시뮬-실물) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for c in CONDS:
        o = rc[c]
        if o["n"] == 0:
            continue
        g = s[s.cond == f"BCcond3_{c}"]
        seed = pick_seed(c, "BCcond3").name
        dep = g[g.seed == seed].iloc[0]
        cell = lambda col: f"{dep[col + '_rate']:.2f} ({g[col + '_rate'].median():.2f})"
        n = o["n"]
        L.append(f"| {c} ({seed}) | {o['human']}/{n} | {o['r21']}/{n} | {o['r21v2']}/{n} | {o['r25']}/{n} | {cell('native')} | {cell('rule21')} | {cell('rule25')} | "
                 f"{dep['rule21_rate'] - o['r21'] / n:+.2f} |")
    (PROJECT_ROOT / out_path).write_text("\n".join(L) + "\n")
    print("->", out_path)
    print("\n".join(L))


if __name__ == "__main__":
    main()
