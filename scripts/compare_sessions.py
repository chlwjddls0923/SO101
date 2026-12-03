"""두 실물 세션을 같은 (위치, 조건)끼리 나란히 놓는다 (2026-12-03): 12/2 본 평가(보정표 v1) 대 12/3 재평가(보정표 v2).

세션마다 보정표, 날짜, 조명이 달라 한 표로 검정하지 않는다 (docs/success_rule.md 12/3 절). 이 표는 같은 위치의 두 결과와,
판정 규칙과 무관한 집게 지표를 함께 보여 준다.
판정: 주 기준 = 실물 집게 15.83도(v1 환산 21도), 민감도 = 실물 17.46도(v2 환산 21도), 사람 판정 (scripts/rejudge_real.py 와 같은 함수).
집게 지표 (쥐고 있음 판정 구간): 정책이 본 값 중앙값(read), 실물 읽음값 중앙값(raw), 집게 명령 최솟값(cmd_min, 감김), 읽음값 - 명령 중앙값(block: 1도 미만이면 집게가 상자에 막히지 않음).
세션 b의 조건이 세션 a에도 있고 시행 수가 같으면 Fisher 정확 검정(양측)과 같은 위치 짝 비교(바뀐 위치 수, 정확 McNemar)를 붙인다.
예: python scripts/compare_sessions.py                                   # trials.csv 대 trials_v2.csv -> results/real_eval/session_compare.md
출력: results/real_eval/session_compare.md, session_compare.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact

from envs.common import PROJECT_ROOT, load_yaml
import rejudge_real as rj


def judge_rows(csv):
    task = load_yaml("configs/task.yaml")
    goal, tol = np.array(task["goal"]["pos"], float), task["success"]["tol_xy"]
    d = pd.read_csv(PROJECT_ROOT / csv)
    d = d[d.status != "estop"]
    rows = []
    keep = rj.RELEASE_DEG
    for _, r in d.iterrows():
        z = np.load(PROJECT_ROOT / f"data/real_eval/{r.log}.npz", allow_pickle=True)
        ang = rj.judge_angle_deg(z, rj.used_map(r))
        v = {}
        for thr, key in ((21.0, "rule"), (rj.raw_to_rule_deg(rj.RAW_V2_EQUIV_DEG), "rule_v2eq")):
            rj.RELEASE_DEG = thr
            k, p, inz, _ = rj.release_event(z, goal, tol, ang)
            v[key] = bool(r.raised_ever and k is not None and inz and r.success)
        rj.RELEASE_DEG = keep
        h = z["source"] == "fk_hold"
        m = {"read": np.nan, "raw": np.nan, "cmd_min": np.nan, "block": np.nan}
        if h.any() and "grip_raw" in z.files:
            k0 = int(np.argmax(h))
            raw, tg = np.rad2deg(z["grip_raw"]), np.rad2deg(z["target"][:, 5])
            m = {"read": float(np.median(np.rad2deg(z["q"][:, 5])[h])), "raw": float(np.median(raw[h])),
                 "cmd_min": float(tg[k0:].min()), "block": float(np.median((raw - tg)[h]))}
        rows.append({"pos_id": int(r.pos_id), "cond": r.cond, "round": int(r.get("round", 1)), "status": r.status, "human": bool(r.success), **v, **m,
                     "grip_map": r.get("grip_map"), "log": r.log})
    o = pd.DataFrame(rows)
    return o.sort_values("round").drop_duplicates(["pos_id", "cond"], keep="last")   # 같은 (위치, 조건)을 다시 했으면 마지막 것


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="results/real_eval/trials.csv", help="기준 세션 (12/2, 보정표 v1)")
    ap.add_argument("--b", default="results/real_eval/trials_v2.csv", help="비교 세션 (12/3, 보정표 v2)")
    ap.add_argument("--out", default="results/real_eval/session_compare")
    a = ap.parse_args()
    A, B = judge_rows(a.a), judge_rows(a.b)
    M = B.merge(A, on=["pos_id", "cond"], how="left", suffixes=("_b", "_a")).sort_values(["cond", "pos_id"])
    M.to_csv(PROJECT_ROOT / f"{a.out}.csv", index=False)
    yn = lambda x: "-" if pd.isna(x) else ("O" if x else "X")
    f1 = lambda x: "-" if pd.isna(x) else f"{x:.1f}"
    L = [f"# 세션 비교: {a.a} (a) 대 {a.b} (b)", "",
         "같은 (위치, 조건)끼리. 판정 O/X = 주 기준(실물 집게 15.83도), 괄호 = 사람 판정. 세션 b에 있는 시행만.",
         "read = 쥔 동안 정책이 본 값, raw = 실물 읽음값, cmd_min = 쥔 뒤 집게 명령 최솟값, block = 읽음값 - 명령 (1도 미만이면 집게가 상자에 막히지 않음). 단위 도.", ""]
    S = ["## 요약 (세션 b에 있는 위치만)", "", "| 조건 | 위치 수 | a 주 기준 | b 주 기준 | a 사람 | b 사람 | a 17.46도 | b 17.46도 | Fisher p (주 기준) | 짝: a만 성공 / b만 성공 | McNemar p | b cmd_min 중앙값 (a) | b에서 명령 -7도 아래로 감긴 시행 (a) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, g in M.groupby("cond"):
        g = g[g.rule_a.notna()]
        n = len(g)
        if n == 0:
            continue
        ka, kb = int(g.rule_a.sum()), int(g.rule_b.sum())
        p = fisher_exact([[ka, n - ka], [kb, n - kb]])[1]
        a_only, b_only = int((g.rule_a.astype(bool) & ~g.rule_b).sum()), int((~g.rule_a.astype(bool) & g.rule_b).sum())
        pm = binomtest(min(a_only, b_only), a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
        S.append(f"| {c} | {n} | {ka}/{n} | {kb}/{n} | {int(g.human_a.sum())}/{n} | {int(g.human_b.sum())}/{n} | {int(g.rule_v2eq_a.sum())}/{n} | {int(g.rule_v2eq_b.sum())}/{n} | "
                 f"{p:.3f} | {a_only} / {b_only} | {pm:.3f} | {f1(g.cmd_min_b.median())} ({f1(g.cmd_min_a.median())}) | {int((g.cmd_min_b <= -7).sum())} ({int((g.cmd_min_a <= -7).sum())}) |")
    L += S + ["", "n이 작으면(10) 검정은 참고만 한다. 해석 규칙은 docs/success_rule.md 12/3 절에 결과를 보기 전에 적어 두었다.", ""]
    for c, g in M.groupby("cond"):
        L += [f"## {c}", "", "| 위치 | a 판정 | b 판정 | a read / raw / cmd_min / block | b read / raw / cmd_min / block | b 상태 |", "|---|---|---|---|---|---|"]
        for _, r in g.iterrows():
            L.append(f"| {r.pos_id} | {yn(r.rule_a)} ({yn(r.human_a)}) | {yn(r.rule_b)} ({yn(r.human_b)}) | {f1(r.read_a)} / {f1(r.raw_a)} / {f1(r.cmd_min_a)} / {f1(r.block_a)} | "
                     f"{f1(r.read_b)} / {f1(r.raw_b)} / {f1(r.cmd_min_b)} / {f1(r.block_b)} | {r.status_b} |")
        L.append("")
    (PROJECT_ROOT / f"{a.out}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:len(S) + 8]))
    print("->", f"{a.out}.md")


if __name__ == "__main__":
    main()
