"""실물 기록 묶음 만들기 (2026-12-03): 12/2 본 평가(trials.csv)와 v2 집게 보정표 재평가(trials_v2.csv)를 session 열과 함께 한 파일로 합친다.
[12/3 정정] 이 묶음은 원자료 보관용이다. 조건 간 검정에는 쓰지 않는다: 세션마다 보정표, 날짜, 위치 구성이 달라 한 표로 검정하면 교란된다.
보고는 세션별로 한다 (docs/success_rule.md 12/3 절): 표 1 = analyze_real.py --csv results/real_eval/trials.csv, 표 2 = --csv results/real_eval/trials_v2.csv,
세션 사이는 scripts/compare_sessions.py 로 같은 위치끼리 나란히 놓는다.
--v2-conds 로 준 조건은 v2 기록의 줄을 쓰고(기본: v2 기록에 있는 조건 전부), 12/2 줄은 버리지 않고 session=1202_v1map 으로 함께 남긴다.
예: python scripts/merge_final_trials.py            # -> results/real_eval/trials_final.csv, rejudge_final.csv
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from envs.common import PROJECT_ROOT

R = PROJECT_ROOT / "results/real_eval"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="trials.csv")
    ap.add_argument("--v2", default="trials_v2.csv")
    ap.add_argument("--v2-conds", nargs="+", default=None, help="v2 기록에서 가져올 조건 (기본: v2 기록에 있는 조건 전부)")
    ap.add_argument("--out", default="trials_final.csv")
    a = ap.parse_args()
    base = pd.read_csv(R / a.base)
    base["session"] = "1202_v1map"
    parts = [base]          # 12/2 줄은 모두 남긴다 (값을 바꿔 넣지 않음)
    if (R / a.v2).exists():
        v2 = pd.read_csv(R / a.v2)
        v2["session"] = "1203_v2map"
        conds = a.v2_conds or sorted(set(v2.cond))
        parts.append(v2[v2.cond.isin(conds)])
        missing = set(conds) - set(v2.cond)
        if missing:
            print(f"[주의] v2 기록에 없는 조건 {sorted(missing)}")
    else:
        print(f"[주의] {a.v2} 없음 -> 12/2 기록만 들어감")
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(R / a.out, index=False)
    print(out.groupby(["cond", "session"]).size())
    for src in (a.base, a.v2):
        if (R / src).exists():
            subprocess.run([sys.executable, "scripts/rejudge_real.py", "--csv", f"results/real_eval/{src}"], check=True, capture_output=True)
    rj = pd.concat([pd.read_csv(R / s.replace("trials", "rejudge")) for s in (a.base, a.v2) if (R / s).exists()])
    rj[rj.log.isin(out.log)].to_csv(R / a.out.replace("trials", "rejudge"), index=False)
    print("->", a.out, "/", a.out.replace("trials", "rejudge"))


if __name__ == "__main__":
    main()
