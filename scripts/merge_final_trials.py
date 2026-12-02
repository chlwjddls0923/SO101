"""최종 실물 표용 기록 합치기 (2026-12-03): 12/2 본 평가(trials.csv)에서 C0raw, C0sysid, C1을 쓰고, C2는 v2 집게 보정표 재평가(trials_v2.csv)로 바꾼다.
12/2 C2 결과는 집게 보정표 v1 오류로 교란됐다 (results/audit_2026-12-02.md). 각 줄에 session 열을 붙인다.
예: python scripts/merge_final_trials.py            # -> results/real_eval/trials_final.csv, rejudge_final.csv
    python scripts/analyze_real.py --csv results/real_eval/trials_final.csv --out results/real_eval/summary_final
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
    ap.add_argument("--v2-conds", nargs="+", default=["C2"], help="v2 기록으로 바꿀 조건")
    ap.add_argument("--out", default="trials_final.csv")
    a = ap.parse_args()
    base = pd.read_csv(R / a.base)
    base["session"] = "1202_v1map"
    keep = base[~base.cond.isin(a.v2_conds)]
    parts = [keep]
    if (R / a.v2).exists():
        v2 = pd.read_csv(R / a.v2)
        v2["session"] = "1203_v2map"
        parts.append(v2[v2.cond.isin(a.v2_conds)])
        missing = set(a.v2_conds) - set(v2.cond)
        if missing:
            print(f"[주의] v2 기록에 없는 조건 {sorted(missing)} -> 최종 표에서 빠짐")
    else:
        print(f"[주의] {a.v2} 없음 -> {a.v2_conds} 는 최종 표에서 빠짐 (12/2 값은 교란되어 쓰지 않음)")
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
