"""실물 시행을 고정된 성공 규칙(docs/success_rule.md)으로 기록(data/real_eval/*.npz)에서 다시 판정한다.
규칙: 정책이 상자를 들어 올린 뒤(raised) 처음으로 집게를 연 시점(쥐고 있음 판정이 풀리고 집게 명령이 열림 쪽으로 증가)에
      파지점이 목표 구역(x, y 각 +-2 cm) 안이고 (놓은 시점 = 집게가 25도 이상 열린 첫 시점), 상자가 실제로 구역 안에 놓였으면(사람 확인) 성공. 그 뒤 동작(재파지, 안전 정지)은 무시.
      정책이 시간 초과까지 놓지 않으면(스크립트가 놓음) 실패(other).
예: python scripts/rejudge_real.py [--csv results/real_eval/trials.csv]
출력: 표 (기존 판정과 다른 시행 표시), results/real_eval/rejudge{tag}.csv (csv 이름의 trials -> rejudge)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from envs.common import PROJECT_ROOT, load_yaml


RELEASE_DEG = 21.0   # 놓기 각도 (docs/success_rule.md): 상자를 쥔 각도 17.1도 + 4도 (실물 집게 눌림 폭 약 3도보다 큼). 2026-12-02 사용자 결정


def release_event(z, goal, tol):
    """들어 올린 뒤(쥐고 있음 구간이 있은 뒤) 집게가 처음으로 RELEASE_DEG 이상 열린 시점 = 놓은 시점.
    쥐고 있음 판정(명령이 측정보다 3도 이상 닫힘)은 '놓을까 말까' 하며 명령을 조금 열 때도 풀려서 놓은 시점으로 쓰지 않는다."""
    src, gp, q = z["source"], z["gp"], z["q"]
    held = src == "fk_hold"
    if not held.any():
        return None, None, False, np.nan
    k0 = int(np.argmax(held))
    for k in range(k0, len(src)):
        if np.rad2deg(q[k, 5]) >= RELEASE_DEG:
            p = gp[k]
            inz = bool(np.all(np.abs(p[:2] - goal) <= tol))
            return k, p, inz, float(z["t"][k])
    return None, None, False, np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/real_eval/trials.csv")
    a = ap.parse_args()
    task = load_yaml("configs/task.yaml")
    goal = np.array(task["goal"]["pos"], float)
    tol = task["success"]["tol_xy"]
    d = pd.read_csv(PROJECT_ROOT / a.csv)
    d = d[d.status != "estop"]   # 비상정지로 중단한 시행은 제외 (같은 위치/조건을 다시 한 시행이 따로 기록됨)
    rows = []
    for _, r in d.iterrows():
        z = np.load(PROJECT_ROOT / f"data/real_eval/{r.log}.npz", allow_pickle=True)
        k, p, inz, t_rel = release_event(z, goal, tol)
        script = bool(r.get("script_release", False)) if pd.notna(r.get("script_release", np.nan)) else False
        released = k is not None and not (script and k is None)
        # 상자가 실제로 구역 안 = 사람 확인(기존 사람 판정). 사람이 실패로 본 시행은 상자가 구역 밖(또는 안 집힘)
        box_in_zone = bool(r.success)
        rule = bool(r.raised_ever and released and inz and box_in_zone)
        if rule:
            ftype = ""
        elif not r.raised_ever or (r.failure_type == "grasp"):
            ftype = r.failure_type if isinstance(r.failure_type, str) else "grasp"
        elif k is None:
            ftype = "other"          # 들었지만 시간 초과까지 놓지 않음 (스크립트가 놓은 경우 포함)
        elif not inz:
            ftype = r.failure_type if isinstance(r.failure_type, str) and r.failure_type != "grasp" else "other"
        else:
            ftype = r.failure_type if isinstance(r.failure_type, str) else "other"
        rows.append({"pos_id": r.pos_id, "cond": r.cond, "status": r.status, "old_success": bool(r.success),
                     "rule_success": rule, "rule_failure_type": ftype, "release_t_s": round(t_rel, 2),
                     "release_xy_err_mm": None if p is None else np.round((p[:2] - goal) * 1000, 1).tolist(),
                     "release_height_mm": None if p is None else round(float(p[2]) * 1000, 1),
                     "script_release": script, "changed": rule != bool(r.success), "log": r.log})
    o = pd.DataFrame(rows)
    out = Path(a.csv).name.replace("trials", "rejudge")
    o.to_csv(PROJECT_ROOT / "results/real_eval" / out, index=False)
    print("->", out)
    print(o.drop(columns=["log"]).to_string())
    print("\n바뀐 시행:", int(o.changed.sum()))
    print(o.groupby("cond").agg(old=("old_success", "sum"), rule=("rule_success", "sum"), n=("rule_success", "size")))


if __name__ == "__main__":
    main()
