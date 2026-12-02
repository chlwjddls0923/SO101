"""실물 시행별 점검표 (2026-12-02): 쥔 뒤 집게 읽음값(원래/보정), 쥐고 있음 판정 유지, 목표에서 집게 명령 최댓값, 최종 위치-목표 거리.
예: python scripts/inspect_real_trials.py --csv results/real_eval/trials_test3.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from envs.common import PROJECT_ROOT, load_yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    a = ap.parse_args()
    task = load_yaml("configs/task.yaml")
    goal = np.array(task["goal"]["pos"], float)
    tol = task["success"]["tol_xy"]
    closed_max = task["failure"]["gripper_closed_max"]
    d = pd.read_csv(PROJECT_ROOT / a.csv)
    print("| 위치 | 조건 | 결과 | 쥔 뒤 grip_raw / 보정 (deg) | 쥐고 있음 판정 (구간 수, 시간) | 목표 근처 집게 명령 최대 (deg) | 최종-목표 거리 (mm) |")
    print("|---|---|---|---|---|---|---|")
    for _, r in d.iterrows():
        z = np.load(PROJECT_ROOT / f"data/real_eval/{r.log}.npz", allow_pickle=True)
        q, tg, gp, src = z["q"], z["target"], z["gp"], z["source"]
        raw = z["grip_raw"] if "grip_raw" in z else q[:, 5]
        held = src == "fk_hold"
        segs = int(np.sum(np.diff(np.r_[0, held.astype(int)]) == 1))
        sec = held.sum() / 30.0
        hr = f"{np.rad2deg(np.median(raw[held])):.1f} / {np.rad2deg(np.median(q[held, 5])):.1f}" if held.any() else "-"
        near = np.linalg.norm(gp[:, :2] - goal, axis=1) <= 2 * tol
        gmax = f"{np.rad2deg(tg[near, 5].max()):.1f}" if near.any() else "목표 근처 안 감"
        fe = f"{r.final_err_mm:.0f}" if pd.notna(r.final_err_mm) else "검출 안 됨"
        res = "성공" if r.success else f"실패({r.failure_type})"
        print(f"| {r.pos_id} | {r.cond} | {res} | {hr} | {segs}구간, {sec:.1f} s | {gmax} | {fe} |")


if __name__ == "__main__":
    main()
