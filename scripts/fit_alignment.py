"""4-3 정합 파라미터 찾기: 실물 재생 기록(results/replay/*_real.npz)에 맞도록 시뮬의 kp 배율과 제어 지연을 격자 탐색.

목표: 실물 측정 궤적과 시뮬 측정 궤적 사이의 관절별 RMSE(deg)를 최소화.
예: python scripts/fit_alignment.py --files results/replay/sine_seq_0.25_real.npz
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from envs.common import PROJECT_ROOT
from replay_compare import delay_ms, run_sim

NAMES = ["pan", "lift", "elbow", "wflex", "roll", "grip"]


def score(files, kp, delay, fric=1.0):
    errs = []
    for f in files:
        d = np.load(f)
        sim = run_sim(d["cmds"], kp_scale=kp, delay_s=delay, fric_scale=fric)
        errs.append(np.rad2deg(sim - d["meas"]))
    e = np.vstack(errs)
    return np.sqrt((e ** 2).mean(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--kp", nargs="+", type=float, default=[1.0, 0.3, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005])
    ap.add_argument("--delay-ms", nargs="+", type=float, default=[0, 33, 67, 100, 150, 200])
    ap.add_argument("--fric", nargs="+", type=float, default=[1.0], help="관절 frictionloss 배율 (데드밴드/정지 마찰 근사)")
    ap.add_argument("--out", default="results/alignment_fit.json")
    args = ap.parse_args()
    rows = []
    for kp, dl, fr in itertools.product(args.kp, args.delay_ms, args.fric):
        r = score(args.files, kp, dl / 1000, fr)
        rows.append({"kp_scale": kp, "delay_ms": dl, "fric_scale": fr, "rmse_deg": r.round(3).tolist(), "mean_rmse": float(r.mean())})
        print(f"kp x{kp:<6} delay {dl:5.0f} ms fric x{fr:<4} | RMSE " + " ".join(f"{x:5.2f}" for x in r) + f" | mean {r.mean():.3f}", flush=True)
    best = min(rows, key=lambda x: x["mean_rmse"])
    base = {"kp_scale": 1.0, "delay_ms": 0.0, "fric_scale": 1.0}
    rb = score(args.files, 1.0, 0.0, 1.0)
    base.update(rmse_deg=rb.round(3).tolist(), mean_rmse=float(rb.mean()))
    per_file = {}
    for fpath in args.files:
        b0, b1 = score([fpath], 1.0, 0.0, 1.0), score([fpath], best["kp_scale"], best["delay_ms"] / 1000, best["fric_scale"])
        per_file[Path(fpath).name] = {"before": b0.round(3).tolist(), "after": b1.round(3).tolist()}
    # 지연 지표(교차상관)도 같이 비교
    d = np.load(args.files[0])
    sim_b = run_sim(d["cmds"], kp_scale=best["kp_scale"], delay_s=best["delay_ms"] / 1000, fric_scale=best["fric_scale"])
    lag = lambda m: [delay_ms(d["cmds"][:, j], m[:, j], max_ms=1500) for j in range(6)]
    out = {"files": args.files, "before": base, "after": best,
           "lag_ms_real": lag(d["meas"]), "lag_ms_sim_before": lag(run_sim(d["cmds"])), "lag_ms_sim_after": lag(sim_b),
           "per_file": per_file, "grid": rows}
    (PROJECT_ROOT / args.out).write_text(json.dumps(out, indent=2))
    print("\n조정 전 (kp x1, 지연 0):", base["rmse_deg"], "mean", round(base["mean_rmse"], 3))
    print(f"조정 후 (kp x{best['kp_scale']}, 지연 {best['delay_ms']} ms, 마찰 x{best['fric_scale']}):", best["rmse_deg"], "mean", round(best["mean_rmse"], 3))
    for k, v in per_file.items():
        print(f"  {k}: 전 {np.mean(v['before']):.3f} -> 후 {np.mean(v['after']):.3f}")
    print("교차상관 지연 ms  real:", out["lag_ms_real"], " sim 전:", out["lag_ms_sim_before"], " sim 후:", out["lag_ms_sim_after"])


if __name__ == "__main__":
    main()
