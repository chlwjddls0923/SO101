"""정합 모델 비교: (A) 낮은 kp + 관절 마찰  vs  (B) 행동 지연 버퍼(실측 85~317 ms 범위) + kp/마찰 조정.

지표
- 관절 궤적 RMSE (deg, 8개 실물 기록 전체)
- 지연 재현: 기록별·관절별 교차상관 지연(ms)의 |실물 - 시뮬| 평균
- 속도 경향: 같은 궤적에서 50% 지연 / 25% 지연 비율 (실물은 1보다 작음)
출력: results/alignment_models.json
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from envs.common import PROJECT_ROOT
from replay_compare import delay_ms, run_sim

FILES = sorted(f for f in (PROJECT_ROOT / "results/replay").glob("*_0.[25]*_real.npz") if "hold" not in f.name)   # 맞춤용 25%/50% 8개
TRAJ = ["sine_seq", "sine_all", "sine_large", "pickplace"]


def evaluate(kp, dl, fr):
    errs, lag_err, lags = [], [], {}
    for f in FILES:
        d = np.load(f)
        sim = run_sim(d["cmds"], kp_scale=kp, delay_s=dl / 1000, fric_scale=fr)
        errs.append(np.rad2deg(sim - d["meas"]))
        lr = np.array([delay_ms(d["cmds"][:, j], d["meas"][:, j], max_ms=1000) for j in range(5)])
        ls = np.array([delay_ms(d["cmds"][:, j], sim[:, j], max_ms=1000) for j in range(5)])
        ok = ~np.isnan(lr) & ~np.isnan(ls)
        lag_err += list(np.abs(lr[ok] - ls[ok]))
        lags[f.stem] = {"real": lr.tolist(), "sim": ls.tolist()}
    e = np.vstack(errs)
    rmse = np.sqrt((e ** 2).mean(0))
    ratio_r, ratio_s = [], []
    for t in TRAJ:
        a, b = lags.get(f"{t}_0.25_real"), lags.get(f"{t}_0.50_real")
        if a and b:
            for j in range(5):
                if not any(np.isnan(x) for x in (a["real"][j], b["real"][j], a["sim"][j], b["sim"][j])) and a["real"][j] > 0 and a["sim"][j] > 0:
                    ratio_r.append(b["real"][j] / a["real"][j])
                    ratio_s.append(b["sim"][j] / a["sim"][j])
    return {"kp_scale": kp, "delay_ms": dl, "fric_scale": fr, "rmse_deg": rmse.round(3).tolist(),
            "mean_rmse": float(rmse.mean()), "lag_abs_err_ms": float(np.mean(lag_err)),
            "speed_ratio_real": float(np.mean(ratio_r)), "speed_ratio_sim": float(np.mean(ratio_s)), "lags": lags}


def main():
    rows = []
    grid_a = list(itertools.product([0.02, 0.03, 0.04], [0], [3, 5, 8]))
    grid_b = list(itertools.product([1.0, 0.3, 0.1, 0.05], [85, 133, 167, 200, 250], [1, 3, 5]))
    for fam, grid in [("A_lowkp", grid_a), ("B_delay", grid_b)]:
        for kp, dl, fr in grid:
            r = evaluate(kp, dl, fr)
            r["family"] = fam
            rows.append(r)
            print(f"{fam:8s} kp x{kp:<5} delay {dl:4d} ms fric x{fr:<3} | RMSE {r['mean_rmse']:.3f} | 지연오차 {r['lag_abs_err_ms']:6.1f} ms"
                  f" | 속도비 실물 {r['speed_ratio_real']:.2f} 시뮬 {r['speed_ratio_sim']:.2f}", flush=True)
    best = {}
    for fam in ["A_lowkp", "B_delay"]:
        fr = [r for r in rows if r["family"] == fam]
        best[fam] = {"by_rmse": min(fr, key=lambda r: r["mean_rmse"]), "by_lag": min(fr, key=lambda r: r["lag_abs_err_ms"])}
    raw = evaluate(1.0, 0, 1.0)
    out = {"files": [f.name for f in FILES], "raw": raw, "best": best, "grid": rows}
    (PROJECT_ROOT / "results/alignment_models.json").write_text(json.dumps(out, indent=2))
    print("\n기본값(kp x1, 지연 0, 마찰 x1): RMSE %.3f, 지연오차 %.1f ms" % (raw["mean_rmse"], raw["lag_abs_err_ms"]))
    for fam, b in best.items():
        for k, r in b.items():
            print(f"{fam} best {k}: kp x{r['kp_scale']} delay {r['delay_ms']} fric x{r['fric_scale']} | RMSE {r['mean_rmse']:.3f} "
                  f"{r['rmse_deg']} | 지연오차 {r['lag_abs_err_ms']:.1f} ms | 속도비 실물 {r['speed_ratio_real']:.2f} 시뮬 {r['speed_ratio_sim']:.2f}")


if __name__ == "__main__":
    main()
