"""정합 모델 검증: 맞출 때 쓰지 않은 실물 기록(100% 속도, 상자 쥔 상태)에서 모델 A/B/순수 지연을 비교.
출력: results/alignment_validation.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from envs.common import PROJECT_ROOT
from replay_compare import delay_ms, run_sim

MODELS = {
    "기본값 (kp x1)": (1.0, 0, 1.0),
    "A: kp x0.03 + 마찰 x5": (0.03, 0, 5.0),
    "B: 지연 85 ms + kp x0.05 + 마찰 x5": (0.05, 85, 5.0),
    "순수 지연 133 ms (kp x1)": (1.0, 133, 1.0),
}
VALID = {"100%": ["sine_all_1.00_real.npz", "sine_large_1.00_real.npz", "pickplace_high_1.00_real.npz"],
         "상자 쥠 50%": ["sine_large_hold_0.50_real.npz"]}


def main():
    out = {}
    for group, files in VALID.items():
        joints = list(range(5)) if "상자" in group else list(range(6))   # 상자: 그리퍼는 물체에 막혀 비교 제외
        lag_joints = [1, 2, 3] if any("large" in f for f in files) and "상자" in group else joints
        out[group] = {}
        for name, (kp, dl, fr) in MODELS.items():
            errs, lag_err, lag_pairs, sag = [], [], [], []
            for fn in files:
                d = np.load(PROJECT_ROOT / "results/replay" / fn)
                c, m = d["cmds"], d["meas"]
                s = run_sim(c, kp_scale=kp, delay_s=dl / 1000, fric_scale=fr)
                errs.append(np.rad2deg(s[:, joints] - m[:, joints]))
                for j in lag_joints:
                    lr, ls = delay_ms(c[:, j], m[:, j], max_ms=1500), delay_ms(c[:, j], s[:, j], max_ms=1500)
                    if not (np.isnan(lr) or np.isnan(ls)):
                        lag_err.append(abs(lr - ls))
                        lag_pairs.append((lr, ls))
                sag.append(np.rad2deg((m[:, 2] - c[:, 2]).mean() - (s[:, 2] - c[:, 2]).mean()))
            e = np.vstack(errs)
            rmse = np.sqrt((e ** 2).mean(0))
            out[group][name] = {"rmse_deg": rmse.round(3).tolist(), "mean_rmse": float(rmse.mean()),
                                "lag_abs_err_ms": float(np.mean(lag_err)), "lag_real_sim_ms": lag_pairs,
                                "elbow_mean_offset_diff_deg": float(np.mean(sag))}
            print(f"[{group}] {name:30s} RMSE {rmse.mean():.3f} {rmse.round(2).tolist()} | 지연오차 {np.mean(lag_err):6.1f} ms"
                  f" | 팔꿈치 평균 처짐 차(실물-시뮬) {np.mean(sag):+.2f} deg", flush=True)
    (PROJECT_ROOT / "results/alignment_validation.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
