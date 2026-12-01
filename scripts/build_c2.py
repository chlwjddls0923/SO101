"""실측 결과(data/c2_measured) -> configs/dr/c2_measured.yaml.

- obs_bias   : 축별 정규분포, 평균 = 위치들의 평균 편향, 표준편차 = 위치 간 편향의 표준편차 (에피소드마다 고정)
- obs_noise  : 축별 정규분포, 평균 0, 표준편차 = 위치 내 프레임 간 흩어짐(풀링) (매 스텝)
- object_pos_error : x/y 정규분포, 평균 0, 표준편차 = 같은 위치 다시 놓기 5회의 흩어짐
- joint_offset : 관절별 정규분포, 평균 0, 표준편차 = sqrt(max(실물 반복 표준편차^2 - 정합 시뮬 반복 표준편차^2, 0))
                 (정합 시뮬이 마찰로 이미 만드는 방향 의존 오차는 빼고 나머지만)
- 측정하지 않은 파라미터(마찰 배율, kp 배율, 지연)는 C1과 같게 둔다 -> C1과 C2는 측정한 항목만 다르다.
예: python scripts/build_c2.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import yaml

from envs.common import PROJECT_ROOT, load_yaml

D = PROJECT_ROOT / "data/c2_measured"


def normal_axes(means, stds, unit):
    return {"per_axis": [{"type": "normal", "mean": float(m), "std": float(max(s, 1e-6)), "unit": unit} for m, s in zip(means, stds)]}


def main():
    det = json.loads((D / "detect_summary.json").read_text())["overall"]
    rep = json.loads((D / "joint_repeat_summary.json").read_text())
    simrep_p = D / "joint_repeat_summary_dryrun.json"
    sim_std = np.array(json.loads(simrep_p.read_text())["std_deg"]) if simrep_p.exists() else np.zeros(6)
    real_std = np.array(rep["std_deg"])
    resid = np.sqrt(np.maximum(real_std ** 2 - sim_std ** 2, 0.0))
    resid[5] = 0.0   # 그리퍼 제외
    c1 = load_yaml("configs/dr/c1_guess.yaml")["params"]
    params = {
        "obs_bias": normal_axes(det["bias_mean_mm"], det["bias_std_across_pos_mm"], "mm"),
        "obs_noise": normal_axes([0, 0, 0], det["jitter_pooled_std_mm"], "mm"),
        "object_pos_error": normal_axes([0, 0], det.get("placement_std_mm", [0, 0, 0])[:2], "mm"),
        "joint_offset": normal_axes([0] * 6, resid, "deg"),
        "friction_scale": c1["friction_scale"],
        "control_delay": c1["control_delay"],
        "kp_scale": c1["kp_scale"],
    }
    header = ("# C2: 실측 분포 DR (scripts/build_c2.py로 생성, 직접 고치지 말 것)\n"
              f"# 원자료: data/c2_measured/ (검출 {det.get('detect_rate', float('nan')):.3f} 검출률), 관절 반복 {rep['trials']}회 ({rep['date']})\n"
              f"# joint_offset 표준편차 = 실물 반복 {np.round(real_std, 3).tolist()} 에서 정합 시뮬 {np.round(sim_std, 3).tolist()} 를 뺀 나머지\n"
              "# friction_scale, control_delay, kp_scale은 측정하지 않아 C1과 같다\n")
    out = PROJECT_ROOT / "configs/dr/c2_measured.yaml"
    out.write_text(header + yaml.safe_dump({"name": "C2", "params": params}, sort_keys=False, allow_unicode=True))
    print(out.read_text())


if __name__ == "__main__":
    main()
