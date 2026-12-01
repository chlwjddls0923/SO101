"""실측 결과(data/c2_measured) -> configs/dr/c2_measured.yaml.

- obs_bias   : 축별 정규분포, 평균 0, 표준편차 = 핸드-아이 보정 자세별 잔차(카메라 - 순기구학)의 표준편차 (에피소드마다 고정)
               한계: 순기구학 기준 보정이라 관절 오프셋 오차가 섞이고, 편향 평균은 보정에서 0이 되어 알 수 없다
- obs_noise  : 축별 정규분포, 평균 0, 표준편차 = 위치 내 프레임 간 흩어짐(풀링) (매 스텝)
- object_pos_error : x/y 정규분포, 평균 0, 표준편차 = 배치 화면을 보고 사람이 놓은 위치의 오차 (검출 기준)
- joint_offset : 관절별 정규분포, 평균 0, 표준편차 = sqrt(max(실물 반복 표준편차^2 - 정합 시뮬 반복 표준편차^2, 0))
                 (정합 시뮬이 마찰로 이미 만드는 방향 의존 오차는 빼고 나머지만)
- kp_scale: 정합 실측 범위 (빈손 x0.03 ~ 상자 쥠 x0.02 -> 기본값 대비 x0.67~1.0)
- 측정하지 않은 파라미터(물체 마찰 배율, 지연)는 C1과 같게 둔다 -> C1과 C2는 측정한 항목만 다르다.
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
    he = json.loads((PROJECT_ROOT / "results/handeye_calib.json").read_text())
    rep = json.loads((D / "joint_repeat_summary.json").read_text())
    simrep_p = D / "joint_repeat_summary_dryrun.json"
    sim_std = np.array(json.loads(simrep_p.read_text())["std_deg"]) if simrep_p.exists() else np.zeros(6)
    real_std = np.array(rep["std_deg"])
    resid = np.sqrt(np.maximum(real_std ** 2 - sim_std ** 2, 0.0))
    resid[5] = 0.0   # 그리퍼 제외
    # 편향의 퍼짐: 핸드-아이 자세별 잔차(카메라 - 순기구학)의 축별 표준편차. 평균은 보정에서 0으로 맞춰짐(한계)
    rows = he["rows"]
    T = np.array(he["T_robot_cam"]); o = np.array(he["marker_in_gripper_m"])
    res = np.array([(T[:3, :3] @ np.array(r["p_cam"]) + T[:3, 3]) - (np.array(r["R_g"]) @ o + np.array(r["t_g"])) for r in rows]) * 1000
    bias_std = res.std(0)
    c1 = load_yaml("configs/dr/c1_guess.yaml")["params"]
    params = {
        "obs_bias": normal_axes([0, 0, 0], bias_std, "mm"),
        "obs_noise": normal_axes([0, 0, 0], det["jitter_pooled_std_mm"], "mm"),
        "object_pos_error": normal_axes([0, 0], det["placement_err_std_mm"][:2], "mm"),
        "joint_offset": normal_axes([0] * 6, resid, "deg"),
        "friction_scale": c1["friction_scale"],
        "control_delay": c1["control_delay"],
        # kp: 정합 실측에서 빈손 x0.03, 상자 쥠 x0.02가 맞음 (results/alignment.md 보완) -> 정합 값 기준 x0.67~1.0
        "kp_scale": {"type": "uniform", "low": 0.67, "high": 1.0, "unit": "scale"},
    }
    header = ("# C2: 실측 분포 DR (scripts/build_c2.py로 생성, 직접 고치지 말 것)\n"
              f"# 원자료: data/c2_measured/ (검출률 {det.get('detect_rate', float('nan')):.3f}), results/handeye_calib.json, 관절 반복 {rep['trials']}회 ({rep['date']})\n"
              f"# obs_bias: 핸드-아이 잔차 축별 표준편차 {np.round(bias_std, 2).tolist()} mm, 평균 0.\n"
              "#   한계: 외부 보정이 순기구학 기준이라 관절 오프셋 오차가 카메라 편향에 섞이고, 편향의 평균은 알 수 없다(보정에서 0으로 맞춰짐)\n"
              "# obs_noise: 위치별 프레임 간 흩어짐(풀링). object_pos_error: 배치 화면 보고 놓은 사람 배치 오차(검출 기준)\n"
              f"# joint_offset 표준편차 = 실물 반복 {np.round(real_std, 3).tolist()} 에서 정합 시뮬 {np.round(sim_std, 3).tolist()} 를 뺀 나머지\n"
              "# kp_scale은 정합 실측(빈손~상자) 범위, friction_scale과 control_delay는 측정하지 않아 C1과 같다\n")
    out = PROJECT_ROOT / "configs/dr/c2_measured.yaml"
    out.write_text(header + yaml.safe_dump({"name": "C2", "params": params}, sort_keys=False, allow_unicode=True))
    print(out.read_text())


if __name__ == "__main__":
    main()
