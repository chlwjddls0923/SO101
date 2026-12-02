"""results/gripper_states_{real,sim}.json -> configs/gripper_map.yaml (envs/gripper_map.py 설명 참고).
--box-from-trials: 상자 쥐기 실물 값을 measure_gripper.py(막힌 각도 - 6도 고정) 대신 실물 시행 기록에서 정책이 실제로 쥔 값
(쥐고 있음 구간의 grip_raw 중앙값)으로. 정책은 집게를 끝까지(-10도) 조여 실물이 더 눌린다 (2026-12-02 세 번째 시험: 6.9도, 보정 측정 10.0도).
시뮬은 단단해서 조이는 정도와 관계없이 17.1도.
예: python scripts/build_gripper_map.py
    python scripts/build_gripper_map.py --box-from-trials r1_pos07_C0sysid_1202_172117 r1_pos12_C0sysid_1202_172625
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from envs.common import PROJECT_ROOT

FREE_DEG = 25.0   # 이 각도 이상은 상자에 닿지 않는 자유 구간 (시뮬 상자 접촉 17.1 deg + 여유) -> 실물 = 시뮬


def main():
    import argparse
    import numpy as np
    ap = argparse.ArgumentParser()
    ap.add_argument("--box-from-trials", nargs="*", default=None)
    ap.add_argument("--contact", action="store_true",
                    help="v2 (2026-12-02 감사 후): 첫 접촉 각도(measure_gripper 막힌 각도 평균)를 17.1도에 두고 그 아래(더 조인 상태)는 17.1 근처로 포화. "
                         "조이는 힘에 따라 보정값이 17.1 밑으로 내려가 정책이 '상자 없음'으로 보던 문제 수정. 출력 configs/gripper_map_v2.yaml")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    r = json.loads((PROJECT_ROOT / "results/gripper_states_real.json").read_text())["summary"]
    s = json.loads((PROJECT_ROOT / "results/gripper_states_sim.json").read_text())["summary"]
    knots = [[round(r[k]["meas_mean_deg"], 2), round(s[k]["meas_mean_deg"], 2)] for k in ("b_empty_close", "c_box")]
    src_c = "results/gripper_states_real.json c_box (막힌 각도 - 6도 고정)"
    if a.box_from_trials:
        vals = []
        for name in a.box_from_trials:
            z = np.load(PROJECT_ROOT / f"data/real_eval/{name}.npz", allow_pickle=True)
            vals += list(np.rad2deg(z["grip_raw"][z["source"] == "fk_hold"]))
        knots[1][0] = round(float(np.median(vals)), 2)
        src_c = f"실물 시행 {a.box_from_trials}의 쥐고 있음 구간 grip_raw 중앙값 (정책이 끝까지 조임, {len(vals)}스텝)"
    if a.contact:
        real_all = json.loads((PROJECT_ROOT / "results/gripper_states_real.json").read_text())
        contact = float(np.mean([x["blocked_deg"] for x in real_all["c_box"]]))
        held = s["c_box"]["meas_mean_deg"]
        knots = [knots[0], [4.0, round(held - 0.2, 2)], [round(contact, 2), round(held, 2)]]
        src_c = f"v2: 첫 접촉 각도 {contact:.1f}도(measure_gripper 막힌 각도 평균) -> 시뮬 쥔 각도 {held:.1f}. 실물 4~{contact:.1f}도(더 조임)는 {held - 0.2:.1f}~{held:.1f}로 포화"
    knots += [[FREE_DEG, FREE_DEG], [round(r["a_open"]["meas_mean_deg"], 2), round(s["a_open"]["meas_mean_deg"], 2)]]
    head = ("# 집게 읽음값 보정: [실물 deg, 시뮬 deg] 구간 선형 (scripts/build_gripper_map.py로 생성, 직접 고치지 말 것)\n"
            "# 순서: 빈 집게 닫기, 상자 쥐기, 자유 구간 시작(같음), 완전히 열기. 출처 results/gripper_states_{real,sim}.json\n"
            f"# 상자 쥐기 실물 값 출처: {src_c}\n"
            "# 모든 조건에 같게 적용 (실물 관측에만, 명령은 그대로). 이유: envs/gripper_map.py\n")
    out = PROJECT_ROOT / (a.out or ("configs/gripper_map_v2.yaml" if a.contact else "configs/gripper_map.yaml"))
    out.write_text(head + yaml.safe_dump({"knots_deg": knots}))
    print(head + yaml.safe_dump({"knots_deg": knots}))


if __name__ == "__main__":
    main()
