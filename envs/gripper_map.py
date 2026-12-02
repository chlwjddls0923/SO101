"""집게 읽음값 보정 (2026-12-02): 실물 집게 각도 -> 시뮬 기준 각도, 단조 구간 선형.

실측(scripts/measure_gripper.py, results/gripper_states_{real,sim}.json):
  (a) 완전히 열기 실물 99.5 / 시뮬 99.9, (b) 빈 집게 닫기 -9.1 / -9.9, (c) 상자(3.8 cm) 쥐기 10.0 / 17.1 deg
  -> 양 끝은 1도 안에서 맞고 상자를 쥘 때만 7도 차이 = 0점 문제가 아니라 손가락/상자 접촉의 물리 차이.
상수 오프셋은 열림/닫힘 양 끝을 7도 어긋나게 하므로, 세 상태를 그대로 잇는 구간 선형 대응을 쓴다.
상자 접촉 위(25 deg 이상)는 자유 구간이라 거의 그대로. 실물 관측(정책 입력, 쥠 판정)에만 쓰고 명령은 바꾸지 않는다.
설정: configs/gripper_map.yaml (scripts/build_gripper_map.py)
"""
from __future__ import annotations

import numpy as np

from envs.common import load_yaml


class GripperMap:
    def __init__(self, path: str = "configs/gripper_map.yaml"):
        k = load_yaml(path)["knots_deg"]
        self.real = np.deg2rad([p[0] for p in k])
        self.sim = np.deg2rad([p[1] for p in k])
        assert np.all(np.diff(self.real) > 0) and np.all(np.diff(self.sim) > 0)

    def to_sim(self, g_real):
        return float(np.interp(g_real, self.real, self.sim, left=g_real - self.real[0] + self.sim[0],
                               right=g_real - self.real[-1] + self.sim[-1]))

    def to_real(self, g_sim):
        return float(np.interp(g_sim, self.sim, self.real, left=g_sim - self.sim[0] + self.real[0],
                               right=g_sim - self.sim[-1] + self.real[-1]))
