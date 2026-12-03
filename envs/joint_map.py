"""실물(LeRobot) <-> 시뮬 관절 각도 변환. configs/joint_map.yaml 사용."""
from __future__ import annotations

import numpy as np

from envs.common import load_yaml

BODY = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


class JointMap:
    def __init__(self, cfg: dict | str = "configs/joint_map.yaml"):
        cfg = cfg if isinstance(cfg, dict) else load_yaml(cfg)
        self.sign = np.array([cfg["joints"][j]["sign"] for j in BODY], float)
        self.offset = np.deg2rad([cfg["joints"][j]["offset_deg"] for j in BODY])
        g = cfg["gripper"]
        self.g_real = (float(g["real_closed"]), float(g["real_open"]))
        self.g_sim = (float(g["sim_closed_rad"]), float(g["sim_open_rad"]))

    def real_to_sim(self, real: dict[str, float]) -> np.ndarray:
        """LeRobot 관측 dict ('shoulder_pan.pos' 등, deg / 0~100) -> 시뮬 관절 6개 (rad)."""
        deg = np.array([real[f"{j}.pos"] for j in BODY], float)
        body = self.sign * np.deg2rad(deg) + self.offset
        t = (real["gripper.pos"] - self.g_real[0]) / (self.g_real[1] - self.g_real[0])
        return np.append(body, self.g_sim[0] + t * (self.g_sim[1] - self.g_sim[0]))

    def sim_to_real(self, q: np.ndarray) -> dict[str, float]:
        """시뮬 관절 6개 (rad) -> LeRobot send_action dict."""
        q = np.asarray(q, float)
        deg = np.rad2deg((q[:5] - self.offset) / self.sign)
        t = (q[5] - self.g_sim[0]) / (self.g_sim[1] - self.g_sim[0])
        out = {f"{j}.pos": float(v) for j, v in zip(BODY, deg)}
        out["gripper.pos"] = float(self.g_real[0] + t * (self.g_real[1] - self.g_real[0]))
        return out
