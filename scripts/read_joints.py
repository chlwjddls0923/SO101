"""팔로워 관절 각도를 읽기만 한다 (토크를 켜지 않음, 로봇이 움직이지 않음).

LeRobot 기준(deg, 그리퍼 0~100)과 configs/joint_map.yaml로 변환한 시뮬 기준(deg)을 함께 출력한다.
예: python scripts/read_joints.py [--label 자세1]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

from envs.common import PROJECT_ROOT, load_yaml
from envs.joint_map import JointMap

NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    rc = load_yaml("configs/robot.yaml")
    f = PROJECT_ROOT / rc["calibration_dir"] / "robots/so_follower" / f"{rc['follower']['id']}.json"
    cal = {k: MotorCalibration(**v) for k, v in json.loads(f.read_text()).items()}
    motors = {n: Motor(i + 1, "sts3215", MotorNormMode.RANGE_0_100 if n == "gripper" else MotorNormMode.DEGREES)
              for i, n in enumerate(NAMES)}
    bus = FeetechMotorsBus(port=rc["follower"]["port"], motors=motors, calibration=cal)
    bus.connect()
    try:
        pos = bus.sync_read("Present_Position")
    finally:
        bus.port_handler.closePort()
    real = {f"{k}.pos": v for k, v in pos.items()}
    sim_deg = np.rad2deg(JointMap().real_to_sim(real))
    print(f"[{args.label}]")
    for n, s in zip(NAMES, sim_deg):
        unit = "(0~100)" if n == "gripper" else "deg"
        print(f"  {n:14s} real {pos[n]:8.1f} {unit:7s} -> sim {s:8.1f} deg")


if __name__ == "__main__":
    main()
