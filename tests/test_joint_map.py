import numpy as np
import pytest

from envs.joint_map import JointMap

def test_joint_map_roundtrip():
    jm = JointMap({"joints": {j: {"sign": s, "offset_deg": o} for j, s, o in
                              zip(["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
                                  [1, -1, 1, -1, 1], [0, 5, -3, 0, 90])},
                   "gripper": {"real_closed": 0, "real_open": 100, "sim_closed_rad": -0.17, "sim_open_rad": 1.74}})
    q = np.array([0.3, -0.5, 1.0, 0.2, -1.2, 0.8])
    q2 = jm.real_to_sim(jm.sim_to_real(q))
    assert np.allclose(q, q2)


def test_joint_map_identity_degrees():
    jm = JointMap({"joints": {j: {"sign": 1, "offset_deg": 0} for j in
                              ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]},
                   "gripper": {"real_closed": 0, "real_open": 100, "sim_closed_rad": -0.17453, "sim_open_rad": 1.74533}})
    real = {"shoulder_pan.pos": 90.0, "shoulder_lift.pos": 0.0, "elbow_flex.pos": -45.0,
            "wrist_flex.pos": 0.0, "wrist_roll.pos": 0.0, "gripper.pos": 0.0}
    q = jm.real_to_sim(real)
    assert np.allclose(q[:5], np.deg2rad([90, 0, -45, 0, 0]))
    assert q[5] == pytest.approx(-0.17453)


def test_joint_map_measured_2026_12_01():
    jm = JointMap("configs/joint_map.yaml")
    front = {"shoulder_pan.pos": 8.5, "shoulder_lift.pos": 0.0, "elbow_flex.pos": 0.0,
             "wrist_flex.pos": 0.0, "wrist_roll.pos": -90.0, "gripper.pos": 100.0}
    q = jm.real_to_sim(front)
    assert np.allclose(np.rad2deg(q[:5]), 0.0, atol=1e-9)   # 정면, 날이 위 = 시뮬 0 자세
    assert q[5] == pytest.approx(-0.17453 + np.deg2rad(125.0), abs=1e-4)
