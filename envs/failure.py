"""실패 유형 판정 (계획서 5절). 시뮬과 실물이 같은 함수를 쓴다.

입력은 에피소드 동안 매 제어 스텝에 기록한 값이다.
- obj_true:  실제 물체 좌표 (시뮬: 시뮬 상태, 실물: 사람이 놓은 위치 등 기준값), (T, 3)
- obj_det:   정책이 본 검출 좌표 (시뮬: 노이즈를 넣은 값, 실물: 카메라 검출), (T, 3)
- grasp_pt:  그리퍼 파지점 좌표 (시뮬/실물 모두 순기구학), (T, 3)
- gripper_q: 그리퍼 관절각 (rad), (T,)
- goal_xy:   목표 구역 중심 (2,)
"""
from __future__ import annotations

import numpy as np

FAILURE_TYPES = ("perception", "reach", "grasp", "drop", "other")


def classify_failure(success: bool, obj_true, obj_det, grasp_pt, gripper_q, goal_xy,
                     rest_z: float, dt: float, cfg: dict) -> str | None:
    """성공이면 None, 실패면 FAILURE_TYPES 중 처음 걸린 유형을 돌려준다.

    cfg는 configs/task.yaml의 failure 절과 success.tol_xy를 합친 dict다.
    'other'는 계획서의 4유형 어디에도 걸리지 않는 실패(예: 들어서 목표 근처까지 옮겼지만 놓지 못함)다.
    """
    if success:
        return None
    obj_true = np.asarray(obj_true, float)
    obj_det = np.asarray(obj_det, float)
    grasp_pt = np.asarray(grasp_pt, float)
    gripper_q = np.asarray(gripper_q, float)
    goal_xy = np.asarray(goal_xy, float)

    # 1. 인식: 시작 구간의 평균 검출 오차
    n = max(1, int(round(cfg["perception_window_s"] / dt)))
    det_err = np.linalg.norm(obj_det[:n] - obj_true[:n], axis=1).mean()
    if det_err > cfg["perception_err_m"]:
        return "perception"

    # 2. 도달: 파지점이 물체 중심 reach_dist 안으로 한 번도 들어오지 못함
    d = np.linalg.norm(grasp_pt - obj_true, axis=1)
    if d.min() > cfg["reach_dist_m"]:
        return "reach"

    # 3. 파지: 그리퍼가 닫혔지만 물체가 grasp_lift 이상 올라오지 않음
    closed = gripper_q <= cfg["gripper_closed_max"]
    height = obj_true[:, 2] - rest_z
    lifted = height >= cfg["grasp_lift_m"]
    if closed.any() and not lifted.any():
        return "grasp"

    # 4. 낙하: 들어 올린 뒤 목표 구역 밖에서 떨어짐
    if lifted.any():
        t_lift = int(np.argmax(lifted))
        after = slice(t_lift, None)
        down = height[after] < cfg["grasp_lift_m"] * 0.5
        if down.any():
            t_down = t_lift + int(np.argmax(down))
            xy = obj_true[t_down, :2]
            if np.max(np.abs(xy - goal_xy)) > cfg["tol_xy"]:
                return "drop"
    return "other"
