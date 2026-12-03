"""IK 기반 규칙 정책. 용도: (1) 작업이 풀리는지 검증, (2) 정합용 픽앤플레이스 궤적 생성, (3) BC 대안의 시연.

정책은 관측(보고 각도, 검출 좌표)만 보고 움직인다. 즉 DR 환경에서는 오프셋/노이즈 영향을 그대로 받는다.
"""
from __future__ import annotations

import mujoco
import numpy as np


class IKSolver:
    def __init__(self, model: mujoco.MjModel, joint_names: list[str], site: str = "grasp_point"):
        self.m = model
        self.d = mujoco.MjData(model)
        self.qadr = np.array([model.jnt_qposadr[model.joint(n).id] for n in joint_names[:5]])
        self.dadr = np.array([model.jnt_dofadr[model.joint(n).id] for n in joint_names[:5]])
        self.lo = model.jnt_range[[model.joint(n).id for n in joint_names[:5]], 0]
        self.hi = model.jnt_range[[model.joint(n).id for n in joint_names[:5]], 1]
        self.site = model.site(site).id
        self.grip_body = model.body("gripper").id

    def fk(self, q5: np.ndarray) -> np.ndarray:
        self.d.qpos[self.qadr] = q5
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy()

    def solve(self, target: np.ndarray, q_init: np.ndarray, down_weight: float = 0.3,
              iters: int = 200, damping: float = 1e-3) -> np.ndarray:
        """파지점을 target에 두고, 그리퍼 바디 z축(집게 반대 방향)이 위를 향하도록 푼다."""
        q = q_init[:5].copy()
        jacp = np.zeros((3, self.m.nv))
        jacr = np.zeros((3, self.m.nv))
        for _ in range(iters):
            self.d.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            err_p = target - self.d.site_xpos[self.site]
            z = self.d.xmat[self.grip_body].reshape(3, 3)[:, 2]
            err_r = np.cross(z, np.array([0, 0, 1.0]))
            mujoco.mj_jacSite(self.m, self.d, jacp, jacr, self.site)
            J = np.vstack([jacp[:, self.dadr], down_weight * jacr[:2, self.dadr]])
            e = np.concatenate([err_p, down_weight * err_r[:2]])
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(J.shape[0]), e)
            q = np.clip(q + dq, self.lo, self.hi)
            if np.linalg.norm(err_p) < 5e-4:
                break
        return q


class ScriptedPickPlace:
    """관측 -> 행동. 단계: 위로 접근 -> 하강 -> 닫기(그리퍼 <= closed_q) -> 들기 -> 목표 위 이동 -> 내리기 -> 열기(그리퍼 >= opened_q) -> 후퇴"""

    def __init__(self, env, hover: float = 0.06, lift: float = 0.07, grip_open: float = 1.0,
                 grip_close: float = 0.0, tol: float = 0.01, closed_q: float = 0.35, opened_q: float = 0.6, pass_tol: float = 0.1, z_offset: float = 0.0):
        self.env = env
        self.ik = IKSolver(env.model, env.joint_names)
        self.hover, self.lift, self.tol = hover, lift, tol
        self.grip_open, self.grip_close = grip_open, grip_close
        self.closed_q, self.opened_q, self.pass_tol = closed_q, opened_q, pass_tol
        self.z_offset = z_offset   # 모든 목표 높이를 올림 (정합용 궤적: 테이블에서 띄워 재생)
        self.reset()

    def reset(self):
        self.phase = 0
        self.obj0 = None
        self.q_goal = None

    def _plan(self, obs):
        q = obs[:6]
        obj, goal = obs[7:10], obs[10:13]
        if self.obj0 is None:
            self.obj0 = obj.copy()        # 초기 검출값으로 계획 (매 스텝 노이즈를 따라가지 않음)
        o, rz = self.obj0 + [0, 0, self.z_offset], self.env.rest_z + self.z_offset
        # (파지점 목표, 그리퍼 목표, 넘어가는 추가 조건). 대기 카운터 대신 관측으로 확인 가능한 조건만 쓴다
        # (BC가 같은 관측에서 '계속 기다리기'를 배워 멈추는 문제 방지)
        wp = [
            (o + [0, 0, self.hover], self.grip_open, "pass"),
            # 하강을 나눠 거의 수직으로 내려감 (관절 보간 경로가 휘어 고정 날이 키 큰 물체 윗면을 스치는 것 방지)
            (o + [0, 0, self.hover * 0.66], self.grip_open, None),
            (o + [0, 0, self.hover * 0.33], self.grip_open, None),
            (o + [0, 0, 0.0], self.grip_open, None),
            (o + [0, 0, 0.0], self.grip_close, "closed"),
            (o + [0, 0, self.lift], self.grip_close, "pass"),
            (np.array([goal[0], goal[1], rz + self.lift]), self.grip_close, "pass"),
            (np.array([goal[0], goal[1], rz + 0.005]), self.grip_close, None),
            (np.array([goal[0], goal[1], rz + 0.005]), self.grip_open, "opened"),
            (np.array([goal[0], goal[1], rz + self.hover]), self.grip_open, None),
        ]
        return wp

    def privileged_obs(self) -> np.ndarray:
        """비대칭 교사용 참값 관측: 실제 관절각(오프셋 없음), 실제 물체 위치(노이즈/편향 없음)."""
        e = self.env
        return e.build_obs(e._q_true(), e.obj_pos(), e.goal_pos,
                           e.task["failure"]["gripper_closed_max"], e.task["success"]["gripper_open_min"])

    def teacher(self) -> np.ndarray:
        """비대칭 교사: 참값 상태로 계획하고, 행동은 정책이 내는 명령 기준(보고 각도 = 실제 - 관절 오프셋)으로 바꿔 낸다.
        학생(BC)은 같은 스텝의 노이즈 관측(env의 obs)을 입력으로 이 행동을 배운다."""
        return self.__call__(self.privileged_obs(), offset=self.env.params.joint_offset)

    def __call__(self, obs, offset=None) -> np.ndarray:
        wp = self._plan(obs)
        if self.phase >= len(wp):
            return np.zeros(6, np.float32)
        pos, grip, cond = wp[self.phase]
        if self.q_goal is None:
            q5 = self.ik.solve(pos, obs[:5])
            self.q_goal = np.append(q5, grip)
        q = obs[:6]
        goal_cmd = self.q_goal if offset is None else self.q_goal - offset   # 참값 목표 -> 명령(보고 각도) 기준
        a = np.clip((goal_cmd - self.env.target) / self.env.max_delta, -1, 1)
        # 팔은 실제 각도로, 그리퍼는 명령 도달로 판정 (물체를 쥐면 그리퍼는 목표각까지 못 감)
        tol = self.pass_tol if cond == "pass" else 0.03   # 경유점은 멈추지 않고 지나감 (BC가 경유점에서 멈추는 문제 방지)
        reached = (np.max(np.abs(self.q_goal[:5] - q[:5])) < tol
                   and abs(self.q_goal[5] - self.env.target[5]) < 0.02)
        if cond == "closed":
            reached = reached and q[5] <= self.closed_q
        elif cond == "opened":
            reached = reached and q[5] >= self.opened_q
        if reached:
            self.phase += 1
            self.q_goal = None
        return a.astype(np.float32)
