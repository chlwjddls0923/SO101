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
    """관측 -> 행동. 단계: 위로 접근 -> 하강 -> 닫기 -> 들기 -> 목표 위 이동 -> 내리기 -> 열기 -> 후퇴"""

    def __init__(self, env, hover: float = 0.06, lift: float = 0.07, grip_open: float = 1.0,
                 grip_close: float = 0.0, tol: float = 0.01):
        self.env = env
        self.ik = IKSolver(env.model, env.joint_names)
        self.hover, self.lift, self.tol = hover, lift, tol
        self.grip_open, self.grip_close = grip_open, grip_close
        self.reset()

    def reset(self):
        self.phase = 0
        self.wait = 0
        self.obj0 = None
        self.q_goal = None

    def _plan(self, obs):
        q = obs[:6]
        obj, goal = obs[7:10], obs[10:13]
        if self.obj0 is None:
            self.obj0 = obj.copy()        # 초기 검출값으로 계획 (매 스텝 노이즈를 따라가지 않음)
        o, rz = self.obj0, self.env.rest_z
        wp = [  # (파지점 목표, 그리퍼, 대기 스텝)
            (o + [0, 0, self.hover], self.grip_open, 0),
            (o + [0, 0, 0.0], self.grip_open, 0),
            (o + [0, 0, 0.0], self.grip_close, 12),
            (o + [0, 0, self.lift], self.grip_close, 0),
            (np.array([goal[0], goal[1], rz + self.lift]), self.grip_close, 0),
            (np.array([goal[0], goal[1], rz + 0.005]), self.grip_close, 5),
            (np.array([goal[0], goal[1], rz + 0.005]), self.grip_open, 10),
            (np.array([goal[0], goal[1], rz + self.hover]), self.grip_open, 0),
        ]
        return wp

    def __call__(self, obs) -> np.ndarray:
        wp = self._plan(obs)
        if self.phase >= len(wp):
            return np.zeros(6, np.float32)
        pos, grip, wait = wp[self.phase]
        if self.q_goal is None:
            q5 = self.ik.solve(pos, obs[:5])
            self.q_goal = np.append(q5, grip)
        q = obs[:6]
        a = np.clip((self.q_goal - self.env.target) / self.env.max_delta, -1, 1)
        # 팔은 실제 각도로, 그리퍼는 명령 도달로 판정 (물체를 쥐면 그리퍼는 목표각까지 못 감)
        reached = (np.max(np.abs(self.q_goal[:5] - q[:5])) < 0.03
                   and abs(self.q_goal[5] - self.env.target[5]) < 1e-6)
        if reached:
            self.wait += 1
            if self.wait > wait:
                self.phase += 1
                self.wait = 0
                self.q_goal = None
        return a.astype(np.float32)
