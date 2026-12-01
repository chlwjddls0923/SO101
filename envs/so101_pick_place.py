"""SO-101 pick and place Gymnasium 환경 (계획서 3절, 4-2).

관측(13): 관절각 6 (rad, 로봇이 보고하는 기준) + 그리퍼 열림 정도(0~1) + 물체 검출 좌표 3 + 목표 좌표 3
행동(6):  관절 위치 목표의 변화량, [-1, 1] * max_delta_rad
DR:       reset에서 EpisodeParams 샘플, step에서 제어 지연(행동 큐)과 관측 노이즈 적용
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from envs.common import PROJECT_ROOT, load_yaml  # noqa: F401 (load_yaml은 다른 모듈이 여기서 import)
from envs.domain_rand import DomainRandomizer, EpisodeParams
from envs.failure import classify_failure

OBS_DIM = 13
ACT_DIM = 6


def cube_half_extents(c: dict) -> np.ndarray:
    """물체 반 크기 [x, y, z]. size_m(전체 크기 3개) 또는 예전 형식 half_size(정육면체)."""
    if "size_m" in c:
        return np.asarray(c["size_m"], float) / 2
    return np.full(3, float(c["half_size"]))


def build_model(task: dict) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(PROJECT_ROOT / task["model"]["mjcf"]))
    spec.option.timestep = task["model"]["physics_timestep"]
    wb = spec.worldbody
    wb.add_light(pos=[0, 0, 1.5], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.05],
                pos=[0, 0, task["table"]["height"]], rgba=[0.6, 0.6, 0.6, 1])
    c = task["cube"]
    half = cube_half_extents(c)
    body = wb.add_body(name="cube", pos=[0.2, 0, half[2]])
    body.add_freejoint(name="cube_free")
    # priority=2: 그리퍼(priority=1)와 테이블 접촉 모두에서 큐브의 마찰계수를 쓰도록 해 마찰 DR이 효과를 갖게 한다
    body.add_geom(name="cube", type=mujoco.mjtGeom.mjGEOM_BOX, size=half.tolist(),
                  mass=c["mass"], friction=c["friction"], condim=6, priority=2,
                  solref=[0.01, 1], rgba=c["rgba"])
    g = task["goal"]["pos"]
    wb.add_site(name="goal", pos=[g[0], g[1], 0.0005], type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[task["success"]["tol_xy"], 0.0005, 0], rgba=[0.2, 0.8, 0.2, 0.4])
    spec.body("gripper").add_site(name="grasp_point", pos=task["grasp_point_local"], size=[0.004, 0, 0],
                                  rgba=[0, 0, 1, 1], group=3)
    return spec.compile()


class SO101PickPlaceEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(self, dr_config: str | Path | dict = "configs/dr/c0.yaml",
                 task_config: str | Path = "configs/task.yaml",
                 eval_positions: list[tuple[float, float]] | None = None,
                 render_mode: str | None = None):
        super().__init__()
        self.task = load_yaml(task_config)
        self.dr = DomainRandomizer(dr_config)
        self.model = build_model(self.task)
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self._renderer = None

        m = self.model
        self.joint_names = self.task["joints"]
        self.qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in self.joint_names])
        self.dadr = np.array([m.jnt_dofadr[m.joint(n).id] for n in self.joint_names])
        self.act_ids = np.array([m.actuator(n).id for n in self.joint_names])
        self.ctrl_lo = m.actuator_ctrlrange[self.act_ids, 0].copy()
        self.ctrl_hi = m.actuator_ctrlrange[self.act_ids, 1].copy()
        self.cube_qadr = m.jnt_qposadr[m.joint("cube_free").id]
        self.cube_dadr = m.jnt_dofadr[m.joint("cube_free").id]
        self.cube_geom = m.geom("cube").id
        self.cube_body = m.body("cube").id
        self.grasp_site = m.site("grasp_point").id
        grip_body = m.body("gripper").id
        jaw_body = m.body("moving_jaw_so101_v1").id
        self.fixed_jaw_geoms = {i for i in range(m.ngeom) if m.geom_bodyid[i] == grip_body and m.geom_contype[i] + m.geom_conaffinity[i] > 0}
        self.moving_jaw_geoms = {i for i in range(m.ngeom) if m.geom_bodyid[i] == jaw_body and m.geom_contype[i] + m.geom_conaffinity[i] > 0}

        # 정합 기본값 적용 (task.yaml model). DR 배율은 이 값을 기준으로 곱한다
        mc = self.task["model"]
        m.actuator_gainprm[self.act_ids, 0] *= mc.get("actuator_kp_scale", 1.0)
        m.actuator_biasprm[self.act_ids, 1] *= mc.get("actuator_kp_scale", 1.0)
        m.dof_frictionloss[self.dadr] *= mc.get("joint_frictionloss_scale", 1.0)
        self._fric0 = m.dof_frictionloss[self.dadr].copy()
        # 기본값 (DR 배율의 기준)
        self.kp0 = m.actuator_gainprm[self.act_ids, 0].copy()
        self.cube_friction0 = m.geom_friction[self.cube_geom].copy()

        self.dt = 1.0 / self.task["control"]["hz"]
        self.n_substeps = int(round(self.dt / m.opt.timestep))
        self.max_steps = int(round(self.task["episode"]["time_limit_s"] * self.task["control"]["hz"]))
        self.max_delta = np.asarray(self.task["control"]["max_delta_rad"], float)
        self.home = np.asarray(self.task["control"]["home_qpos"], float)
        self.rest_z = self.task["table"]["height"] + cube_half_extents(self.task["cube"])[2]
        self.goal_xy = np.asarray(self.task["goal"]["pos"], float)
        self.goal_pos = np.array([*self.goal_xy, self.rest_z])
        self.eval_positions = eval_positions
        self.rw = self.task["reward"]

        self.action_space = gym.spaces.Box(-1.0, 1.0, (ACT_DIM,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.params = EpisodeParams()

    # ---------- 관측 (실물 평가에서도 같은 함수를 쓴다) ----------
    @staticmethod
    def build_obs(q_reported: np.ndarray, obj_det: np.ndarray, goal_pos: np.ndarray,
                  grip_closed: float, grip_open: float) -> np.ndarray:
        g = (q_reported[5] - grip_closed) / (grip_open - grip_closed)
        return np.concatenate([q_reported, [np.clip(g, 0.0, 1.0)], obj_det, goal_pos]).astype(np.float32)

    def _obs(self) -> np.ndarray:
        return self.build_obs(self._q_reported(), self._obj_det, self.goal_pos,
                              self.task["failure"]["gripper_closed_max"], self.task["success"]["gripper_open_min"])

    # ---------- 상태 ----------
    def _q_true(self) -> np.ndarray:
        return self.data.qpos[self.qadr].copy()

    def _q_reported(self) -> np.ndarray:
        # 실물 엔코더가 보고하는 각도 = 실제 각도 - 오프셋 (보정 오차)
        return self._q_true() - self.params.joint_offset

    def obj_pos(self) -> np.ndarray:
        return self.data.xpos[self.cube_body].copy()

    def grasp_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.grasp_site].copy()

    def _jaw_contacts(self) -> tuple[bool, bool]:
        fixed = moving = False
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            pair = {c.geom1, c.geom2}
            if self.cube_geom not in pair:
                continue
            other = (pair - {self.cube_geom}).pop() if len(pair) == 2 else None
            fixed |= other in self.fixed_jaw_geoms
            moving |= other in self.moving_jaw_geoms
        return fixed, moving

    # ---------- reset ----------
    def set_dr_scale(self, s: float):
        """DR 커리큘럼 (scripts/train.py DRCurriculum이 SubprocVecEnv env_method로 호출)."""
        self.dr.set_scale(s)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        rng = self.np_random
        options = options or {}
        m, d = self.model, self.data
        self.params = self.dr.sample_episode(rng)

        m.actuator_gainprm[self.act_ids, 0] = self.kp0 * self.params.kp_scale
        m.actuator_biasprm[self.act_ids, 1] = -self.kp0 * self.params.kp_scale
        m.geom_friction[self.cube_geom] = self.cube_friction0 * np.array([self.params.friction_scale, 1, 1])

        mujoco.mj_resetData(m, d)
        q0 = self.home + self.params.joint_offset   # 같은 '보고 각도'의 홈 자세 = 실제로는 오프셋만큼 다른 자세
        d.qpos[self.qadr] = q0

        # 큐브 초기 위치: 명목 위치 + 배치 오차
        cc = self.task["cube"]
        if "object_xy" in options:
            nominal, train = np.asarray(options["object_xy"], float), False
        elif self.eval_positions is not None:
            nominal, train = np.asarray(self.eval_positions[rng.integers(len(self.eval_positions))], float), False
        else:
            nominal, train = self._sample_workspace(rng), True
        if cc.get("yaw_mode") == "radial":   # 물체가 베이스 회전축 P를 바라봄 (+ 학습 시 회전 오차)
            p = np.asarray(cc["pan_axis_xy"], float)
            yaw = np.arctan2(nominal[1] - p[1], nominal[0] - p[0])
            if train:
                yaw += np.deg2rad(rng.uniform(*cc["yaw_jitter_deg"]))
        else:
            yaw = np.deg2rad(rng.uniform(*cc["yaw_range_deg"])) if train else 0.0
        self.nominal_xy = nominal
        xy = nominal + self.params.object_pos_error
        d.qpos[self.cube_qadr:self.cube_qadr + 3] = [xy[0], xy[1], self.rest_z]
        d.qpos[self.cube_qadr + 3:self.cube_qadr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        d.ctrl[self.act_ids] = np.clip(q0, self.ctrl_lo, self.ctrl_hi)
        mujoco.mj_forward(m, d)

        self.target = self.home.copy()          # 정책이 내는 관절 목표 (보고 각도 기준)
        self.delay_steps = int(round(self.params.control_delay / m.opt.timestep))
        self.ctrl_queue: deque[np.ndarray] = deque([d.ctrl[self.act_ids].copy()] * self.delay_steps)
        self.steps = 0
        self.lifted_ever = False   # 양쪽 날로 잡고 grasp_lift_m 이상 (보상의 place 단계 시작 조건)
        self.raised_ever = False   # 큐브 높이가 한 번이라도 success.require_lift_m 이상 (성공 조건)
        self.log = {k: [] for k in ("obj_true", "obj_det", "grasp_pt", "gripper_q")}
        self._update_detection()
        self._record()
        return self._obs(), {"dr": self._params_dict()}

    def _sample_workspace(self, rng) -> np.ndarray:
        ws = self.task["workspace"]
        for _ in range(100):
            xy = np.array([rng.uniform(*ws["x"]), rng.uniform(*ws["y"])])
            if np.linalg.norm(xy - self.goal_xy) >= ws["min_dist_to_goal"]:
                return xy
        return xy

    def _update_detection(self):
        # 검출 좌표 = 실제 + 에피소드 고정 편향(obs_bias) + 매 스텝 흩어짐(obs_noise)
        self._obj_det = self.obj_pos() + self.params.obs_bias + self.dr.sample_obs_noise(self.np_random)

    def _record(self):
        self.log["obj_true"].append(self.obj_pos())
        self.log["obj_det"].append(self._obj_det.copy())
        self.log["grasp_pt"].append(self.grasp_pos())
        self.log["gripper_q"].append(self._q_reported()[5])

    def _params_dict(self) -> dict:
        p = self.params
        return {"joint_offset_deg": np.rad2deg(p.joint_offset).tolist(),
                "obs_bias_mm": (p.obs_bias * 1000).tolist(),
                "object_pos_error_cm": (p.object_pos_error * 100).tolist(),
                "friction_scale": p.friction_scale, "control_delay_ms": p.control_delay * 1000,
                "kp_scale": p.kp_scale}

    # ---------- step ----------
    def step(self, action):
        a = np.clip(np.asarray(action, float), -1.0, 1.0)
        self.target = np.clip(self.target + a * self.max_delta,
                              self.ctrl_lo - self.params.joint_offset, self.ctrl_hi - self.params.joint_offset)
        cmd = np.clip(self.target + self.params.joint_offset, self.ctrl_lo, self.ctrl_hi)
        for _ in range(self.n_substeps):
            # 제어 지연: substep 단위 큐. 지연 0이면 바로 적용
            self.ctrl_queue.append(cmd)
            self.data.ctrl[self.act_ids] = self.ctrl_queue.popleft()
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        self._update_detection()
        self._record()

        obj, gp = self.obj_pos(), self.grasp_pos()
        height = obj[2] - self.rest_z
        f_contact, m_contact = self._jaw_contacts()
        grasped = f_contact and m_contact
        if grasped and height >= self.task["failure"]["grasp_lift_m"]:
            self.lifted_ever = True
        req = self.task["success"].get("require_lift_m")
        if req is not None and height >= req:
            self.raised_ever = True
        success = self._is_success(obj)
        out_of_bounds = bool(np.linalg.norm(obj[:2]) > 0.6 or obj[2] < self.task["table"]["height"] - 0.05)

        rw = self.rw
        # 파지 신호: 양쪽 집게날이 모두 큐브에 닿았거나, 큐브가 테이블에서 grasp_reward_lift_m 이상 들림 (허공 집기에는 보상 없음)
        holding = grasped or height >= rw["grasp_reward_lift_m"]
        r = rw["reach"] * (1 - np.tanh(rw["reach_scale"] * np.linalg.norm(gp - obj)))
        r += rw["grasp"] * float(holding)
        r += rw["lift"] * float(holding) * np.clip(height / rw["lift_target_m"], 0, 1)
        if self.lifted_ever:
            r += rw["place"] * (1 - np.tanh(rw["place_scale"] * np.linalg.norm(obj[:2] - self.goal_xy)))
        r -= rw["action_penalty"] * float(np.sum(a ** 2))
        if success:
            # 성공으로 에피소드가 일찍 끝나도 손해가 없도록 남은 스텝 동안 받을 수 있는 최대 보상을 더한다
            per_step_max = rw["reach"] + rw["grasp"] + rw["lift"] + rw["place"]
            r += rw["success_bonus"] + rw["success_remaining_steps_coef"] * per_step_max * (self.max_steps - self.steps)

        terminated = success or out_of_bounds
        truncated = self.steps >= self.max_steps
        info = {"is_success": success, "grasped": grasped, "holding": holding}
        if terminated or truncated:
            info.update(self.episode_summary(success))
        return self._obs(), float(r), terminated, truncated, info

    def _is_success(self, obj: np.ndarray) -> bool:
        s = self.task["success"]
        in_zone = np.all(np.abs(obj[:2] - self.goal_xy) <= s["tol_xy"])
        resting = obj[2] - self.rest_z <= s["max_height_above_rest"]
        lifted_ok = self.raised_ever or s.get("require_lift_m") is None   # 밀어 넣기는 성공이 아님
        return bool(in_zone and resting and lifted_ok and self._q_reported()[5] >= s["gripper_open_min"])

    def episode_summary(self, success: bool) -> dict:
        fcfg = dict(self.task["failure"], tol_xy=self.task["success"]["tol_xy"])
        obj = np.array(self.log["obj_true"])
        ftype = classify_failure(success, obj, self.log["obj_det"], self.log["grasp_pt"],
                                 self.log["gripper_q"], self.goal_xy, self.rest_z, self.dt, fcfg)
        return {"failure_type": ftype,
                "final_err_mm": float(np.linalg.norm(obj[-1, :2] - self.goal_xy) * 1000),
                "episode_time_s": self.steps * self.dt,
                "nominal_xy": self.nominal_xy.tolist(), "dr": self._params_dict()}

    # ---------- render ----------
    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.2, 0.03, 0.05]
        cam.distance, cam.azimuth, cam.elevation = 0.65, 200, -30
        self._renderer.update_scene(self.data, cam)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
