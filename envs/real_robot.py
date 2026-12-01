"""실물 SO-101 팔로워 래퍼 (안전 장치 포함). 시뮬 관절 기준(rad)으로 읽고 명령한다.

안전 장치 (configs/robot.yaml safety):
- 연결 시 토크를 켜기 전에 Goal_Position을 현재 위치로 맞춰, 토크가 켜질 때 팔이 튀지 않게 한다.
- 런타임 토크 제한 Torque_Limit(RAM, 전원을 끄면 초기화)을 몸체 관절에 적용한다. 그리퍼는 LeRobot 기본(50%) 유지.
- 명령마다 관절 범위(캘리브레이션 범위 - 여유), 관절 속도(max_joint_vel_deg_s x speed_scale), 작업 반경과 최저 높이를 검사한다.
- 비상정지: 터미널에서 아무 키나 누르면(또는 Ctrl+C) 즉시 현재 자세를 유지(hold)하고 이후 명령을 막는다.
  토크는 끄지 않는다(끄면 팔이 떨어짐). 끝낼 때는 팔을 받친 뒤 Enter로 토크를 끈다.
- dry-run(sim=True)이면 실물 대신 MuJoCo 시뮬을 같은 인터페이스로 돌린다(코드 검증용).
"""
from __future__ import annotations

import json
import select
import sys
import termios
import threading
import time
import tty
from pathlib import Path

import mujoco
import numpy as np

from envs.common import PROJECT_ROOT, load_yaml
from envs.joint_map import JointMap

NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


class EStop:
    """터미널 키 입력 감시. 아무 키나 누르면 stop 플래그가 선다."""

    def __init__(self):
        self.stop = threading.Event()
        self._run = threading.Event()
        self._old = None

    def __enter__(self):
        if sys.stdin.isatty():
            self._old = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
            self._run.set()
            threading.Thread(target=self._watch, daemon=True).start()
        return self

    def _watch(self):
        while self._run.is_set():
            r, _, _ = select.select([sys.stdin], [], [], 0.05)
            if r:
                sys.stdin.read(1)
                self.stop.set()
                print("\n[E-STOP] 키 입력 -> 현재 자세 유지, 이후 명령 중단", flush=True)
                return

    def __exit__(self, *a):
        self._run.clear()
        if self._old is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old)


class RealArm:
    def __init__(self, sim: bool = False, speed_scale: float | None = None):
        self.cfg = load_yaml("configs/robot.yaml")
        self.safety = self.cfg["safety"]
        self.speed_scale = float(speed_scale if speed_scale is not None else self.safety["speed_scale"])
        self.jm = JointMap()
        self.sim = sim
        self.estop: EStop | None = None
        self.task = load_yaml("configs/task.yaml")
        # 순기구학(작업 반경/높이 검사)용 모델
        from envs.so101_pick_place import build_model
        self.fk_model = build_model(self.task)
        self.fk_data = mujoco.MjData(self.fk_model)
        self.fk_qadr = np.array([self.fk_model.jnt_qposadr[self.fk_model.joint(n).id] for n in NAMES])
        self.grasp_site = self.fk_model.site("grasp_point").id
        self._limits()
        self.last_cmd = None
        self.log: list[dict] = []

    # ---------- 관절 한계 (실물 캘리브레이션 범위 ∩ 시뮬 범위, 여유 margin) ----------
    def _limits(self):
        f = PROJECT_ROOT / self.cfg["calibration_dir"] / "robots/so_follower" / f"{self.cfg['follower']['id']}.json"
        cal = json.loads(f.read_text())
        m = np.deg2rad(self.safety.get("joint_margin_deg", 5.0))
        lo, hi = [], []
        for i, n in enumerate(NAMES[:5]):
            half = (cal[n]["range_max"] - cal[n]["range_min"]) / 2 * 360 / 4096
            a = self.jm.sign[i] * np.deg2rad(-half) + self.jm.offset[i]
            b = self.jm.sign[i] * np.deg2rad(half) + self.jm.offset[i]
            jid = self.fk_model.joint(n).id
            slo, shi = self.fk_model.jnt_range[jid]
            # 여유 m은 물리적 한계(캘리브레이션 범위)에만 적용. 시뮬 범위는 정책이 학습한 범위라 그대로 둔다
            # (2026-12-02: 손목 굽힘이 min(102-5, 95) 대신 95-5=90으로 잘려 평가 위치에서 수직 접근이 안 되던 문제)
            lo.append(max(min(a, b) + m, slo))
            hi.append(min(max(a, b) - m, shi))
        gs = self.jm.g_sim
        lo.append(max(min(gs), self.fk_model.jnt_range[self.fk_model.joint("gripper").id][0]))
        hi.append(min(max(gs), self.fk_model.jnt_range[self.fk_model.joint("gripper").id][1]))
        self.q_lo, self.q_hi = np.array(lo), np.array(hi)

    # ---------- 연결 ----------
    def connect(self):
        if self.sim:
            from envs.so101_pick_place import SO101PickPlaceEnv
            self.env = SO101PickPlaceEnv("configs/dr/c0.yaml")
            self.env.reset(seed=0, options={"object_xy": (0.35, -0.25)})  # 큐브는 작업 공간 밖에 둔다
            self.env.target = self.env._q_true()
            return
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        rc = SO101FollowerConfig(port=self.cfg["follower"]["port"], id=self.cfg["follower"]["id"],
                                 calibration_dir=PROJECT_ROOT / self.cfg["calibration_dir"] / "robots/so_follower",
                                 use_degrees=True)
        self.robot = SO101Follower(rc)
        bus = self.robot.bus
        bus.connect()
        if not bus.is_calibrated:
            bus.disconnect(False)
            raise RuntimeError("모터 캘리브레이션이 파일과 다릅니다. 진행하지 않습니다.")
        tl = int(self.safety["torque_limit_body"])
        last = None
        for attempt in range(1, 4):   # 순간 통신 끊김에 대비해 최대 3회
            try:
                bus.disable_torque(num_retry=2)
                present = bus.sync_read("Present_Position", normalize=False, num_retry=2)
                bus.sync_write("Goal_Position", present, normalize=False, num_retry=2)   # 토크 켤 때 튀지 않게
                self.robot.configure()                                                 # LeRobot 기본 설정 후 토크 켬
                for n in NAMES[:5]:
                    bus.write("Torque_Limit", n, tl, num_retry=2)                      # RAM 값, 전원을 끄면 초기화
                last = None
                break
            except Exception as e:  # noqa: BLE001
                last = e
                print(f"[connect] 통신 오류 (시도 {attempt}/3): {e}", flush=True)
                time.sleep(0.5)
        if last is not None:
            try:
                bus.disable_torque(num_retry=5)        # 일부 모터만 토크가 켜진 채 남지 않게
            finally:
                bus.port_handler.closePort()
            raise RuntimeError(f"연결 실패, 모든 모터 토크를 끄고 종료합니다: {last}")
        print(f"[connect] torque on, body Torque_Limit={tl}/1000, gripper=LeRobot 기본(Max_Torque 500)", flush=True)

    # ---------- 읽기 / 쓰기 ----------
    def read_q(self) -> np.ndarray:
        if self.sim:
            return self.env._q_true()
        obs = self.robot.get_observation()
        return self.jm.real_to_sim(obs)

    def grasp_point(self, q: np.ndarray) -> np.ndarray:
        self.fk_data.qpos[self.fk_qadr] = q
        mujoco.mj_kinematics(self.fk_model, self.fk_data)
        return self.fk_data.site_xpos[self.grasp_site].copy()

    def check(self, q: np.ndarray, ref: np.ndarray | None = None) -> str | None:
        """명령 q가 안전한지. 문제가 있으면 이유 문자열.
        ref(직전 명령)가 이미 한계 밖이면(예: 접힌 휴식 자세에서 출발) 한계 쪽으로 '더 나빠지는' 움직임만 막는다."""
        below, above = np.maximum(self.q_lo - q, 0), np.maximum(q - self.q_hi, 0)
        if ref is not None:
            rb, ra = np.maximum(self.q_lo - ref, 0), np.maximum(ref - self.q_hi, 0)
            bad = (below > rb + 1e-9) | (above > ra + 1e-9)
        else:
            bad = (below > 1e-9) | (above > 1e-9)
        if np.any(bad):
            return f"joint range ({[NAMES[i] for i in np.flatnonzero(bad)]})"
        p = self.grasp_point(q)
        pr = self.grasp_point(ref) if ref is not None else None
        r = np.linalg.norm(p[:2])
        if r > self.safety["workspace_radius_m"] and (pr is None or r > np.linalg.norm(pr[:2]) + 1e-9):
            return f"workspace radius {r:.3f} m"
        if p[2] < self.safety["min_ee_height_m"] and (pr is None or p[2] < pr[2] - 1e-9):
            return f"grasp point height {p[2] * 1000:.1f} mm"
        return None

    def max_step(self, dt: float) -> float:
        return np.deg2rad(self.safety["max_joint_vel_deg_s"]) * self.speed_scale * dt

    def check_measured(self, q_meas: np.ndarray) -> str | None:
        """측정 자세 기준 안전 검사 (정책 실행용): 실제 파지점의 높이와 작업 반경."""
        p = self.grasp_point(q_meas)
        r = np.linalg.norm(p[:2])
        if r > self.safety["workspace_radius_m"]:
            return f"measured workspace radius {r:.3f} m"
        if p[2] < self.safety["min_ee_height_m"]:
            return f"measured grasp point height {p[2] * 1000:.1f} mm"
        return None

    def command(self, q_target: np.ndarray, dt: float, q_meas: np.ndarray | None = None) -> np.ndarray:
        """한 주기 명령. 범위로 자르고 속도 제한을 건 실제 명령값을 돌려준다. E-STOP이면 현재 자세 유지.
        q_meas를 주면(정책 실행) 명령값 대신 측정 자세로 높이/반경을 검사한다: 서보가 물러 정책의 명령 목표는 실제 자세보다
        한참 앞서(예: 실제 65 mm일 때 명령 9 mm) 명령값 기준 검사는 정상 동작을 막는다. 시뮬과 같이 명령은 관절 범위로만 자른다."""
        self._log_tick(dt)
        if self.estop is not None and self.estop.stop.is_set():
            raise KeyboardInterrupt("E-STOP")
        q_target = np.clip(q_target, self.q_lo, self.q_hi)
        ref = self.last_cmd if self.last_cmd is not None else self.read_q()
        step = self.max_step(dt)
        q = ref + np.clip(q_target - ref, -step, step)
        why = self.check(q, ref) if q_meas is None else self.check_measured(q_meas)
        if why:
            raise RuntimeError(f"안전 검사 실패: {why}")
        if self.sim:
            self.env.target = q.copy()
            m, d = self.env.model, self.env.data
            d.ctrl[self.env.act_ids] = q
            for _ in range(self.env.n_substeps):
                mujoco.mj_step(m, d)
        else:
            self.robot.send_action(self.jm.sim_to_real(q))
        self.last_cmd = q
        return q

    # ---------- 제어 주기 기록 (측정 오염 확인용) ----------
    def _log_tick(self, dt: float):
        now = time.perf_counter()
        if not hasattr(self, "ticks"):
            self.ticks = []
        self.ticks.append((now, dt, getattr(self, "_seg", 0)))

    def new_segment(self):
        """연속 제어 구간 구분 (도착 후 대기, 검출 같은 의도한 멈춤을 주기에 섞지 않기 위함)."""
        self._seg = getattr(self, "_seg", 0) + 1

    def timing_summary(self) -> dict:
        """연속된 command 호출 사이 간격(ms). 1초 넘는 간격(대기/측정 구간)은 루프 끊김으로 보고 제외."""
        t = getattr(self, "ticks", [])
        if len(t) < 3:
            return {}
        tt = np.array([x[0] for x in t])
        seg = np.array([x[2] if len(x) > 2 else 0 for x in t])
        same = seg[1:] == seg[:-1]
        per = (np.diff(tt) * 1000)[same]          # 같은 연속 구간 안의 명령 간격만
        nominal = 1000 * float(np.median([x[1] for x in t]))
        return {"nominal_ms": round(nominal, 2), "n": int(len(per)), "mean_ms": round(float(per.mean()), 2),
                "std_ms": round(float(per.std()), 2), "p99_ms": round(float(np.percentile(per, 99)), 2),
                "max_ms": round(float(per.max()), 2), "over_1p5x": int((per > 1.5 * nominal).sum())}

    def hold(self):
        """현재 측정 자세를 목표로 다시 보내 그 자리에 멈춘다."""
        q = self.read_q()
        if not self.sim:
            self.robot.send_action(self.jm.sim_to_real(q))
        self.last_cmd = q
        return q

    def move_to(self, q_goal: np.ndarray, hz: float = 30.0, tol: float = np.deg2rad(1.0), timeout: float = 30.0,
                settle: float = 1.0):
        """속도 제한 안에서 q_goal까지 천천히 이동. 도착 후 settle초 대기 (경유점은 짧게)."""
        dt = 1.0 / hz
        self.new_segment()
        t_end = time.time() + timeout
        while time.time() < t_end:
            t0 = time.time()
            q = self.command(q_goal, dt)
            if np.max(np.abs(q - np.clip(q_goal, self.q_lo, self.q_hi))) < 1e-6:
                break
            if not self.sim:
                time.sleep(max(0.0, dt - (time.time() - t0)))
        for _ in range(int(round(hz * settle))):   # 도착 후 대기
            if not self.sim:
                time.sleep(dt)
            else:
                self.command(self.last_cmd, dt)
        return self.read_q()

    def shutdown(self, ask: bool = True):
        if self.sim:
            return
        try:
            self.hold()
        except Exception as e:  # noqa: BLE001
            print(f"[종료] hold 실패(계속 진행): {e}", flush=True)
        if ask and sys.stdin.isatty():
            input("\n[종료] 팔을 손으로 받친 뒤 Enter를 누르면 토크를 끕니다 (팔에 힘이 빠짐) ...")
        bus = self.robot.bus
        # 모터마다 따로 끈다: 한 모터가 오류(예: 집게 과부하 상태 비트)로 응답해도 나머지는 끄고, 다시 읽어 확인
        still_on = []
        for n in NAMES:
            for attempt in range(5):
                try:
                    bus.write("Torque_Enable", n, 0, num_retry=1)
                    break
                except Exception as e:  # noqa: BLE001
                    last = e
                    time.sleep(0.1)
            try:
                if int(bus.read("Torque_Enable", n, num_retry=3)) != 0:
                    still_on.append(n)
            except Exception as e:  # noqa: BLE001
                still_on.append(f"{n}(읽기 실패: {e})")
        try:
            bus.port_handler.closePort()
        except Exception:  # noqa: BLE001
            pass
        if still_on:
            print(f"[종료] 경고: 토크가 꺼졌는지 확인하지 못한 모터 {still_on}. 전원을 뽑아 주세요.", flush=True)
        else:
            print("[종료] 모든 모터 토크 꺼짐 확인, 연결 해제", flush=True)

    def grip_on_object(self, q_arm: np.ndarray, closed: float = 0.0, squeeze: float = np.deg2rad(6.0),
                       hz: float = 30.0, timeout: float = 6.0) -> float | None:
        """집게를 천천히 닫다가 물체에 막혀 멈추면(측정 각도가 0.3초 동안 0.5도 미만 변화) 그 각도 - squeeze를 목표로 고정.
        완전히 닫힐 때까지 막히지 않으면 None(물체 없음). 반환: 고정한 집게 목표. 과부하 방지(2026-12-02 집게 과부하 오류)."""
        dt = 1.0 / hz
        self.new_segment()
        q = np.append(q_arm[:5], closed)
        hist = []
        t_end = time.time() + timeout
        while time.time() < t_end:
            t0 = time.time()
            cmd = self.command(q, dt)
            g = float(self.read_q()[5])
            hist.append(g)
            if cmd[5] <= closed + 1e-6 and g <= closed + np.deg2rad(3):
                return None
            if len(hist) > int(0.3 * hz) and abs(hist[-1] - hist[-1 - int(0.3 * hz)]) < np.deg2rad(0.5) and cmd[5] < g - np.deg2rad(3):
                hold = max(g - squeeze, closed)
                self.move_to(np.append(q_arm[:5], hold), hz=hz)
                print(f"[grip] 물체에 막힘: 측정 {np.rad2deg(g):.1f} deg -> 목표 {np.rad2deg(hold):.1f} deg로 고정", flush=True)
                return hold
            if not self.sim:
                time.sleep(max(0.0, dt - (time.time() - t0)))
        hold = max(float(self.read_q()[5]) - squeeze, closed)
        self.move_to(np.append(q_arm[:5], hold), hz=hz)
        return hold


def busy_processes() -> list[str]:
    """학습/수집처럼 CPU를 많이 쓰는 프로세스 (실물 측정 전에 확인)."""
    import subprocess
    out = subprocess.run(["pgrep", "-fl", r"^[^ ]*[Pp]ython[^ ]* .*scripts/(train|train_bc|collect_demos|collect_demos_cond|eval_sim)\.py"],
                         capture_output=True, text=True).stdout
    return [l for l in out.splitlines() if l.strip()]
