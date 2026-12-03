"""실물 평가 (B-6): 조건별 정책을 평가 위치 20곳에서 zero-shot으로 실행하고 카메라 기준으로 성공을 판정한다.

- 순서: 위치 0..19마다 조건 순서를 섞음(시드 고정). 이미 기록된 시행은 건너뜀(이어하기)
- 한 시행: 배치 화면(윤곽이 초록이면 창에서 스페이스) -> 시작 검출 기록 -> 홈에서 30 Hz 정책 실행(최대 20 s)
          -> 팔을 위로 빼고 옆으로 비킴 -> 최종 검출 -> 자동 판정 -> 터미널에서 확인(Enter) 또는 수정
- 관측: 시뮬과 같은 13차원 (관절각 6 + 집게 열림 1 + 상자 위치 3 + 목표 3). 상자 위치 = 상단 카메라 검출(5프레임 중앙값),
        상자를 쥐고 있으면 파지점(순기구학). 팔이 상자를 가리면 마지막 검출값
- 성공: 최종 검출 위치가 목표 +-2 cm(축별) + 집게 열림 + 도중에 쥔 채 1 cm 이상 들어 올림 (시뮬과 같은 기준)
- 실패 유형: envs/failure.py와 같은 순서(도달 -> 파지 -> 낙하 -> 기타). 실물에서는 실제 위치를 모르므로 '인식' 유형은
        자동 판정하지 않는다(카메라 검출을 기준값으로 씀). 한계로 기록
- 비상정지: 터미널이나 카메라 창에서 아무 키. 그 시행은 중단으로 기록하고 다시 할 수 있다
예: python scripts/eval_real.py --dry-run --conds C0sysid --positions 0 7 19     # 시뮬로 절차 검증 (로봇/카메라 없음)
    python scripts/eval_real.py --real --conds C0sysid --positions 7 12           # 첫 실물 시험 (실행 전 설명/확인 필수)
    python scripts/eval_real.py --real                                            # 본 평가 (4조건 x 20곳)
출력: results/real_eval/trials.csv (커밋), data/real_eval/*.npz (시행별 기록, 커밋 안 함)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import termios
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from envs.common import PROJECT_ROOT, load_yaml
from envs.failure import classify_failure
from envs.policy import PolicyRunner
from envs.real_robot import EStop, RealArm, busy_processes
from envs.scripted import IKSolver
from envs.so101_pick_place import SO101PickPlaceEnv

HZ = 30.0
START_VIA_ELBOW_DEG = 24.0   # 시작 전 팔꿈치 경유 각도 (홈보다 작은 쪽)
START_ELBOW_TOL_DEG = 1.0    # 시작 팔꿈치 허용 오차
STALE_S = 0.15   # 이보다 오래된 카메라 검출은 "마지막 값"으로 (필터 지연 66 ms + 프레임 33 ms + 검출 ~30 ms 여유)
CONDS = ["C0raw", "C0sysid", "C1", "C2"]
OUT_CSV = PROJECT_ROOT / "results/real_eval/trials.csv"
OUT_NPZ = PROJECT_ROOT / "data/real_eval"


def pick_seed(cond: str, prefix: str = "BCcond") -> Path | None:
    """검증 롤아웃 성공률이 중앙값인 시드 (동률이면 번호가 작은 쪽). prefix: BCcond(v2) / BCcond3(v3, 실물 관측 방식 학습)."""
    root = PROJECT_ROOT / "checkpoints" / f"{prefix}_{cond}"
    dirs = sorted(p for p in root.glob("seed*") if (p / "final.zip").exists())
    if not dirs:
        return None
    vals = [json.loads((d / "train_meta.json").read_text())["selected"]["val_rollout_success"] for d in dirs]
    med = float(np.median(vals))
    k = int(np.argmin([abs(v - med) + 1e-6 * int(d.name[4:]) for v, d in zip(vals, dirs)]))
    return dirs[k]


def say(msg, real):
    print("[안내] " + msg, flush=True)
    if real:
        subprocess.Popen(["say", "-v", "Yuna", msg])


class CamWorker:
    """카메라 읽기와 검출을 각각 별도 스레드로 돌려 제어 루프(30 Hz)를 막지 않는다.
    2026-12-02: 읽기와 검출이 한 스레드였을 때 검출이 느리면(놓친 뒤 전체 탐색 1.6~2.7 s) 카메라 버퍼에 옛 프레임이 쌓여
    배치 화면이 실제보다 4~5 s 늦었다 -> 읽기 스레드는 항상 최신 프레임만 보관, 검출 스레드는 그 최신 프레임을 처리."""

    def __init__(self, det):
        self.det = det
        self.lock = threading.Lock()
        self.gp, self.holding = None, False
        self.latest, self.frame, self.n = None, None, 0
        self.live, self.live_t, self.live_k = None, 0.0, 0
        self.run = True
        threading.Thread(target=self._grab_loop, daemon=True).start()
        threading.Thread(target=self._loop, daemon=True).start()

    def _grab_loop(self):
        while self.run:
            img = self.det.grab()
            if img is None:
                continue
            with self.lock:
                self.live, self.live_t, self.live_k = img, time.time(), self.live_k + 1

    def _loop(self):
        done_k = 0
        while self.run:
            with self.lock:
                img, k, gp, holding = self.live, self.live_k, self.gp, self.holding
            if img is None or k == done_k:
                time.sleep(0.003)
                continue
            done_k = k
            d = self.det.detect(img, grasp_point=gp, gripper_closed=holding)
            with self.lock:
                self.latest, self.frame, self.n = d, img, self.n + 1

    def live_frame(self):
        """화면 표시용 최신 프레임 (검출과 무관하게 실시간)."""
        with self.lock:
            return self.live

    def set_state(self, gp, holding):
        with self.lock:
            self.gp, self.holding = gp, holding

    def get(self):
        with self.lock:
            return self.latest, self.frame, self.n

    def reset(self, keep_track: bool = False):
        with self.lock:
            self.det.last, self.det.hist = None, []
            if not keep_track:
                self.det.tf.last_corners = None
            self.latest, self.gp, self.holding = None, None, False

    def fresh(self, n=15, timeout=12.0):
        """새 검출 n개(카메라로 직접 본 것만)의 중앙값. 못 보면 None.
        timeout 4 -> 12 s (2026-12-02 세 번째 실물 시험): 추적이 끊긴 뒤 첫 검출은 전체 탐색이라 상자가 보여도 ~1.6 s,
        직전 프레임이 상자 없는 전체 탐색(~2.7 s) 중이면 합쳐서 4 s를 넘어 시작/최종 검출이 실패했다.
        추적(직전 꼭짓점)은 지우지 않는다: 배치 화면에서 방금 잡은 상자를 그대로 이어서 추적 (저녁 조명에서 위치 8 시작 검출 2회 연속 실패,
        다시 찾기를 처음부터 하면 잘 안 잡힘). 새 프레임의 검출만 모으는 것은 같다. 상자가 움직였으면 추적이 실패하고 예상 위치/전체 탐색으로."""
        self.reset(keep_track=True)
        xs, ys, t0, last_n = [], [], time.time(), -1
        while len(xs) < n and time.time() - t0 < timeout:
            d, _, k = self.get()
            if d is not None and k != last_n and d.source == "camera":
                xs.append(d.xyz.copy()); ys.append(d.yaw)
            last_n = k
            time.sleep(0.01)
        if len(xs) < 3:
            return None, None
        return np.median(xs, 0), float(np.angle(np.mean(np.exp(2j * np.array(ys)))) / 2)

    def close(self):
        self.run = False
        time.sleep(0.1)
        self.det.close()


class SimCam:
    """--dry-run 가짜 카메라. 실물 검출 경로와 같은 규칙으로 시뮬 상태를 검출값으로 바꾼다
    (scripts/eval_obs_pipeline.py RealObsEnv와 같은 규칙):
      - 쥐고 있고 마지막 값이 파지점과 3 cm 안이면 파지점(source fk_hold)
      - 외부 보정 카메라 위치에서 윗면이 로봇에 가리면 마지막 값(source last)
      - 아니면 실제 위치 + 흔들림(0.3 mm)을 2프레임(66 ms) 늦게(source camera)
    """
    DELAY = 2
    NOISE_M = 0.0003

    def __init__(self, arm):
        import yaml
        from envs.so101_pick_place import cube_half_extents
        self.arm = arm
        ex = yaml.safe_load((PROJECT_ROOT / "configs/camera/extrinsics.yaml").read_text())
        self.cam_pos = np.array(ex["T_robot_cam"], float)[:3, 3]
        self.half = cube_half_extents(arm.env.task["cube"])
        self.rng = np.random.default_rng(0)
        self.stats = {"camera": 0, "last": 0, "fk_hold": 0}
        self.reset()

    def set_state(self, gp, holding):
        self.gp, self.holding = gp, holding

    def reset(self):
        self.queue, self.shown, self.gp, self.holding = [], None, None, False

    def _occluded(self) -> bool:
        from eval_obs_pipeline import RealObsEnv
        e = self.arm.env
        e.cam_pos, e.half = self.cam_pos, self.half          # RealObsEnv._occluded가 쓰는 속성
        return RealObsEnv._occluded(e)

    def get(self):
        from envs.perception import Detection
        raw = self.arm.env.obj_pos() + np.r_[self.rng.normal(0, self.NOISE_M, 2), 0.0]
        if self.shown is None:
            self.shown, src = raw, "camera"
        elif self.holding and self.gp is not None and np.linalg.norm(self.shown - self.gp) < 0.03:
            self.shown, src = np.array(self.gp, float), "fk_hold"
            self.queue.clear()
        elif self._occluded():
            src = "last"
        else:
            self.queue.append(raw)
            if len(self.queue) > self.DELAY:
                self.shown = self.queue.pop(0)
            src = "camera"
        self.stats[src] += 1
        return Detection(self.shown.copy(), 0.0, src, time.time()), None, 0

    def fresh(self, n=15, timeout=4.0):
        """정지한 상자 검출 (팔이 비켜 있을 때). 가림 검사는 하지 않는다: 같은 비킨 자세에서 실물 보정 run2는 9곳 모두 검출됐지만
        시뮬 가림 모델은 x 16 cm 줄을 가렸다고 판정한다 (외부 보정이 테이블 높이 점으로만 맞춰져 로봇 몸체 근처 광선이 부정확,
        docs/limitations.md). 실물 근거가 있는 쪽을 따른다."""
        self.reset()
        return self.arm.env.obj_pos() + np.r_[self.rng.normal(0, self.NOISE_M, 2), 0.0], 0.0

    def close(self):
        pass


DESK_ROW, DESK_COL = 340, 1080   # 1280x720 화면에서 책상만 남기는 범위 (이 행 아래, 이 열 왼쪽). 2026-12-03 설치 기준
CROP_VIEW = False                # --crop-view: 시연 촬영용. 화면 표시만 자르고 검출/제어는 원본 프레임을 쓴다


def show(win, img):
    import cv2
    if CROP_VIEW:
        img = np.vstack([img[:30, :DESK_COL], img[DESK_ROW:, :DESK_COL]])   # 글자 줄 + 책상
        img = cv2.resize(img, None, fx=1.4, fy=1.4)
    cv2.imshow(win, img)


def final_view(cam, ov, win):
    """시행 뒤 실시간 화면으로 상자가 목표 안인지 사람이 확인 (스페이스/Enter로 넘어감). 로봇 명령 없음, 자동 판정에는 쓰지 않는다 (2026-12-03)."""
    import cv2
    print("  [확인] 카메라 창에서 상자 위치를 보고 스페이스를 누르세요 (그다음 터미널에서 결과 입력)", flush=True)
    while True:
        frame = cam.live_frame()
        if frame is None:
            time.sleep(0.02)
            continue
        d, _, _ = cam.get()
        seen = d is not None and d.source == "camera"
        show(win, ov.draw_goal(frame.copy(), d.xyz if seen else None, d.yaw if seen else None))
        if cv2.waitKey(20) & 0xFF in (ord(" "), 13):
            break
    for _ in range(10):   # 남은 키 입력을 비운다 (다음 시행의 카메라 창 비상정지로 읽히지 않게)
        cv2.waitKey(10)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--real", action="store_true")
    ap.add_argument("--conds", nargs="+", default=CONDS)
    ap.add_argument("--positions", nargs="+", type=int, default=None, help="평가 위치 id (기본: 0~19 전부)")
    ap.add_argument("--round", type=int, default=1, help="같은 (위치, 조건)을 다시 할 때 2, 3 ...")
    ap.add_argument("--speed", type=float, default=0.5, help="속도 배율. 0.5 = 관절당 30 deg/s = 정책 최대 속도")
    ap.add_argument("--order-seed", type=int, default=2026)
    ap.add_argument("--allow-load", action="store_true")
    ap.add_argument("--policy-prefix", default="BCcond", help="BCcond(v2) 또는 BCcond3(v3, 실물 관측 방식으로 학습)")
    ap.add_argument("--no-grip-map", action="store_true", help="집게 읽음값 보정 끄기 (2026-12-02 이전 방식, 비교용)")
    ap.add_argument("--grip-map", default="configs/gripper_map.yaml", help="집게 보정표 (v1: gripper_map.yaml = 12/2 본 평가, v2: gripper_map_v2.yaml = 접촉 포화)")
    ap.add_argument("--tag", default="", help="출력 파일 접미사 (시험용: _test)")
    ap.add_argument("--crop-view", action="store_true", help="시연 촬영용: 화면에 책상만 표시하고 정책 실행 중에도 실시간 표시 (본 평가에는 쓰지 않음)")
    ap.add_argument("--rehearse", action="store_true", help="--dry-run에서 실물과 같은 터미널 확인/라벨 수정/비상정지 경로를 켬")
    ap.add_argument("--answers", nargs="*", default=None, help="리허설 자동 응답(터미널 입력 대신 차례로 사용). 예: \"\" s \"f grasp\" r")
    ap.add_argument("--inject-estop", nargs=2, type=int, default=None, metavar=("TRIAL", "STEP"),
                    help="리허설: TRIAL번째 시행(1부터)의 STEP 스텝에서 비상정지 키를 누른 것처럼 함")
    args = ap.parse_args()
    real = args.real
    if args.rehearse and real:
        raise SystemExit("--rehearse는 --dry-run에서만 씁니다")
    interactive = real or args.rehearse
    global CROP_VIEW
    CROP_VIEW = args.crop_view
    answers = list(args.answers) if args.answers is not None else None

    def ask(prompt):
        """터미널 입력. 리허설 자동 응답이 있으면 그것을 쓰고 화면에 보여 준다."""
        if answers is not None:
            a = answers.pop(0) if answers else ""
            print(prompt + a + "   (자동 응답)", flush=True)
            return a
        if sys.stdin.isatty():
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
        return input(prompt)
    if real and not args.allow_load and busy_processes():
        raise SystemExit("학습/수집이 실행 중입니다. 끝난 뒤 실행하세요:\n  " + "\n  ".join(busy_processes()))
    out_csv = OUT_CSV.with_name(f"trials{args.tag}{'' if real else '_dryrun'}.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    OUT_NPZ.mkdir(parents=True, exist_ok=True)

    task = load_yaml("configs/task.yaml")
    env0 = SO101PickPlaceEnv("configs/dr/c0.yaml")
    rest_z, goal_pos, goal_xy = env0.rest_z, env0.goal_pos.copy(), env0.goal_xy.copy()
    max_delta = env0.max_delta.copy()
    closed_max, open_min = task["failure"]["gripper_closed_max"], task["success"]["gripper_open_min"]
    tol_xy, lift_req = task["success"]["tol_xy"], task["success"]["require_lift_m"]
    max_h_rest = task["success"]["max_height_above_rest"]
    max_steps = env0.max_steps
    home = np.array(task["control"]["home_qpos"], float)
    positions = {p["id"]: (p["x"], p["y"]) for p in load_yaml("configs/eval_positions.yaml")["positions"]}
    pos_ids = args.positions if args.positions is not None else sorted(positions)

    pols = {}
    for c in args.conds:
        d = pick_seed(c, args.policy_prefix)
        if d is None:
            print(f"[skip] {c}: 체크포인트 없음 (checkpoints/{args.policy_prefix}_{c})")
            continue
        pols[c] = (d.name, PolicyRunner(d))
        print(f"[policy] {c}: {d.parent.name}/{d.name}")
    # 시행 순서: 위치마다 조건을 섞음 (시드 고정, 위치 id에만 의존해 이어하기에도 같은 순서)
    trials = []
    for pid in pos_ids:
        order = list(np.random.default_rng(args.order_seed + pid).permutation(sorted(pols)))
        trials += [(pid, c) for c in order]
    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    done_keys = set(zip(done.pos_id, done.cond, done["round"])) if len(done) else set()
    todo = [(p, c) for p, c in trials if (p, c, args.round) not in done_keys]
    print(f"시행 {len(trials)}개 중 남은 것 {len(todo)}개 (기록: {out_csv})")
    if not todo:
        return

    arm = RealArm(sim=not real, speed_scale=args.speed)
    ik = IKSolver(env0.model, env0.joint_names)
    ik.lo, ik.hi = np.maximum(ik.lo, arm.q_lo[:5]), np.minimum(ik.hi, arm.q_hi[:5])
    if real:
        import cv2
        from envs.perception import CubeDetector
        from place_overlay import Overlay
        det = CubeDetector()
        ov = Overlay(det.K, det.dist, det.T_robot_cam)
        cam = CamWorker(det)
        if input(f"\n실물 팔로워로 {len(todo)}개 시행을 실행합니다 (속도 x{args.speed}). Enter (취소: q): ").strip().lower() == "q":
            cam.close()
            return
    busy0 = busy_processes()
    arm.connect()
    if not real:
        cam = SimCam(arm)
    q_home = home.copy()

    def safe_move(q_goal, settle=0.2):
        """관절 공간 직선 이동이 작업 반경/높이 검사에 걸리면(경로 중간에 팔이 뻗음) 관절을 하나씩 옮긴다:
        어깨 들기 -> 팔꿈치 -> 손목 -> 팬 -> 손목 회전 (어깨를 먼저 뒤로 들면 반경이 줄어듦).
        그래도 안 되면 예외 (그 자리에서 멈춤). 리허설에서 정책이 팔을 뻗은 채(반경 343 mm) 끝나 홈 복귀가 막힌 것 대응 (2026-12-02)."""
        q_goal = np.clip(q_goal, arm.q_lo, arm.q_hi)
        try:
            return arm.move_to(q_goal, hz=HZ, settle=settle)
        except RuntimeError as ex:
            arm.hold()
            q0 = arm.last_cmd = np.clip(arm.read_q(), arm.q_lo, arm.q_hi)
            p0 = arm.grasp_point(q0)
            print(f"  [복귀] 관절 직선 이동 불가({ex}). 현재 관절 {np.rad2deg(q0).round(0).tolist()} deg, "
                  f"파지점 {(p0 * 1000).round(0).tolist()} mm -> 관절을 하나씩 이동 (어깨, 팔꿈치, 손목, 팬, 회전)", flush=True)
        q = q0.copy()
        order = plan_jointwise(q, q_goal)
        if order is None:
            raise RuntimeError("홈으로 돌아갈 안전한 관절 순서를 찾지 못함 -> 그 자리에서 멈춤 (팔을 받치고 종료하세요)")
        print(f"  [복귀] 관절 순서 {[arm_names[j] for j in order]}", flush=True)
        for j in order:
            q = q.copy()
            q[j] = q_goal[j]
            arm.move_to(q, hz=HZ, settle=0.0)
        return arm.move_to(q_goal, hz=HZ, settle=settle)

    gmap = None
    if real and not args.no_grip_map:
        from envs.gripper_map import GripperMap
        gmap = GripperMap(args.grip_map)
        print(f"[gripper] 집게 읽음값 보정 사용: {args.grip_map} (실물 {np.round(np.rad2deg(gmap.real), 1).tolist()} -> 시뮬 {np.round(np.rad2deg(gmap.sim), 1).tolist()} deg)")
    arm_names = ["pan", "lift", "elbow", "wrist", "roll"]

    def plan_jointwise(q0, q_goal):
        """관절을 하나씩 옮기는 순서 중 모든 중간 명령이 arm.check(반경/높이/관절 범위)를 통과하는 첫 순서 (순기구학만, 구동 없음)."""
        import itertools
        step = arm.max_step(1 / HZ)

        def ok(a, b):
            ref = a.copy()
            while np.max(np.abs(b - ref)) > 1e-9:
                q = ref + np.clip(b - ref, -step, step)
                if arm.check(q, ref):
                    return False
                ref = q
            return True

        for order in itertools.permutations([1, 2, 3, 0, 4]):
            q, good = q0.copy(), True
            for j in order:
                t = q.copy()
                t[j] = q_goal[j]
                if not ok(q, t):
                    good = False
                    break
                q = t
            if good and ok(q, q_goal):
                return list(order)
        return None

    def aside(y_box):
        """상자 반대쪽으로 팬 80도 (홈 자세의 팔이 카메라에서 상자를 가림, calib_place.py와 같은 규칙).
        팬 -80 -> 집게 y +22 cm, +80 -> y -22 cm."""
        q = q_home.copy()
        q[0] = np.deg2rad(-80.0) if y_box <= 0 else np.deg2rad(80.0)
        return np.clip(q, arm.q_lo, arm.q_hi)
    rows = []
    try:
        arm.move_to(q_home, hz=HZ, settle=0.3)
        for ti, (pid, cond) in enumerate(todo):
            x, y = positions[pid]
            seed_name, pol = pols[cond]
            print(f"\n=== [{ti + 1}/{len(todo)}] 위치 {pid} ({x * 100:.0f}, {y * 100:+.0f}) cm, 조건 {cond} ===", flush=True)
            # ---------- 배치: 팔을 상자 자리 반대쪽으로 비킨 채로 놓고 시작 위치 검출 ----------
            if real:
                say("팔이 옆으로 움직입니다", real)
                safe_move(aside(y), settle=0.3)
                cam.reset()
                det.tf.hint_px = ov.project(ov.box_top(x, y, ov.target_yaw(x, y))).mean(0)   # 배치 목표 근처부터 찾기
                win = "eval_real: place the box (space: start, q: quit)"
                key = -1
                while True:
                    d, _, _ = cam.get()
                    frame = cam.live_frame()   # 화면은 실시간 프레임, 윤곽은 마지막 검출
                    if frame is None:
                        time.sleep(0.02)
                        continue
                    img, ok = ov.draw(frame.copy(), pid, None if d is None or d.source != "camera" else d.xyz,
                                      None if d is None or d.source != "camera" else d.yaw)
                    show(win, img)
                    key = cv2.waitKey(20) & 0xFF
                    if key == ord("q") or (key == ord(" ") and ok) or key == ord("f"):   # f: 초록이 아니어도 강제 시작
                        break
                if key == ord("q"):
                    break
            else:
                import mujoco
                e = arm.env
                e.reset(seed=90_000 + pid, options={"object_xy": (x, y)})
                e.target = e._q_true()
                arm.last_cmd = None
                safe_move(aside(y), settle=0.3)
            start_xyz, start_yaw = cam.fresh()
            if start_xyz is None:
                print("  시작 검출 실패 -> 이 시행은 건너뜀")
                continue
            safe_move(q_home, settle=0.3)   # 정책은 홈에서 시작 (시뮬 학습과 같음). 시작 검출값은 마지막 값으로 유지
            # 시작 자세 맞춤 (2026-12-03): 팔꿈치가 큰 각도 쪽에서 홈으로 들어오면 마찰로 약 2.4도 크게 멈춘다 (12/2 80시행 중 11시행).
            # 항상 작은 각도 쪽(24도)을 거쳐 홈으로 들어온다. 모든 조건, 모든 시행에 같게 적용. 1도 넘게 어긋나면 최대 2회 더.
            q_via = q_home.copy()
            q_via[2] = np.deg2rad(START_VIA_ELBOW_DEG)
            for n_via in range(1, 4):
                safe_move(q_via, settle=0.3)
                safe_move(q_home, settle=0.3)
                elbow0 = float(np.rad2deg(arm.read_q()[2]))
                if abs(elbow0 - np.rad2deg(q_home[2])) <= START_ELBOW_TOL_DEG:
                    break
            start_ok = abs(elbow0 - np.rad2deg(q_home[2])) <= START_ELBOW_TOL_DEG
            print(f"  [시작 자세] 팔꿈치 {elbow0:.1f} deg (홈 {np.rad2deg(q_home[2]):.1f}), 경유 {n_via}회"
                  f"{'' if start_ok else '  <- 경고: 1도 넘게 어긋남 (그대로 진행, 기록에 남음)'}", flush=True)
            place_err = (start_xyz[:2] - [x, y]) * 1000
            # ---------- 정책 실행 ----------
            log = {k: [] for k in ["t", "q", "target", "action", "obj", "source", "gp", "loop_ms", "grip_raw", "src_raw", "det_age"]}
            target = arm.read_q()
            arm.last_cmd = target.copy()
            arm.new_segment()
            held_ever = raised_ever = False
            prev_obj = np.asarray(start_xyz, float).copy()
            released_at, status, note = None, "timeout", ""
            estop_cm = EStop() if interactive else None
            try:
                if estop_cm:
                    arm.estop = estop_cm.__enter__()
                t_ep = time.perf_counter()
                for step in range(max_steps):
                    t0 = time.perf_counter()
                    if args.inject_estop and ti + 1 == args.inject_estop[0] and step == args.inject_estop[1]:
                        print("\n[E-STOP] (리허설) 키 입력 흉내 -> 현재 자세 유지, 이후 명령 중단", flush=True)
                        arm.estop.stop.set()
                    q = arm.read_q()
                    g_raw = float(q[5])
                    if gmap is not None:   # 집게 읽음값 보정 (모든 조건 공통, envs/gripper_map.py). 명령(target)은 그대로
                        q[5] = gmap.to_sim(q[5])
                    gp = arm.grasp_point(q)
                    # 쥐고 있음: 닫힘 범위인데 완전히 닫히지 못하고 명령보다 덜 닫힘 (상자가 날 사이에 있음)
                    holding = bool(q[5] <= closed_max and q[5] > np.deg2rad(4.0) and target[5] < q[5] - np.deg2rad(3.0))
                    cam.set_state(gp, holding)
                    d, _, _ = cam.get()
                    obj = d.xyz if d is not None and d.xyz is not None else start_xyz
                    src = d.source if d is not None else "none"
                    src_raw = src                                                    # 검출 스레드가 낸 그대로 (진단 기록용)
                    det_age = (time.time() - d.t) if (real and d is not None) else 0.0   # 검출 나이 (s)
                    # 검출 스레드가 새 값을 못 냈으면(상자가 가려지면 전체 탐색에 프레임당 ~2.7 s) 오래된 'camera' 값을 '마지막 값'으로 본다.
                    # 시뮬 규칙(가림 -> 마지막 값)과 같게. 2026-12-02 첫 실물 시험: 이 처리 없이 들어 올리는 동안 관측이 테이블 위
                    # 옛 검출값(camera)에 멈춰 있어, 정책이 놓친 줄 알고 집게를 열었다 (2/2 낙하).
                    if real and src == "camera" and time.time() - d.t > STALE_S:
                        src = "last"
                    # 검출 스레드의 'fk_hold'는 늦게 도착한 옛 판정일 수 있다 (2026-12-02 네 번째 실물 시험: 놓은 뒤에도 fk_hold가 남아
                    # 온라인 성공 조건(카메라/마지막 값)이 안 맞아 정책이 계속 돌며 다시 집으려 내려가 안전 정지). 쥠 판정은 아래 제어 루프 규칙만 쓴다.
                    if src == "fk_hold":
                        src = "last"
                    # '마지막 값' = 직전에 정책에 보여 준 값 (시뮬 RealObsEnv의 _shown). 쥔 동안 보여 준 파지점도 포함.
                    # 2026-12-02 두 번째 실물 시험: 검출 스레드의 마지막 카메라 값(시작 위치)을 쓰면, 목표에서 쥠 판정이 풀리는 순간
                    # 관측이 시작 위치로 되돌아가 정책이 상자를 시작 위치 쪽으로 다시 옮기다 공중에서 놓았다.
                    if src not in ("camera", "fk_hold"):
                        obj = np.asarray(prev_obj, float).copy()
                    # 쥔 뒤 파지점 (시뮬 RealObsEnv와 같은 규칙: 쥐고 있고 직전 관측이 파지점 3 cm 안이면 파지점).
                    # 검출 스레드가 늦어도 제어 루프에서 바로 적용한다.
                    if holding and np.linalg.norm(np.asarray(prev_obj) - gp) < 0.03:
                        obj, src = gp.copy(), "fk_hold"
                    prev_obj = np.asarray(obj, float).copy()
                    obs = env0.build_obs(q, obj, goal_pos, closed_max, open_min)
                    a = np.clip(pol(obs), -1, 1)
                    target = np.clip(target + a * max_delta, arm.q_lo, arm.q_hi)
                    arm.command(target, 1 / HZ, q_meas=q)
                    held_ever |= holding
                    if holding and gp[2] - rest_z >= lift_req:
                        raised_ever = True
                    for k, v in zip(log, [time.perf_counter() - t_ep, q, target.copy(), a, np.array(obj), src, gp, 0.0, g_raw, src_raw, det_age]):
                        log[k].append(v)
                    # 종료 조건
                    in_zone = bool(np.all(np.abs(np.array(obj)[:2] - goal_xy) <= tol_xy))
                    # 시뮬 학습 환경과 같은 종료: 들어 올린 적 있고, 놓았고(쥠 아님 + 집게 열림), 상자 추정 위치가 목표 구역 안 테이블 높이.
                    # 놓은 직후 집게/팔이 윗면을 가리므로 '마지막 값'(놓을 때의 파지점)도 인정한다 (리허설에서 카메라 값만 인정하면
                    # 놓은 뒤에도 정책이 계속 돌아 상자를 다시 집어 옮기는 것을 확인, 2026-12-02). 최종 판정은 비킨 뒤 카메라로 따로 한다.
                    on_table = float(np.array(obj)[2]) - rest_z <= max_h_rest
                    if raised_ever and not holding and q[5] >= open_min and in_zone and on_table and src in ("camera", "last"):
                        status = "success_online"
                        break
                    if held_ever and not holding and q[5] >= open_min:
                        released_at = released_at or step
                        if step - released_at >= int(1.0 * HZ):
                            status = "released"
                            break
                    if real:
                        if CROP_VIEW and step % 3 == 0 and cam.live_frame() is not None:   # 시연 촬영용: 정책 실행 중에도 실시간 화면 (10 Hz)
                            live = cam.live_frame().copy()
                            live[:30] = 0
                            cv2.putText(live, f"DEMO  {cond}  t {t0 - t_ep:4.1f} s", (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                            show(win, live)
                        if cv2.waitKey(1) & 0xFF != 255:
                            raise KeyboardInterrupt("E-STOP (카메라 창 키)")
                        dt_used = time.perf_counter() - t0
                        time.sleep(max(0.0, 1 / HZ - dt_used))
                    log["loop_ms"][-1] = (time.perf_counter() - t0) * 1000
            except KeyboardInterrupt as ex:
                status, note = "estop", str(ex)
                print(f"  [중단] {ex}")
                arm.hold()
            except RuntimeError as ex:
                status, note = "safety", str(ex)
                print(f"  [안전 검사] {ex}")
                arm.hold()
            finally:
                if estop_cm:
                    estop_cm.__exit__(None, None, None)
                    arm.estop = None
            ep_time = log["t"][-1] if log["t"] else 0.0
            # ---------- 뒤처리: 쥐고 있으면 사람이 받고, 위로 빼고, 옆으로 비킴 ----------
            if status == "estop" and interactive:
                if ask("  비상정지. 계속하려면 Enter, 끝내려면 q: ").strip().lower() == "q":
                    break
            q_now = arm.read_q()
            # 기준 명령을 관절 범위 안으로: 측정 자세가 범위를 살짝 넘으면(예: 손목 95.0x deg) 범위로 자른 명령이 '팔을 움직이는' 것으로
            # 보여 반경 검사(0.350 m)에 걸린다 (리허설 2026-12-02). 실제 움직임은 0.1도 미만.
            arm.last_cmd = np.clip(q_now, arm.q_lo, arm.q_hi)
            q_now = arm.last_cmd.copy()
            still_holding = bool(q_now[5] <= closed_max and q_now[5] > np.deg2rad(4.0))
            if still_holding and arm.grasp_point(q_now)[2] - rest_z > 0.01:
                say("상자를 손으로 받치세요. 3초 뒤 집게가 열립니다", real)
                t_end = time.time() + (3 if real else 0)
                while time.time() < t_end:
                    arm.command(q_now, 1 / HZ)
                    time.sleep(1 / HZ)
            try:   # 집게 열기 (팔 관절은 그대로)
                arm.move_to(np.append(q_now[:5], 1.0), hz=HZ, settle=0.3)
            except RuntimeError as ex:
                arm.hold()
                print(f"  [복귀] 집게 열기 중 안전 검사({ex}), 관절 {np.rad2deg(q_now).round(1).tolist()} deg, "
                      f"범위 밖 관절 {[i for i in range(6) if q_now[i] < arm.q_lo[i] or q_now[i] > arm.q_hi[i]]}", flush=True)
                raise
            gp = arm.grasp_point(arm.read_q())
            try:   # 위로 5 cm (상자를 치지 않게), 관절 한계 안에서 되는 만큼
                q_up = np.append(ik.solve(gp + [0, 0, 0.05], arm.read_q()[:5]), 1.0)
                arm.move_to(np.clip(q_up, arm.q_lo, arm.q_hi), hz=HZ, settle=0.2)
            except Exception:  # noqa: BLE001
                pass
            safe_move(q_home, settle=0.2)
            safe_move(aside(goal_xy[1]), settle=0.5)   # 목표(y +16 cm) 반대쪽으로 비킴 (집게 y -22 cm)
            if real:
                gx, gy = goal_xy
                det.tf.hint_px = ov.project(ov.box_top(gx, gy, 0.0)).mean(0)   # 최종 검출: 목표 구역 근처부터 찾기
            final_xyz, _ = cam.fresh()
            if real:
                final_view(cam, ov, win)
            # ---------- 판정 ----------
            q_end = np.array(log["q"][-1]) if log["q"] else q_now
            final_src = "camera"
            if final_xyz is None and log["obj"]:
                # 최종 카메라 검출 실패(목표 위치는 카메라에서 멀고 비스듬해 저조도에서 특징점 부족, 2026-12-02) ->
                # 정책에 마지막으로 보여 준 상자 위치(놓을 때의 파지점)로 자동 판정하고 사람이 눈으로 확인/수정한다
                final_xyz, final_src = np.array(log["obj"][-1], float), "last_obs"
            elif final_xyz is None:
                final_src = "none"
            in_zone_final = final_xyz is not None and bool(np.all(np.abs(final_xyz[:2] - goal_xy) <= tol_xy))
            # 정책이 스스로 놓지 않고 시간 초과로 끝나 스크립트가 집게를 열어 놓은 경우는 성공이 아님 (2026-12-02 본 평가 1번 시행)
            success = bool(in_zone_final and raised_ever and not still_holding and status not in ("estop", "safety"))
            ftype = None
            if not success and log["q"]:
                obj_est = np.array(log["obj"])
                fcfg = dict(task["failure"], tol_xy=tol_xy, perception_err_m=1e9)   # 인식 유형은 실물에서 자동 판정하지 않음
                ftype = classify_failure(False, obj_est, obj_est, np.array(log["gp"]), np.array(log["q"])[:, 5], goal_xy, rest_z, 1 / HZ, fcfg)
            dmin = float(np.min(np.linalg.norm(np.array(log["gp"]) - np.array(log["obj"]), axis=1))) if log["gp"] else np.nan
            loop = np.array(log["loop_ms"][1:]) if len(log["loop_ms"]) > 2 else np.array([np.nan])
            row = {"pos_id": pid, "cond": cond, "round": args.round, "grip_map": (args.grip_map if gmap is not None else False), "policy": f"{args.policy_prefix}_{cond}/{seed_name}", "x": x, "y": y,
                   "start_x": float(start_xyz[0]), "start_y": float(start_xyz[1]),
                   "start_elbow_deg": elbow0, "start_via_n": n_via,
                   "start_yaw_deg": float(np.degrees(start_yaw)), "place_err_x_mm": float(place_err[0]), "place_err_y_mm": float(place_err[1]),
                   "status": status, "success_auto": success, "success": success, "failure_type": ftype or "",
                   "held_ever": bool(held_ever), "raised_ever": bool(raised_ever),
                   "final_src": final_src, "script_release": bool(still_holding),
                   "final_x": float(final_xyz[0]) if final_xyz is not None else np.nan,
                   "final_y": float(final_xyz[1]) if final_xyz is not None else np.nan,
                   "final_err_mm": float(np.linalg.norm(final_xyz[:2] - goal_xy) * 1000) if final_xyz is not None else np.nan,
                   "min_grasp_obj_dist_mm": dmin * 1000, "time_s": float(ep_time) if real else len(log["q"]) / HZ, "steps": len(log["q"]),
                   "min_grasp_height_mm": float(np.min(np.array(log["gp"])[:, 2]) * 1000) if log["gp"] else np.nan,
                   "max_cmd_lead_deg": float(np.rad2deg(np.max(np.abs(np.array(log["target"])[:, :5] - np.array(log["q"])[:, :5])))) if log["q"] else np.nan,
                   "loop_ms_mean": float(np.nanmean(loop)), "loop_ms_max": float(np.nanmax(loop)),
                   "frac_camera": float(np.mean(np.array(log["source"]) == "camera")) if log["source"] else np.nan,
                   "frac_fk_hold": float(np.mean(np.array(log["source"]) == "fk_hold")) if log["source"] else np.nan,
                   "note": note, "speed": args.speed, "busy": len(busy0), "mode": "real" if real else ("rehearsal" if args.rehearse else "dry-run"),
                   "date": time.strftime("%Y-%m-%d %H:%M:%S")}
            print(f"  결과: {'성공' if success else '실패 (' + (ftype or status) + ')'} | 상태 {status}, 들어 올림 {raised_ever}, "
                  f"최종 오차 {row['final_err_mm']:.0f} mm({final_src}), 파지점-상자 최소 {dmin * 1000:.0f} mm, {row['time_s']:.1f} s, "
                  f"루프 {row['loop_ms_mean']:.1f}/{row['loop_ms_max']:.0f} ms", flush=True)
            if interactive:
                ans = ask("  Enter: 그대로 기록 | s: 성공으로 | f <유형>: 실패로(reach/grasp/drop/other/perception) | r: 이 시행 버리고 다시 | q: 종료 > ").strip().lower()
                if ans == "r":
                    todo.append((pid, cond))
                    continue
                if ans == "q":
                    break
                if ans == "s":
                    row.update(success=True, failure_type="", note=(note + " 사람이 성공으로 수정").strip())
                elif ans.startswith("f"):
                    row.update(success=False, failure_type=(ans.split() + ["other"])[1] if len(ans.split()) > 1 else (ftype or "other"),
                               note=(note + " 사람이 실패로 수정").strip())
            rows.append(row)
            name = f"r{args.round}_pos{pid:02d}_{cond}_{time.strftime('%m%d_%H%M%S')}{'' if real else '_dryrun'}"
            np.savez_compressed(OUT_NPZ / f"{name}.npz", **{k: np.array(v) for k, v in log.items()})
            row["log"] = name
            allr = pd.concat([done, pd.DataFrame(rows)]) if len(done) else pd.DataFrame(rows)
            allr.to_csv(out_csv, index=False)
    finally:
        try:
            arm.shutdown()
        finally:
            cam.close()
    if rows:
        df = pd.DataFrame(rows)
        print("\n이번 실행 요약 (성공/시행):")
        print(df.groupby("cond").success.agg(["sum", "count"]).to_string())


if __name__ == "__main__":
    main()
