"""실물 관측 파이프라인 재현 평가 (시뮬): 실물에서 정책이 보는 상자 위치는 시뮬 학습 때와 다르다.
  - 지연: 카메라 + 5프레임 중앙값 필터 (약 2스텝 = 66 ms)
  - 가림: 상단 카메라(외부 보정으로 구한 실제 위치)에서 상자 윗면이 로봇 몸체에 가리면 검출이 끊기고 마지막 값을 유지
  - 쥔 뒤: 상자 중심 대신 집게 파지점(순기구학)을 씀 (envs/perception.py의 fk_hold, eval_real.py의 쥠 판정과 같은 규칙)
이 차이만으로 성공률이 떨어지는지 본다. 떨어지면 실물 실패 중 일부는 sim-to-real gap이 아니라 관측 파이프라인 탓이다.

모드: base(시뮬 그대로) / delay / occlusion / fkhold / all(셋 다)
동역학: 정합 값(configs/task.yaml), DR 없음 (gap 주입 실험의 기준 환경과 같음)
예: python scripts/eval_obs_pipeline.py --conds BCcond_C0sysid --reps 3 --tag _C0sysid
    python scripts/eval_obs_pipeline.py --summarize
출력: results/obs_pipeline{tag}.csv, results/obs_pipeline.md
"""
from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import numpy as np
import pandas as pd
import yaml

from envs.common import PROJECT_ROOT, load_yaml
from envs.policy import PolicyRunner, checkpoint_dirs
from envs.so101_pick_place import SO101PickPlaceEnv, cube_half_extents

MODES = {"base": (False, False, False), "delay": (True, False, False), "occlusion": (False, True, False),
         "fkhold": (False, False, True), "all": (True, True, True)}
DELAY_STEPS = 2


class RealObsEnv(SO101PickPlaceEnv):
    def __init__(self, *a, delay=False, occlusion=False, fkhold=False, grip_gap=False, grip_fix=False, **k):
        super().__init__(*a, **k)
        self.use_delay, self.use_occ, self.use_fk = delay, occlusion, fkhold
        # 집게 읽음값 (2026-12-02 실측, envs/gripper_map.py): grip_gap = 실물처럼 읽힘(시뮬 각도 -> 실물 각도),
        # grip_fix = 실물 보정(실물 각도 -> 시뮬 기준). 둘 다 켜면 실물 + 보정을 흉내 (보정 코드 경로 확인용)
        self.grip_gap, self.grip_fix = grip_gap, grip_fix
        if grip_gap or grip_fix:
            from envs.gripper_map import GripperMap
            self.gmap = GripperMap()
        ex = yaml.safe_load((PROJECT_ROOT / "configs/camera/extrinsics.yaml").read_text())
        self.cam_pos = np.array(ex["T_robot_cam"], float)[:3, 3]
        self.half = cube_half_extents(self.task["cube"])
        self.closed_max = self.task["failure"]["gripper_closed_max"]
        self.stats = {"occluded": 0, "fk_hold": 0, "steps": 0}

    def reset(self, *a, **k):
        self._queue = deque()
        self._shown = None
        self.stats = {"occluded": 0, "fk_hold": 0, "steps": 0}
        return super().reset(*a, **k)

    def _occluded(self) -> bool:
        """윗면 중심 + 꼭짓점 쪽 4점 중 2점 이상이 카메라에서 로봇 몸체(상자 아닌 기하)에 막히면 가림 (검출기는 일부 가림까지 버팀)."""
        m, d = self.model, self.data
        R = d.xmat[self.cube_body].reshape(3, 3)
        c = self.obj_pos()
        top = [c + R @ np.array([sx * 0.6 * self.half[0], sy * 0.6 * self.half[1], self.half[2]]) for sx, sy in
               [(0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]]
        blocked = 0
        gid = np.zeros(1, np.int32)
        for p in top:
            v = p - self.cam_pos
            dist = np.linalg.norm(v)
            hit = mujoco.mj_ray(m, d, self.cam_pos, v / dist, None, 1, -1, gid)
            if hit >= 0 and hit < dist - 0.003 and gid[0] != self.cube_geom and m.geom_bodyid[gid[0]] != self.cube_body:
                blocked += 1
        return blocked >= 2

    def _q_reported(self) -> np.ndarray:
        q = super()._q_reported()
        if self.grip_gap:
            q[5] = self.gmap.to_real(q[5])
        if self.grip_fix:
            q[5] = self.gmap.to_sim(q[5])
        return q

    def _holding(self) -> bool:
        q = self._q_reported()
        return bool(q[5] <= self.closed_max and q[5] > np.deg2rad(4.0) and self.target[5] < q[5] - np.deg2rad(3.0))

    def _update_detection(self):
        raw = self.obj_pos() + self.params.obs_bias + self.dr.sample_obs_noise(self.np_random)
        self.stats["steps"] += 1
        if self._shown is None:                      # 첫 검출 (배치 후 정지 상태)
            self._shown = raw.copy()
            self._obj_det = raw
            return
        gp = self.grasp_pos()
        if self.use_fk and self._holding() and np.linalg.norm(self._shown - gp) < 0.03:
            self.stats["fk_hold"] += 1
            self._shown = gp.copy()
            self._queue.clear()
            self._obj_det = self._shown
            return
        if self.use_occ and self._occluded():
            self.stats["occluded"] += 1
            self._obj_det = self._shown             # 마지막 값 유지
            return
        if self.use_delay:
            self._queue.append(raw)
            if len(self._queue) > DELAY_STEPS:
                self._shown = self._queue.popleft()
        else:
            self._shown = raw
        self._obj_det = self._shown


def make_env(dr_cfg, task_cfg, pipeline: bool, **k):
    """pipeline=True면 실물 관측 방식(지연 + 가림 + 쥔 뒤 파지점)을 쓰는 환경."""
    if pipeline:
        return RealObsEnv(dr_cfg, task_config=task_cfg, delay=True, occlusion=True, fkhold=True, **k)
    return SO101PickPlaceEnv(dr_cfg, task_config=task_cfg, **k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", nargs="+", default=["BCcond_C0raw", "BCcond_C0sysid", "BCcond_C1"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tag", default="")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--dr", default="configs/dr/c0.yaml", help="DR 설정 (기본: DR 없음). C2 재학습 판단: configs/dr/c2_provisional.yaml vs c2_measured.yaml")
    ap.add_argument("--modes", nargs="+", default=list(MODES), help="평가할 관측 모드 (예: all)")
    ap.add_argument("--grip-gap", action="store_true", help="집게 읽음값을 실물처럼 (configs/gripper_map.yaml 역변환)")
    ap.add_argument("--grip-fix", action="store_true", help="집게 읽음값 보정 적용 (실물 -> 시뮬 기준)")
    args = ap.parse_args()
    out = PROJECT_ROOT / "results"
    if args.summarize:
        return summarize(out)
    positions = [(p["x"], p["y"]) for p in load_yaml("configs/eval_positions.yaml")["positions"]]
    rows = []
    for cond in args.conds:
        pols = [(d.name, PolicyRunner(d)) for d in checkpoint_dirs(cond)]
        for mode, (dl, oc, fk) in MODES.items():
            if mode not in args.modes:
                continue
            env = RealObsEnv(args.dr, task_config="configs/task.yaml", delay=dl, occlusion=oc, fkhold=fk,
                             grip_gap=args.grip_gap, grip_fix=args.grip_fix)
            for seed, pol in pols:
                s, occ, fkh, steps = 0, 0, 0, 0
                fails = {}
                n = len(positions) * args.reps
                for k in range(n):
                    obs, _ = env.reset(seed=80_000 + k, options={"object_xy": positions[k % len(positions)]})
                    while True:
                        obs, r, te, tr, info = env.step(pol(obs))
                        if te or tr:
                            break
                    s += info["is_success"]
                    occ += env.stats["occluded"]; fkh += env.stats["fk_hold"]; steps += env.stats["steps"]
                    if not info["is_success"]:
                        fails[info["failure_type"]] = fails.get(info["failure_type"], 0) + 1
                rows.append({"cond": cond, "seed": seed, "mode": mode, "dr": Path(args.dr).stem, "n": n, "successes": s, "success_rate": s / n,
                             "occluded_frac": occ / max(steps, 1), "fk_hold_frac": fkh / max(steps, 1),
                             **{f"fail_{t}": fails.get(t, 0) for t in ["perception", "reach", "grasp", "drop", "other"]}})
            g = [r for r in rows if r["cond"] == cond and r["mode"] == mode]
            print(f"{cond} {mode}: 중앙값 {np.median([r['success_rate'] for r in g]):.3f} "
                  f"({min(r['success_rate'] for r in g):.2f}~{max(r['success_rate'] for r in g):.2f}), "
                  f"가림 {np.mean([r['occluded_frac'] for r in g]):.2f}, 파지점 대체 {np.mean([r['fk_hold_frac'] for r in g]):.2f}", flush=True)
        pd.DataFrame(rows).to_csv(out / f"obs_pipeline{args.tag}.csv", index=False)


def summarize(out):
    d = pd.concat([pd.read_csv(f) for f in sorted(out.glob("obs_pipeline_*.csv"))])
    if "dr" in d:   # DR 넣은 평가(C2 재학습 판단용)는 이 표에서 뺌
        d = d[d["dr"].isna() | (d["dr"] == "c0")]
    d.to_csv(out / "obs_pipeline.csv", index=False)
    conds = list(dict.fromkeys(d.cond))
    L = ["# 실물 관측 파이프라인 재현 평가 (시뮬)", "",
         "정합 동역학, DR 없음. 값 = 시드별 성공률 중앙값 (최소~최대) / 스텝 중 가림 비율 / 파지점 대체 비율. "
         f"정책마다 {int(d.n.iloc[0])}회.", "",
         "| 모드 | 설명 | " + " | ".join(conds) + " |", "|---|---|" + "---|" * len(conds)]
    desc = {"base": "시뮬 그대로", "delay": f"검출 {DELAY_STEPS}스텝(66 ms) 지연", "occlusion": "카메라에서 가리면 마지막 값",
            "fkhold": "쥔 뒤 파지점(순기구학)", "all": "셋 다"}
    for mode in MODES:
        cells = []
        for c in conds:
            g = d[(d.cond == c) & (d["mode"] == mode)]
            cells.append(f"{g.success_rate.median():.2f} ({g.success_rate.min():.2f}~{g.success_rate.max():.2f}) / "
                         f"{g.occluded_frac.mean():.2f} / {g.fk_hold_frac.mean():.2f}" if len(g) else "-")
        L.append(f"| {mode} | {desc[mode]} | " + " | ".join(cells) + " |")
    (out / "obs_pipeline.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
