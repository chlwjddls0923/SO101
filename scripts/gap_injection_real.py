"""실물에서 찾은 차이를 시뮬(실물 대리 환경, all)에 하나씩 넣어 gap을 재현하는지 (2026-12-02 실물 80시행 후).
변형:
  base     : 실물 대리 환경 그대로 (정합 동역학 + 지연 + 가림 + 쥔 뒤 파지점)
  nocam    : 정책 실행 중 카메라 갱신 없음 (실물 80시행 카메라 직접 검출 0%) -> 시작 검출값과 쥔 뒤 파지점만
  gripcomp : 집게 눌림 - 상자를 쥐었을 때 보고 각도가 명령에 따라 변함 (실물: 명령 -10도에서 원래값 6.9도, 3.4도에서 10.0도 ->
             보정 후 17.1도 + 0.10 x (명령 + 10도)). 시뮬은 단단해 17.1도 고정
  kpswitch : 서보 강성이 쥐면 x0.67, 빈손 x1.0 (results/alignment.md 보완; 시뮬은 에피소드당 고정)
  all      : 셋 다
판정 = docs/success_rule.md (놓기 각도 21도, scripts/eval_sim_release_rule.py와 같은 함수).
예: python scripts/gap_injection_real.py --conds BCcond3_C2 --variant nocam --tag _C2_nocam
출력: results/gap_real_{tag}.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from envs.common import PROJECT_ROOT, load_yaml
from envs.policy import PolicyRunner, checkpoint_dirs
from eval_obs_pipeline import RealObsEnv
from eval_sim_release_rule import judge

VARIANTS = {"base": (False, False, False), "nocam": (True, False, False), "gripcomp": (False, True, False),
            "kpswitch": (False, False, True), "all": (True, True, True)}
COMP_SLOPE = 0.10   # deg/deg: (17.1 + 1.35) 보정값 기준, 명령 -10 -> 3.4도에서 원래값 6.9 -> 10.0도 (results/gripper_states_real.json, 시행 기록)


class GapEnv(RealObsEnv):
    def __init__(self, *a, nocam=False, gripcomp=False, kpswitch=False, **k):
        super().__init__(*a, delay=True, occlusion=True, fkhold=True, **k)
        self.nocam, self.gripcomp, self.kpswitch = nocam, gripcomp, kpswitch

    def _occluded(self) -> bool:
        return True if self.nocam else super()._occluded()

    def _box_blocked(self) -> bool:
        q = self._q_true()
        return bool(q[5] <= self.closed_max and q[5] > np.deg2rad(4.0) and self.target[5] < q[5] - np.deg2rad(3.0))

    def _q_reported(self) -> np.ndarray:
        q = super()._q_reported()
        if self.gripcomp and self._box_blocked():
            q[5] += np.deg2rad(COMP_SLOPE * max(0.0, np.rad2deg(self.target[5]) + 10.0))
        return q

    def step(self, action):
        if self.kpswitch:
            s = self.params.kp_scale * (0.67 if self._box_blocked() else 1.0)
            self.model.actuator_gainprm[self.act_ids, 0] = self.kp0 * s
            self.model.actuator_biasprm[self.act_ids, 1] = -self.kp0 * s
        return super().step(action)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", nargs="+", required=True)
    ap.add_argument("--variant", choices=list(VARIANTS), required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    task = load_yaml("configs/task.yaml")
    goal, tol, lift = np.array(task["goal"]["pos"], float), task["success"]["tol_xy"], task["success"]["require_lift_m"]
    positions = [(p["x"], p["y"]) for p in load_yaml("configs/eval_positions.yaml")["positions"]]
    nc, gc, ks = VARIANTS[a.variant]
    env = GapEnv("configs/dr/c0.yaml", task_config="configs/task.yaml", nocam=nc, gripcomp=gc, kpswitch=ks)
    rows = []
    for cond in a.conds:
        for d in checkpoint_dirs(cond):
            pol = PolicyRunner(d)
            n, s21, sn = len(positions) * a.reps, 0, 0
            for k in range(n):
                obs, _ = env.reset(seed=80_000 + k, options={"object_xy": positions[k % len(positions)]})
                rest_z = env.obj_pos()[2]
                Q, GP, OBJ, HELD = [], [], [], []
                while True:
                    obs, r, te, tr, info = env.step(pol(obs))
                    Q.append(env._q_reported()[5]); GP.append(env.grasp_pos()); OBJ.append(env.obj_pos()); HELD.append(env._holding())
                    if te or tr:
                        break
                sn += bool(info["is_success"])
                s21 += judge(*map(np.array, (Q, GP, OBJ, HELD)), goal, tol, rest_z, lift, 21.0)
            rows.append({"cond": cond, "seed": d.name, "variant": a.variant, "n": n, "rule21_rate": s21 / n, "native_rate": sn / n})
            print(cond, d.name, a.variant, s21, "/", n, flush=True)
    pd.DataFrame(rows).to_csv(PROJECT_ROOT / f"results/gap_real{a.tag}.csv", index=False)


if __name__ == "__main__":
    main()
