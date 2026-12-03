"""대안 경로(4-4 전환): 조건별 환경에서 IK 규칙 정책의 **성공 시연만** 모아 조건별 BC를 학습하기 위한 수집 스크립트.

12/3까지 PPO가 BC를 넘지 못하면 PPO 대신 이 방식으로 조건(C0raw, C0sysid, C1, C2)을 비교한다.
- 환경: configs/train.yaml conditions의 DR 설정 + task_overrides (C0raw는 기본 동역학)
- 비대칭 교사-학생(기본): IK 교사는 참값 상태로 행동을 계산하고, 학생 입력은 같은 스텝의 노이즈 관측. 라벨 = 교사 행동,
  실행 = 라벨 + DART 노이즈. (--teacher noisy: 교사도 노이즈 관측, 2026-12-01 첫 실행 방식)
- 조건 사이 공정성을 위해 성공 에피소드 수를 같게(--n-success) 맞추고, 시도 수와 성공률을 함께 기록
예: python scripts/collect_demos_cond.py --cond C1 --n-success 2900
    python scripts/train_bc.py --demos data/demos/C1_ik_success.npz --out checkpoints/BCcond_C1
출력: data/demos/{cond}_ik_success.npz (+ .json 요약, 커밋 안 함)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from envs.common import PROJECT_ROOT, load_yaml
from envs.scripted import ScriptedPickPlace
from envs.so101_pick_place import SO101PickPlaceEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, help="C0raw | C0sysid | C1 | C2")
    ap.add_argument("--n-success", type=int, default=2900, help="모을 성공 에피소드 수 (조건 공통)")
    ap.add_argument("--max-attempts", type=int, default=20000)
    ap.add_argument("--exec-noise", type=float, default=None, help="DART 실행 노이즈 (기본: configs/bc.yaml 값)")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", default=None)
    ap.add_argument("--obs-pipeline", action="store_true",
                    help="학생 관측을 실물 관측 방식으로 (검출 지연, 카메라 가림 시 마지막 값, 쥔 뒤 파지점). scripts/eval_obs_pipeline.py")
    ap.add_argument("--teacher", choices=["privileged", "noisy"], default="privileged",
                    help="privileged(기본): 교사는 참값 상태(실제 관절각, 실제 물체 위치, 오프셋 보정)로 행동, 학생 입력은 노이즈 관측. noisy: 교사도 노이즈 관측")
    args = ap.parse_args()

    tr, bc = load_yaml("configs/train.yaml"), load_yaml("configs/bc.yaml")
    dr_cfg = tr["conditions"][args.cond]
    task_cfg = (tr.get("task_overrides") or {}).get(args.cond, tr.get("task_config", "configs/task.yaml"))
    noise = bc["demos"]["exec_noise_std"] if args.exec_noise is None else args.exec_noise
    if args.obs_pipeline:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from eval_obs_pipeline import make_env
        env = make_env(dr_cfg, task_cfg, True)
    else:
        env = SO101PickPlaceEnv(dr_cfg, task_config=task_cfg)
    sp = ScriptedPickPlace(env)
    rng = np.random.default_rng(args.seed)
    O, A, E = [], [], []
    n_ok, k, t0 = 0, 0, time.time()
    while n_ok < args.n_success and k < args.max_attempts:
        obs, _ = env.reset(seed=args.seed + k)
        sp.reset()
        eo, ea = [], []
        while True:
            a = sp.teacher() if args.teacher == "privileged" else sp(obs)
            eo.append(obs)   # 학생 입력 = 환경 관측(노이즈, 편향, 관절 오프셋 포함)
            ea.append(a)
            a_exec = np.clip(a + rng.normal(0, noise, a.shape), -1, 1) if noise > 0 else a
            obs, r, te, tr_, info = env.step(a_exec)
            if te or tr_:
                break
        if info["is_success"]:
            O += eo
            A += ea
            E += [k] * len(eo)
            n_ok += 1
        k += 1
        if k % 500 == 0:
            print(f"[{args.cond}] attempts={k} successes={n_ok} ({n_ok / k:.3f}) {time.time() - t0:.0f}s", flush=True)
    out = PROJECT_ROOT / (args.out or f"data/demos/{args.cond}_ik_success.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, obs=np.array(O, np.float32), act=np.array(A, np.float32), ep=np.array(E))
    summ = {"cond": args.cond, "dr_config": dr_cfg, "task_config": task_cfg, "attempts": k, "successes": n_ok,
            "success_rate": n_ok / max(k, 1), "pairs": len(O), "exec_noise_std": noise, "seed": args.seed, "teacher": args.teacher, "obs_pipeline": bool(args.obs_pipeline),
            "reached_target": n_ok >= args.n_success, "wall_s": round(time.time() - t0, 1)}
    out.with_suffix(".json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
