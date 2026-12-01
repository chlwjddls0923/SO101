"""gap 주입 실험 (시뮬): 실물에 가장 가까운 시뮬(정합 동역학, DR 없음)에 gap 원인을 **하나씩** 여러 크기로 넣어
정책별 성공률이 얼마나 떨어지는지 본다. "왜 sim-to-real gap이 생기는가"를 원인별로 나눠 보기 위한 실험.

- 정책: 조건별 BC (BCcond_C0raw = 보정 없음, BCcond_C0sysid = 동역학 정합, BCcond_C1 = 추측 DR, 있으면 BCcond_C2), 시드 전부
- 기준 환경: configs/task.yaml(정합 동역학) + DR 없음. 주입 항목은 FACTORS (한 번에 하나)
- 평가: 평가 격자 20곳 x reps회, 에피소드 시드 고정
예: python scripts/gap_injection.py --conds BCcond_C0raw --reps 3 --tag _C0raw
출력: results/gap_injection{tag}.csv (정책 시드별), scripts/gap_injection.py --summarize 로 results/gap_injection.md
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
from envs.so101_pick_place import SO101PickPlaceEnv


def nrm(std, unit, n=None):
    d = {"type": "normal", "mean": 0.0, "std": std, "unit": unit}
    return d if n is None else {"per_axis": [d] * n}


def xy_only(std_mm):
    return {"per_axis": [{"type": "normal", "mean": 0.0, "std": std_mm, "unit": "mm"}] * 2 + [{"type": "constant", "value": 0.0, "unit": "mm"}]}


# (항목, 표시 이름, 크기, DR 파라미터)
FACTORS = [("base", "기준 (주입 없음)", "-", {})]
for v in (2.5, 5.0, 10.0):
    FACTORS.append(("obs_bias", "인지 편향 (에피소드 고정, x/y 표준편차 mm)", v, {"obs_bias": xy_only(v)}))
for v in (0.2, 2.0, 5.0):
    FACTORS.append(("obs_noise", "인지 흩어짐 (매 스텝, x/y 표준편차 mm)", v, {"obs_noise": xy_only(v)}))
for v in (0.5, 1.0, 2.0):
    FACTORS.append(("joint_offset", "관절 오프셋 (관절별 표준편차 deg)", v, {"joint_offset": nrm(v, "deg")}))
for v in (66.0, 100.0, 150.0):
    FACTORS.append(("control_delay", "제어 지연 (ms, 고정)", v, {"control_delay": {"type": "constant", "value": v, "unit": "ms"}}))
for v in (0.67, 1.5):
    FACTORS.append(("kp_scale", "서보 강성 배율 (정합 값 대비)", v, {"kp_scale": {"type": "constant", "value": v, "unit": "scale"}}))
for v in (0.5, 1.5):
    FACTORS.append(("friction_scale", "물체 마찰 배율", v, {"friction_scale": {"type": "constant", "value": v, "unit": "scale"}}))


# 조합 주입: 실측 수준의 원인을 함께 넣음 (효과가 더해지는지)
COMBOS = [("base", "기준 (주입 없음)", "-", {}),
          ("bias+delay", "편향 2.5 mm + 지연 66 ms", "-", {"obs_bias": xy_only(2.5), "control_delay": {"type": "constant", "value": 66.0, "unit": "ms"}}),
          ("bias+offset", "편향 2.5 mm + 관절 오프셋 0.5도", "-", {"obs_bias": xy_only(2.5), "joint_offset": nrm(0.5, "deg")}),
          ("delay+offset", "지연 66 ms + 관절 오프셋 0.5도", "-", {"control_delay": {"type": "constant", "value": 66.0, "unit": "ms"}, "joint_offset": nrm(0.5, "deg")}),
          ("all3", "편향 2.5 mm + 지연 66 ms + 오프셋 0.5도", "-", {"obs_bias": xy_only(2.5), "control_delay": {"type": "constant", "value": 66.0, "unit": "ms"}, "joint_offset": nrm(0.5, "deg")})]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", nargs="+", default=["BCcond_C0raw", "BCcond_C0sysid", "BCcond_C1"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tag", default="")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--combos", action="store_true", help="하나씩 대신 조합(COMBOS) 주입")
    args = ap.parse_args()
    out = PROJECT_ROOT / "results"
    if args.summarize:
        return summarize(out, "gap_injection_combo_" if args.combos else "gap_injection_")
    positions = [(p["x"], p["y"]) for p in load_yaml("configs/eval_positions.yaml")["positions"]]
    rows = []
    for cond in args.conds:
        pols = [(d.name, PolicyRunner(d)) for d in checkpoint_dirs(cond)]
        for key, label, level, params in (COMBOS if args.combos else FACTORS):
            cfg = {"name": "C0", "params": {}} if not params else {"name": f"inject_{key}", "params": params}
            env = SO101PickPlaceEnv(cfg, task_config="configs/task.yaml")
            for seed, pol in pols:
                s = 0
                n = len(positions) * args.reps
                for k in range(n):
                    obs, _ = env.reset(seed=70_000 + k, options={"object_xy": positions[k % len(positions)]})
                    while True:
                        obs, r, te, tr, info = env.step(pol(obs))
                        if te or tr:
                            break
                    s += info["is_success"]
                rows.append({"cond": cond, "seed": seed, "factor": key, "label": label, "level": level, "n": n, "successes": s, "success_rate": s / n})
            g = [r["success_rate"] for r in rows if r["cond"] == cond and r["factor"] == key and r["level"] == level]
            print(f"{cond} {key} {level}: 중앙값 {np.median(g):.3f} (최소 {min(g):.2f} ~ 최대 {max(g):.2f})", flush=True)
        pd.DataFrame(rows).to_csv(out / f"gap_injection{'_combo' if args.combos else ''}{args.tag}.csv", index=False)


def summarize(out, prefix="gap_injection_"):
    files = [f for f in sorted(out.glob(f"{prefix}*.csv")) if prefix != "gap_injection_" or "combo" not in f.name]
    d = pd.concat([pd.read_csv(f) for f in files])
    name = prefix.rstrip("_")
    d.to_csv(out / f"{name}.csv", index=False)
    conds = list(dict.fromkeys(d.cond))
    lines = ["# gap 주입 실험 (시뮬)", "",
             "기준 환경 = 정합 동역학(configs/task.yaml), DR 없음. 한 번에 한 항목만 넣음. 값 = 정책 시드별 성공률의 중앙값 (최소~최대), "
             f"정책마다 {int(d.n.iloc[0])}회 (평가 격자 20곳 x {int(d.n.iloc[0]) // 20}).", "",
             "| 주입 항목 | 크기 | " + " | ".join(conds) + " |", "|---|---|" + "---|" * len(conds)]
    for (key, label, level), g in d.groupby(["factor", "label", "level"], sort=False):
        cells = []
        for c in conds:
            x = g[g.cond == c].success_rate
            cells.append(f"{x.median():.2f} ({x.min():.2f}~{x.max():.2f})" if len(x) else "-")
        lines.append(f"| {label} | {level} | " + " | ".join(cells) + " |")
    (out / f"{name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
