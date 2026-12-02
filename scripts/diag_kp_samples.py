"""kp(서보 강성) DR 진단 (2026-12-02): 시연 수집과 BC 검증 롤아웃에서 실제로 쓰인 kp를 기록한다.

1) 시연 수집을 같은 시드/같은 순서로 그대로 다시 돌려(scripts/collect_demos_cond.py --obs-pipeline 과 같은 루프)
   에피소드마다 (a) DR이 뽑은 kp_scale, (b) MuJoCo 모델에 실제로 들어간 게인 / XML 원래 게인 을 기록.
   (b) / (task.yaml actuator_kp_scale x kp_scale) 가 1이 아니면 이중 곱 등 버그.
   게인은 reset 직후와 에피소드 끝에서 둘 다 읽는다 (도중에 바뀌는지).
   시도 수 / 성공 수가 원래 수집 로그(data/demos/{cond}_ik_success_pipe.json)와 같은지로 재현 여부도 확인.
2) BC 검증 롤아웃 환경(train_bc.py rollout_success, 시드 20000+k, 100회)의 kp_scale.
3) kp 점검에 쓴 고정 kp 환경(실물 대리 환경)의 실제 게인.
출력: results/diag_kp/{cond}_episodes.csv, results/diag_kp/summary.md, results/diag_kp/kp_hist.png
예: python scripts/diag_kp_samples.py --cond C2prov
    python scripts/diag_kp_samples.py --summarize
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from envs.common import PROJECT_ROOT, load_yaml
from envs.scripted import ScriptedPickPlace

OUT = PROJECT_ROOT / "results/diag_kp"
BINS = {"C2prov": [0.67, 0.75, 0.83, 0.92, 1.0001], "C2": [0.67, 0.75, 0.83, 0.92, 1.0001],
        "C1": [0.8, 0.9, 1.0, 1.1, 1.2001]}


def xml_kp(env) -> np.ndarray:
    """XML 원래 게인 (task.yaml 배율 적용 전): 모델을 새로 읽어서."""
    from envs.so101_pick_place import build_model
    m0 = build_model(env.task)   # 같은 MJCF를 새로 컴파일 (task.yaml 배율, DR 적용 전)
    return m0.actuator_gainprm[env.act_ids, 0].copy()


def gain_ratio(env, kp_xml):
    g = env.model.actuator_gainprm[env.act_ids, 0] / kp_xml
    b = -env.model.actuator_biasprm[env.act_ids, 1] / kp_xml
    return g, b


def run(cond: str):
    from eval_obs_pipeline import make_env, RealObsEnv
    tr, bc = load_yaml("configs/train.yaml"), load_yaml("configs/bc.yaml")
    dr_cfg = tr["conditions"][cond]
    task_cfg = (tr.get("task_overrides") or {}).get(cond, tr.get("task_config", "configs/task.yaml"))
    task_kp = load_yaml(task_cfg)["model"].get("actuator_kp_scale", 1.0)
    ref = json.loads((PROJECT_ROOT / f"data/demos/{cond}_ik_success_pipe.json").read_text())
    noise, seed = ref["exec_noise_std"], ref["seed"]
    env = make_env(dr_cfg, task_cfg, True)
    kp_xml = xml_kp(env)
    sp = ScriptedPickPlace(env)
    rng = np.random.default_rng(seed)
    rows, n_ok, k = [], 0, 0
    # 1) 시연 수집 재현 (collect_demos_cond.py와 같은 루프)
    while n_ok < ref["successes"] and k < 20000:
        obs, _ = env.reset(seed=seed + k)
        sp.reset()
        g0, b0 = gain_ratio(env, kp_xml)
        n = 0
        while True:
            a = sp.teacher()
            a_exec = np.clip(a + rng.normal(0, noise, a.shape), -1, 1) if noise > 0 else a
            obs, r, te, tr_, info = env.step(a_exec)
            n += 1
            if te or tr_:
                break
        g1, b1 = gain_ratio(env, kp_xml)
        ok = bool(info["is_success"])
        n_ok += ok
        rows.append({"phase": "demo", "k": k, "kp_scale": env.params.kp_scale, "success": ok, "steps": n,
                     "gain_reset_over_xml": float(g0.mean()), "gain_end_over_xml": float(g1.mean()),
                     "gain_joint_spread": float(np.ptp(g0)), "bias_reset_over_xml": float(b0.mean()),
                     "expected_over_xml": task_kp * env.params.kp_scale})
        k += 1
        if k % 500 == 0:
            print(f"[{cond}] demo attempts={k} successes={n_ok}", flush=True)
    # 2) BC 검증 롤아웃 환경 (train_bc.py: make_env(dr_cfg, task_cfg, True), 시드 20000+k)
    venv = make_env(dr_cfg, task_cfg, True)
    for j in range(100):
        venv.reset(seed=20000 + j)
        g0, _ = gain_ratio(venv, kp_xml)
        rows.append({"phase": "val_rollout", "k": j, "kp_scale": venv.params.kp_scale, "success": np.nan, "steps": np.nan,
                     "gain_reset_over_xml": float(g0.mean()), "gain_end_over_xml": np.nan, "gain_joint_spread": float(np.ptp(g0)),
                     "bias_reset_over_xml": np.nan, "expected_over_xml": task_kp * venv.params.kp_scale})
    # 3) kp 점검 환경 (고정 kp, scripts/eval_obs_pipeline.py --dr 상수 kp)
    for v in (0.67, 1.0):
        p = OUT / f"_kpconst_{v}.yaml"
        p.write_text(f"name: kpconst\nparams:\n  kp_scale: {{type: constant, value: {v}, unit: scale}}\n")
        e = RealObsEnv(str(p), task_config="configs/task.yaml", delay=True, occlusion=True, fkhold=True)
        e.reset(seed=0)
        g0, _ = gain_ratio(e, kp_xml)
        rows.append({"phase": f"kpcheck_{v}", "k": 0, "kp_scale": e.params.kp_scale, "success": np.nan, "steps": np.nan,
                     "gain_reset_over_xml": float(g0.mean()), "gain_end_over_xml": np.nan, "gain_joint_spread": float(np.ptp(g0)),
                     "bias_reset_over_xml": np.nan, "expected_over_xml": load_yaml("configs/task.yaml")["model"]["actuator_kp_scale"] * v})
        p.unlink()
    d = pd.DataFrame(rows)
    d.to_csv(OUT / f"{cond}_episodes.csv", index=False)
    print(json.dumps({"cond": cond, "attempts": k, "successes": n_ok, "ref_attempts": ref["attempts"], "ref_successes": ref["successes"],
                      "task_kp_scale": task_kp}))


def summarize():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    L = ["# kp DR 진단: 시연 수집과 학습 검증 롤아웃에서 실제로 쓰인 kp", "",
         "실제 게인 = MuJoCo 모델의 actuator_gainprm / XML 원래 게인. 기대값 = task.yaml actuator_kp_scale x DR kp_scale.",
         "비율(실제/기대)이 1이면 kp가 한 번만 곱해진 것 (이중 곱이면 0.03배 등으로 크게 어긋남).", ""]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, cond in zip(axes, ["C1", "C2prov"]):
        f = OUT / f"{cond}_episodes.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        dm, dv = d[d.phase == "demo"], d[d.phase == "val_rollout"]
        ref = json.loads((PROJECT_ROOT / f"data/demos/{cond}_ik_success_pipe.json").read_text())
        rat0 = dm.gain_reset_over_xml / dm.expected_over_xml
        rat1 = dm.gain_end_over_xml / dm.expected_over_xml
        L += [f"## {cond}", "",
              f"- 재현: 시도 {len(dm)} / 성공 {int(dm.success.sum())} (원래 수집 로그: 시도 {ref['attempts']} / 성공 {ref['successes']})"
              f" -> {'같음' if (len(dm), int(dm.success.sum())) == (ref['attempts'], ref['successes']) else '다름'}",
              f"- 시연 kp_scale: 최소 {dm.kp_scale.min():.3f}, 최대 {dm.kp_scale.max():.3f}, 평균 {dm.kp_scale.mean():.3f}",
              f"- 실제/기대 게인 비율: reset 직후 {rat0.min():.4f}~{rat0.max():.4f}, 에피소드 끝 {rat1.min():.4f}~{rat1.max():.4f}, "
              f"관절 사이 차이 최대 {dm.gain_joint_spread.max():.2e} (XML 게인 배율), bias/gain 일치 {np.allclose(dm.bias_reset_over_xml, dm.gain_reset_over_xml)}",
              f"- 검증 롤아웃 100회 kp_scale: 최소 {dv.kp_scale.min():.3f}, 최대 {dv.kp_scale.max():.3f}, 실제/기대 {(dv.gain_reset_over_xml / dv.expected_over_xml).min():.4f}~{(dv.gain_reset_over_xml / dv.expected_over_xml).max():.4f}"]
        for ph in ("kpcheck_0.67", "kpcheck_1.0"):
            r = d[d.phase == ph]
            if len(r):
                r = r.iloc[0]
                L.append(f"- kp 점검 환경 {ph.split('_')[1]}: 실제 게인/XML {r.gain_reset_over_xml:.4f} (기대 {r.expected_over_xml:.4f})")
        L += ["", "| kp 구간 | 시도 | 교사 성공 | 교사 성공률 | 시연 수 (성공 에피소드) | 시연 비중 | 검증 롤아웃 수 |", "|---|---|---|---|---|---|---|"]
        b = BINS[cond]
        for lo, hi in zip(b[:-1], b[1:]):
            g = dm[(dm.kp_scale >= lo) & (dm.kp_scale < hi)]
            v = dv[(dv.kp_scale >= lo) & (dv.kp_scale < hi)]
            s = int(g.success.sum())
            L.append(f"| {lo:.2f}~{min(hi, b[-1] - 1e-4):.2f} | {len(g)} | {s} | {s / max(len(g), 1):.3f} | {s} | {s / max(dm.success.sum(), 1):.3f} | {len(v)} |")
        L.append("")
        ax.hist(dm.kp_scale, bins=20, alpha=0.5, label="demo attempts")
        ax.hist(dm[dm.success].kp_scale, bins=20, alpha=0.5, label="demo successes (used)")
        ax.hist(dv.kp_scale, bins=20, histtype="step", color="k", label="val rollouts x10", weights=np.full(len(dv), 10))
        ax.set_title(f"{cond}: sampled kp_scale", fontsize=9)
        ax.set_xlabel("kp_scale (x task.yaml kp)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "kp_hist.png", dpi=130)
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    summarize() if a.summarize else run(a.cond)


if __name__ == "__main__":
    main()
