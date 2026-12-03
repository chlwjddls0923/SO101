"""임시 C2 (실측 전): 이미 측정한 값만으로 configs/dr/c2_provisional.yaml을 만든다. 로봇 구동 없음.

- joint_offset : 정합 실행 로그(results/replay/*_real.npz: 25/50/100% 속도, 상자 쥠 50%)에서 명령이 멈춘 구간의
                 '실제 - 명령' 각도 오차. 정합 시뮬(kp x0.03, 마찰 x5; 상자 쥠은 + 72.5 g)이 같은 명령에서 이미 만드는
                 정지 오차를 빼고, 남은 오차의 RMS(구간 전체)를 관절별 정규분포 표준편차로 쓴다 (평균 0).
                 빼지 않은 원래 오차도 함께 기록한다.
- obs_noise    : 상자 윗면 검출 정지 흔들림 (results/topface_jitter.json의 'still_tiles_grid_median5' = 현재 설정과 같은 5프레임 중앙값)
- obs_bias     : 미측정 -> 0 (constant)
- object_pos_error : 미측정 -> C1 그대로
- kp_scale     : 정합 실측 (빈손 x0.03, 상자 x0.02 -> x0.67~1.0, results/alignment.md 보완)
- control_delay: 정합 맞춤에서 kp x0.03일 때 지연 0~33 ms가 구분되지 않음 (results/alignment.md 최종 맞춤) -> 균등 0~33 ms
- 필터 지연 66 ms(results/detection_delay.json)는 DR 지연에 넣지 않고 v3 관측 방식(RealObsEnv, 2스텝 지연)으로 들어간다
- friction_scale: 미측정 -> C1 그대로
예: python scripts/build_c2_provisional.py
출력: configs/dr/c2_provisional.yaml, results/c2_provisional_joint_offset.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import yaml

from envs.common import PROJECT_ROOT, load_yaml
from replay_compare import run_sim

LOGS = ["sine_seq_0.25", "sine_all_0.25", "sine_large_0.25", "pickplace_0.25",
        "sine_seq_0.50", "sine_all_0.50", "sine_large_0.50", "pickplace_0.50",
        "sine_all_1.00", "sine_large_1.00", "pickplace_high_1.00", "sine_large_hold_0.50"]
STILL_STEPS = 6       # 관절 명령이 이만큼(0.2 s) 이상 그대로면 그 관절의 정지 구간 (관절마다 따로 판정)
SETTLE_STEPS = 3      # 정지 구간의 마지막 이 스텝들의 평균을 정지 오차로
PAYLOAD_KG = 0.0725   # configs/task.yaml cube.mass


def still_segments(cj):
    """한 관절 명령에서 정지 구간 [(시작, 끝)]."""
    moving = np.abs(np.diff(cj)) > np.deg2rad(0.05)
    segs, start = [], None
    for k, mv in enumerate(np.r_[moving, True]):
        if not mv and start is None:
            start = k + 1
        elif mv and start is not None:
            if k + 1 - start >= STILL_STEPS:
                segs.append((start, k + 1))
            start = None
    return segs


def joint_offsets():
    per_log = {}
    raw_all, res_all = [[] for _ in range(6)], [[] for _ in range(6)]
    for name in LOGS:
        d = np.load(PROJECT_ROOT / f"results/replay/{name}_real.npz")
        c, m = d["cmds"], d["meas"]
        hold = "hold" in name
        s = run_sim(c, kp_scale=0.03, fric_scale=5.0, payload_kg=PAYLOAD_KG if hold else 0.0)
        info = {"segments_per_joint": [], "raw_mean_deg": [], "resid_mean_deg": []}
        for j in range(6):
            segs = [] if (hold and j == 5) else still_segments(c[:, j])   # 상자 쥠: 그리퍼는 상자에 막혀 제외
            raw = [np.rad2deg(m[b - SETTLE_STEPS:b, j] - c[b - SETTLE_STEPS:b, j]).mean() for a, b in segs]
            res = [np.rad2deg(m[b - SETTLE_STEPS:b, j] - s[b - SETTLE_STEPS:b, j]).mean() for a, b in segs]
            raw_all[j] += raw
            res_all[j] += res
            info["segments_per_joint"].append(len(segs))
            info["raw_mean_deg"].append(round(float(np.mean(raw)), 3) if raw else None)
            info["resid_mean_deg"].append(round(float(np.mean(res)), 3) if res else None)
        per_log[name] = info
        print(f"{name:22s} 관절별 정지 구간 {info['segments_per_joint']}  실제-명령 평균 {info['raw_mean_deg']}"
              f"  실제-정합시뮬 평균 {info['resid_mean_deg']}", flush=True)
    f = lambda L, fn: [round(float(fn(np.array(x))), 3) if x else None for x in L]
    rms = lambda x: np.sqrt((x ** 2).mean())
    return {"per_log": per_log, "n_segments_per_joint": [len(x) for x in raw_all],
            "raw_rms_deg": f(raw_all, rms), "raw_mean_deg": f(raw_all, np.mean), "raw_std_deg": f(raw_all, np.std),
            "resid_rms_deg": f(res_all, rms), "resid_mean_deg": f(res_all, np.mean), "resid_std_deg": f(res_all, np.std),
            "still_steps": STILL_STEPS, "settle_steps": SETTLE_STEPS,
            "method": "관절마다 명령이 6스텝 이상 멈춘 구간의 마지막 3스텝 평균 오차. resid = 실제 - 정합 시뮬(같은 명령 재생)"}


def main():
    jo = joint_offsets()
    (PROJECT_ROOT / "results/c2_provisional_joint_offset.json").write_text(json.dumps(jo, indent=2, ensure_ascii=False))
    jit = {r["label"]: r for r in json.loads((PROJECT_ROOT / "results/topface_jitter.json").read_text())}["still_tiles_grid_median5"]
    c1 = load_yaml("configs/dr/c1_guess.yaml")["params"]
    std = np.array([v if v is not None else 0.0 for v in jo["resid_rms_deg"]])
    std[5] = 0.0   # 그리퍼: 오프셋은 파지 판정(닫힘 정도)에 영향이 작고 상자 쥠 로그에서 측정 불가 -> 0
    na = lambda ms, sd, u: {"per_axis": [{"type": "normal", "mean": float(a), "std": float(max(b, 1e-6)), "unit": u} for a, b in zip(ms, sd)]}
    params = {
        "joint_offset": na([0] * 6, std, "deg"),
        "obs_noise": na([0, 0, 0], [jit["std_x_mm"], jit["std_y_mm"], 0.0], "mm"),
        "obs_bias": {"type": "constant", "value": 0.0, "unit": "mm"},
        "object_pos_error": c1["object_pos_error"],
        "friction_scale": c1["friction_scale"],
        "control_delay": {"type": "uniform", "low": 0.0, "high": 33.0, "unit": "ms"},
        "kp_scale": {"type": "uniform", "low": 0.67, "high": 1.0, "unit": "scale"},
    }
    header = (
        "# C2 임시값 (scripts/build_c2_provisional.py로 생성, 직접 고치지 말 것). 실측(C2 최종: configs/dr/c2_measured.yaml) 전 학습용\n"
        "# 기준 동역학 = 정합 값 configs/task.yaml (kp x0.03, 관절 마찰 x5). 학습은 v3 관측 방식(지연 2스텝 + 가림 + 쥔 뒤 파지점)\n"
        "#\n"
        f"# joint_offset [측정, 대리값]: 정합 실행 로그 {len(LOGS)}개(results/replay/*_real.npz, 25/50/100%, 상자 쥠 50%)의 정지 구간\n"
        f"#   관절별 {jo['n_segments_per_joint'][:5]}개에서 '실제 - 정합 시뮬' 정지 오차의 RMS {np.round(jo['resid_rms_deg'][:5], 2).tolist()} deg (pan~roll).\n"
        f"#   빼기 전 '실제 - 명령' RMS {np.round(jo['raw_rms_deg'][:5], 2).tolist()} deg. 정합 시뮬이 중력 처짐을 이미 만들므로 남은 부분만 넣음.\n"
        "#   한계: 엔코더 0점 오차가 아니라 서보 정지 오차(데드밴드/마찰)의 대리값. 그리퍼는 0. 상세 results/c2_provisional_joint_offset.json\n"
        f"# obs_noise [측정]: 윗면 검출 정지 흔들림, 5프레임 중앙값 (results/topface_jitter.json still_tiles_grid_median5, {jit['date']})\n"
        f"#   x {jit['std_x_mm']:.2f} mm, y {jit['std_y_mm']:.2f} mm, z 0 (검출이 윗면 높이를 고정값으로 냄). 카메라 픽셀을 고정 깊이로 환산한 값\n"
        "# obs_bias [미측정]: 0. 외부 보정 확인(calib_place.py --check)과 measure_detection.py 후 c2_measured에서 채움\n"
        "# object_pos_error [미측정]: C1과 같음 (+-2 cm 균등)\n"
        "# friction_scale [미측정]: C1과 같음\n"
        "# control_delay [측정]: 정합 맞춤에서 kp x0.03일 때 지연 0~33 ms가 구분되지 않음 (results/alignment.md 최종 맞춤) -> 균등 0~33 ms\n"
        "#   카메라 필터 지연 66 ms(results/detection_delay.json)는 여기 넣지 않고 v3 관측 방식의 2스텝 검출 지연으로 들어감\n"
        "# kp_scale [측정]: 정합 실측 빈손 x0.03 ~ 상자 쥠 x0.02 -> 정합 값 대비 x0.67~1.0 (results/alignment.md 보완)\n"
    )
    out = PROJECT_ROOT / "configs/dr/c2_provisional.yaml"
    out.write_text(header + yaml.safe_dump({"name": "C2prov", "params": params}, sort_keys=False, allow_unicode=True))
    print(out.read_text())


if __name__ == "__main__":
    main()
