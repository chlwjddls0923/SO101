"""실물 검출 지연 측정 (로봇 구동 없음): 카메라 프레임 간격, 프레임당 검출 시간, 5프레임 중앙값 필터의 계단 응답 지연.

필터 지연: 정지한 상자 영상을 k번째 프레임부터 shift_px만큼 평행이동(작은 이동, 1 cm 미만이라 이력 유지)해서
검출 출력이 이동량의 50% / 90%에 도달하기까지 걸린 프레임 수 x 프레임 간격.
외부 보정이 없으면 detect()가 로봇 좌표를 못 내므로, 같은 필터를 이미지 중심 px에 적용해 잰다 (필터 규칙은 perception.py와 같음).
출력: results/detection_delay.json
예: python scripts/measure_filter_delay.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from envs.common import PROJECT_ROOT
from envs.perception import CubeDetector
from envs.real_robot import busy_processes


def main(n=120, step_at=40, shift_px=4):
    det = CubeDetector()
    k_med = det.cfg["topface"].get("median_frames", 5)
    ts, frames = [], []
    for _ in range(n):
        frames.append(det.grab())
        ts.append(time.perf_counter())
    det.close()
    dt_cam = np.diff(ts) * 1000
    proc, raw = [], []
    for i, f in enumerate(frames):
        g = f if i < step_at else np.roll(f, shift_px, axis=1)
        t0 = time.perf_counter()
        r = det.tf.detect(g)
        proc.append((time.perf_counter() - t0) * 1000)
        raw.append(det.quad_center(r.corners_px)[0] if r.corners_px is not None else np.nan)
    raw = np.array(raw)
    med = np.array([np.nanmedian(raw[max(0, i - k_med + 1):i + 1]) for i in range(len(raw))])
    base, after = np.nanmedian(raw[:step_at]), np.nanmedian(raw[step_at + k_med:])
    frac = (med - base) / (after - base)
    fr = (raw - base) / (after - base)

    def first(x, th):
        idx = np.flatnonzero(x[step_at:] >= th)
        return int(idx[0]) if len(idx) else None

    frame_ms = float(np.median(dt_cam))
    out = {"camera_frame_interval_ms": {"median": round(frame_ms, 1), "mean": round(float(dt_cam.mean()), 1), "max": round(float(dt_cam.max()), 1)},
           "detect_ms_per_frame": {"median": round(float(np.median(proc)), 1), "max": round(float(np.max(proc)), 1)},
           "median_frames": k_med, "step_px": shift_px, "measured_step_px": round(float(after - base), 2),
           "raw_frames_to_50pct": first(fr, 0.5), "filtered_frames_to_50pct": first(frac, 0.5), "filtered_frames_to_90pct": first(frac, 0.9),
           "busy_processes": len(busy_processes()), "date": time.strftime("%Y-%m-%d %H:%M")}
    f50 = out["filtered_frames_to_50pct"]
    out["filter_added_delay_ms"] = round(f50 * frame_ms, 1) if f50 is not None else None
    out["note"] = ("필터 추가 지연 = (필터 출력 50% 도달 프레임 - 원시 출력 50% 도달 프레임) x 프레임 간격. 카메라 노출/전송 지연(촬영 -> 프레임 수신)은 "
                   "동기 장치가 없어 측정하지 못함. 상자가 정지해 있을 때(파지 전)는 지연이 관측에 영향 없음, 파지 중에는 파지점(순기구학)을 쓴다.")
    if out["raw_frames_to_50pct"] is not None and f50 is not None:
        out["filter_added_delay_ms"] = round((f50 - out["raw_frames_to_50pct"]) * frame_ms, 1)
    p = PROJECT_ROOT / "results/detection_delay.json"
    allr = json.loads(p.read_text()) if p.exists() else []
    allr.append(out)
    p.write_text(json.dumps(allr, indent=2, ensure_ascii=False))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
