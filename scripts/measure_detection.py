"""C2용 검출 흩어짐 + 사람 배치 오차 측정 (로봇 구동 없음, 사용자가 터미널에서 실행).
배치 화면(place_overlay)을 띄운 채 평가 위치 10곳에 상자를 놓고, 초록색이 되면 스페이스 -> 90프레임 검출.
- 흩어짐(jitter): 위치마다 프레임 간 표준편차 -> C2 obs_noise
- 배치 오차: 놓인 위치(검출 평균) - 목표 -> C2 object_pos_error (검출 편향이 섞임, 한계)
- 편향은 여기서 잴 수 없다(배치 화면이 검출 기준). 편향 퍼짐은 핸드-아이 잔차로 추정 (build_c2.py)
키: 스페이스 측정, s 건너뛰기, q 종료
예: python scripts/measure_detection.py
출력: data/c2_measured/detect_frames.csv, detect_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import pandas as pd

from envs.common import PROJECT_ROOT
from envs.perception import CubeDetector
from place_overlay import Overlay

POS_IDX = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--note", default="윗면 인쇄 무늬 (topface ORB)")
    args = ap.parse_args()
    det = CubeDetector()
    ov = Overlay(det.K, det.dist, det.T_robot_cam)
    frames, places = [], []
    for k, idx in enumerate(POS_IDX):
        pid, x, y = ov.positions[idx]
        while True:
            img = det.grab()
            if img is None:
                continue
            d = det.detect(img); det.last = None
            img, ok = ov.draw(img, idx, d.xyz, d.yaw)
            cv2.putText(img, f"[{k + 1}/10] space: measure, s: skip, q: quit", (10, img.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("measure_detection", img)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord(" "), ord("s"), ord("q")):
                break
        if key == ord("q"):
            break
        if key == ord("s"):
            continue
        pts, yaws, miss = [], [], 0
        for _ in range(args.frames):
            img = det.grab()
            dd = det.detect(img); det.last = None
            if dd.source == "camera":
                pts.append(dd.xyz); yaws.append(dd.yaw)
            else:
                miss += 1
        if not pts:
            print(f"  위치 {pid}: 검출 실패")
            continue
        P = np.array(pts)
        for p, yw in zip(P, yaws):
            frames.append({"pos_id": pid, "target_x": x, "target_y": y, "det_x": p[0], "det_y": p[1], "det_z": p[2], "det_yaw": yw})
        place_err = (P.mean(0)[:2] - [x, y]) * 1000
        ym = float(np.angle(np.mean(np.exp(2j * np.array(yaws)))) / 2)   # 180도 단위 원형 평균
        dyaw = float(np.degrees((ym - ov.target_yaw(x, y) + np.pi / 2) % np.pi - np.pi / 2))
        places.append({"pos_id": pid, "detected": len(P), "missed": miss, "jitter_std_mm": (P.std(0) * 1000).round(3).tolist(),
                       "place_err_mm": place_err.round(2).tolist(), "place_err_yaw_deg": round(dyaw, 2),
                       "mean_z_mm": float(P.mean(0)[2] * 1000)})
        print(f"  위치 {pid}: 검출 {len(P)}/{args.frames}, 흩어짐 {np.round(P.std(0) * 1000, 2).tolist()} mm, "
              f"배치 오차 {np.round(place_err, 1).tolist()} mm, {dyaw:+.1f} deg", flush=True)
    det.close()
    cv2.destroyAllWindows()
    if not places:
        return
    J = np.array([p["jitter_std_mm"] for p in places]); E = np.array([p["place_err_mm"] for p in places])
    summary = {"positions": places, "overall": {
        "jitter_pooled_std_mm": np.sqrt((J ** 2).mean(0)).round(3).tolist(),
        "placement_err_mean_mm": E.mean(0).round(2).tolist(), "placement_err_std_mm": E.std(0).round(2).tolist(),
        "placement_yaw_std_deg": float(np.std([p["place_err_yaw_deg"] for p in places])),
        "detect_rate": float(sum(p["detected"] for p in places) / (args.frames * len(places))),
        "box_center_z_mean_mm": float(np.mean([p["mean_z_mm"] for p in places]))},
        "limits": "배치 오차는 검출 기준이라 검출 편향이 섞임. 편향은 이 측정으로 알 수 없음(핸드-아이 잔차로 퍼짐만 추정).",
        "note": args.note, "date": time.strftime("%Y-%m-%d %H:%M")}
    out = PROJECT_ROOT / "data/c2_measured"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(frames).to_csv(out / "detect_frames.csv", index=False)
    (out / "detect_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n요약:", json.dumps(summary["overall"], ensure_ascii=False))


if __name__ == "__main__":
    main()
