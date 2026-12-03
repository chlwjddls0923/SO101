"""윗면 무늬 검출 실시간 화면 + 정지 흔들림 측정 (로봇 구동 없음).

화면: 검출된 윗면 윤곽(초록), yaw 방향 화살표(빨강, A->B), 매칭 수/인라이어 수, 최근 60프레임 흔들림
키: m = 90프레임 측정(results/topface_jitter.json에 추가), q = 종료
외부 보정이 있으면 로봇 좌표(평면 교점) mm/deg, 없으면 이미지 중심 px을 카메라 거리로 환산한 mm
예: python scripts/topface_check.py            # 화면
    python scripts/topface_check.py --headless --label still   # 화면 없이 90프레임 측정만
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from envs.common import PROJECT_ROOT
from envs.perception import CubeDetector
from envs.topface import TopFaceDetector


def ref_depth(det: CubeDetector) -> float:
    if not hasattr(det, "_ref_z"):
        ok, rv, tv = cv2.solvePnP(det.tf.obj, det.tf.ref_corners, det.K, det.dist, flags=cv2.SOLVEPNP_IPPE)
        det._ref_z = float(tv.ravel()[2])
    return det._ref_z


def measure_one(det: CubeDetector, img):
    r = det.tf.detect(img)
    if r.corners_px is None:
        return r, None
    if det.T_robot_cam is not None:
        xyz, yaw = det.topface_on_table(r.corners_px)
        return r, (xyz[0] * 1000, xyz[1] * 1000, np.degrees(yaw))
    c = det.quad_center(r.corners_px)
    z = ref_depth(det)   # 고정 깊이 (프레임마다 PnP 깊이를 쓰면 그 흔들림이 섞임)
    d = r.corners_px[1] - r.corners_px[0]
    return r, (c[0] * z / det.K[0, 0] * 1000, c[1] * z / det.K[1, 1] * 1000, np.degrees(np.arctan2(d[1], d[0])))


def filtered(vals, k=5):
    V = np.array(vals)
    return [np.median(V[max(0, i - k + 1):i + 1], 0) for i in range(len(V))]


def stats(vals):
    V = np.array(vals)
    yaw = np.degrees(np.unwrap(np.radians(V[:, 2])))
    return {"n": len(V), "std_x_mm": float(V[:, 0].std()), "std_y_mm": float(V[:, 1].std()), "std_yaw_deg": float(yaw.std())}


def run_measure(det, frames, label):
    vals, inl, miss = [], [], 0
    for _ in range(frames):
        img = det.grab()
        r, v = measure_one(det, img) if img is not None else (None, None)
        if v is None:
            miss += 1
            continue
        vals.append(v); inl.append(r.n_inliers)
    out = {"label": label, "frames": frames, "detected": frames - miss, "inliers_median": float(np.median(inl)) if inl else 0,
           "frame": "robot (plane)" if det.T_robot_cam is not None else "camera (px -> mm at depth)",
           **(stats(vals) if len(vals) > 1 else {}),
           "median5": stats(filtered(vals)) if len(vals) > 5 else None,
           "max_dev_mm": float(np.max(np.linalg.norm(np.array(vals)[:, :2] - np.median(np.array(vals)[:, :2], 0), axis=1))) if vals else None,
           "date": time.strftime("%Y-%m-%d %H:%M")}
    p = PROJECT_ROOT / "results/topface_jitter.json"
    allr = json.loads(p.read_text()) if p.exists() else []
    allr.append(out)
    p.write_text(json.dumps(allr, indent=2, ensure_ascii=False))
    print(json.dumps(out, ensure_ascii=False), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--label", default="still")
    args = ap.parse_args()
    det = CubeDetector()
    if det.tf is None:
        raise SystemExit("configs/aruco.yaml detector가 topface가 아닙니다")
    if args.headless:
        run_measure(det, args.frames, args.label)
        det.close()
        return
    hist = deque(maxlen=60)
    while True:
        img = det.grab()
        if img is None:
            continue
        r, v = measure_one(det, img)
        if v is not None:
            hist.append(v)
            TopFaceDetector.draw(img, r)
        txt = f"matches {r.n_matches} inliers {r.n_inliers}"
        if v is not None:
            txt += f" | x {v[0]:.1f} y {v[1]:.1f} mm yaw {v[2]:+.1f} deg"
        if len(hist) > 5:
            s = stats(list(hist))
            txt += f" | std {s['std_x_mm']:.2f}/{s['std_y_mm']:.2f} mm {s['std_yaw_deg']:.2f} deg"
        cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(img, txt if v is not None else "no detection", (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 0) if v is not None else (0, 0, 255), 2)
        cv2.imshow("topface_check (m: measure 90 frames, q: quit)", img)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("m"):
            print("측정 중 (90프레임, 약 3초)...", flush=True)
            run_measure(det, args.frames, args.label)
            print("저장: results/topface_jitter.json", flush=True)
    det.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
