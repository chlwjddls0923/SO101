"""ChArUco 보드로 카메라 렌즈(내부) 보정. 로봇 구동 없음.
보드를 카메라 앞에서 여러 각도/거리로 천천히 움직이는 동안 일정 간격으로 프레임을 모은다.
예: python scripts/calib_camera.py --camera 0 --seconds 40
출력: configs/camera/intrinsics.yaml (K, dist, 재투영 오차, 사용 프레임 수)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import yaml

from envs.common import PROJECT_ROOT, load_yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--seconds", type=float, default=40)
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--square-m", type=float, default=None,
                    help="화면에 띄운 보드처럼 칸 크기가 인쇄본과 다를 때 실측 칸 한 변(m). 마커 크기는 같은 비율로 맞춘다")
    args = ap.parse_args()
    cfg = load_yaml("configs/aruco.yaml")
    ch = dict(cfg["charuco"])
    if args.square_m:
        ch["marker_m"] = ch["marker_m"] * args.square_m / ch["square_m"]
        ch["square_m"] = args.square_m
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["dictionary"]))
    ids = np.arange(ch["first_id"], ch["first_id"] + (ch["squares_x"] * ch["squares_y"]) // 2)
    board = cv2.aruco.CharucoBoard((ch["squares_x"], ch["squares_y"]), ch["square_m"], ch["marker_m"], d, ids=ids)
    cdet = cv2.aruco.CharucoDetector(board)
    cam_i = cfg["camera"]["index"] if args.camera is None else args.camera
    cap = cv2.VideoCapture(cam_i)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["camera"]["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["camera"]["height"])
    objp, imgp, size = [], [], None
    t_end, t_next = time.time() + args.seconds, 0.0
    print(f"{args.seconds:.0f}초 동안 보드를 여러 각도로 천천히 움직여 주세요...", flush=True)
    while time.time() < t_end:
        ok, img = cap.read()
        if not ok or time.time() < t_next:
            continue
        t_next = time.time() + args.interval
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        cc, cid, _, _ = cdet.detectBoard(gray)
        if cid is not None and len(cid) >= 8:
            o, i = board.matchImagePoints(cc, cid)
            objp.append(o)
            imgp.append(i)
            print(f"  frame {len(objp)}: corners {len(cid)}", flush=True)
    cap.release()
    if len(objp) < 10:
        print(f"사용 가능한 프레임이 {len(objp)}개뿐입니다(10개 이상 필요). 보드가 잘 보이게 다시 시도해 주세요.")
        sys.exit(1)
    rms, K, dist, _, _ = cv2.calibrateCamera(objp, imgp, size, None, None)
    out = PROJECT_ROOT / cfg["camera"]["intrinsics_file"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump({"camera_index": cam_i, "image_size": list(size), "K": K.tolist(),
                                   "dist": dist.ravel().tolist(), "rms_reproj_px": float(rms),
                                   "frames_used": len(objp), "square_m": ch["square_m"], "date": time.strftime("%Y-%m-%d")}))
    print(f"rms reprojection error {rms:.3f} px, frames {len(objp)} -> {out}")


if __name__ == "__main__":
    main()
