"""ArUco 검출 안정성 측정 (카메라만 사용, 로봇 구동 없음).

N 프레임 동안 마커를 검출해 마커별 검출률과 위치 흔들림을 잰다.
- 렌즈 보정 파일(configs/aruco.yaml camera.intrinsics_file)이 있으면 카메라 좌표 3D 위치의 흔들림(mm),
  기준 마커가 보이면 로봇 좌표로 변환한 큐브 위치(평균, 흔들림)도 출력한다.
- 보정 파일이 없으면 마커 한 변의 픽셀 길이로 mm/px를 근사해 중심 흔들림을 mm로 환산한다(근사값임을 표시).
예: python scripts/aruco_check.py --camera 0 --frames 300 [--save results/aruco_check_cam0.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import yaml

from envs.common import PROJECT_ROOT, load_yaml


def marker_obj_points(size):
    h = size / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)  # OpenCV 마커 코너 순서


def ref_to_robot(cfg):
    """기준 마커 좌표계 -> 로봇 좌표계 (마커 +y(위쪽) = 로봇 +x, 마커 +x(오른쪽) = 로봇 -y)."""
    R = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)
    c = cfg["ref_marker"]["center_xy_m"]
    return R, np.array([c[0], c[1], 0.0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--save", default=None)
    ap.add_argument("--cube-size", type=float, default=None, help="화면에 띄운 큐브 마커처럼 크기가 다를 때 실측 한 변(m)")
    ap.add_argument("--true-xy", type=float, nargs=2, default=None, help="큐브 마커를 둔 실제 로봇 좌표(m). 주면 평균 편향 계산")
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    cfg = load_yaml("configs/aruco.yaml")
    cam_i = cfg["camera"]["index"] if args.camera is None else args.camera
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["dictionary"]))
    det = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
    sizes = {cfg["cube_marker"]["id"]: args.cube_size or cfg["cube_marker"]["size_m"], cfg["ref_marker"]["id"]: cfg["ref_marker"]["size_m"]}
    K = dist = None
    ip = PROJECT_ROOT / cfg["camera"]["intrinsics_file"]
    if ip.exists():
        ic = yaml.safe_load(ip.read_text())
        K, dist = np.array(ic["K"], float), np.array(ic["dist"], float)

    cap = cv2.VideoCapture(cam_i)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["camera"]["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["camera"]["height"])
    for _ in range(10):
        cap.read()
    rec = {i: {"px": [], "side_px": [], "cam": []} for i in sizes}
    cube_robot = []
    got, t0 = 0, time.time()
    for _ in range(args.frames):
        ok, img = cap.read()
        if not ok:
            continue
        got += 1
        corners, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        if ids is None:
            continue
        poses = {}
        for c, i in zip(corners, ids.flatten()):
            if i not in rec:
                continue
            c = c.reshape(4, 2)
            rec[i]["px"].append(c.mean(0))
            rec[i]["side_px"].append(np.mean([np.linalg.norm(c[k] - c[(k + 1) % 4]) for k in range(4)]))
            if K is not None:
                ok2, rv, tv = cv2.solvePnP(marker_obj_points(sizes[i]), c, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if ok2:
                    rec[i]["cam"].append(tv.ravel())
                    poses[i] = (cv2.Rodrigues(rv)[0], tv.ravel())
        ci, ri = cfg["cube_marker"]["id"], cfg["ref_marker"]["id"]
        if ci in poses and ri in poses:
            Rr, tr = poses[ri]
            p_ref = Rr.T @ (poses[ci][1] - tr)                     # 큐브 마커 중심, 기준 마커 좌표계
            R, o = ref_to_robot(cfg)
            p = R @ p_ref + o
            p[2] -= cfg["cube_center_below_top_m"]                  # 윗면 -> 큐브 중심
            cube_robot.append(p)
    dt = time.time() - t0
    cap.release()
    out = {"camera": cam_i, "frames_read": got, "fps": round(got / dt, 1), "intrinsics": K is not None, "markers": {}}
    for i, r in rec.items():
        n = len(r["px"])
        m = {"detect_rate": round(n / max(got, 1), 3)}
        if n:
            px = np.array(r["px"])
            side = float(np.mean(r["side_px"]))
            mm_per_px = sizes[i] * 1000 / side
            m.update(side_px=round(side, 1), center_std_px=np.round(px.std(0), 3).tolist(),
                     center_std_mm_approx=np.round(px.std(0) * mm_per_px, 3).tolist(),
                     center_p2p_mm_approx=np.round((px.max(0) - px.min(0)) * mm_per_px, 3).tolist())
            if r["cam"]:
                cam = np.array(r["cam"]) * 1000
                m.update(cam_xyz_std_mm=np.round(cam.std(0), 3).tolist(), cam_dist_mm=round(float(np.linalg.norm(cam.mean(0))), 1))
        out["markers"][str(i)] = m
    if cube_robot:
        cr = np.array(cube_robot) * 1000
        out["cube_in_robot_mm"] = {"n": len(cr), "mean": np.round(cr.mean(0), 1).tolist(),
                                   "frame_jitter_std": np.round(cr.std(0), 2).tolist(),     # 프레임 간 흔들림 (매 스텝 독립 성분)
                                   "p2p": np.round(cr.max(0) - cr.min(0), 2).tolist()}
        if args.true_xy:
            b = cr.mean(0)[:2] - np.array(args.true_xy) * 1000
            out["cube_in_robot_mm"]["bias_xy"] = np.round(b, 1).tolist()                     # 평균 편향 (고정 성분)
    out["note"] = args.note
    print(json.dumps(out, indent=2, ensure_ascii=False))
    if args.save:
        Path(args.save).write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
