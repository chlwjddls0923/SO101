"""카메라-로봇 외부 보정: 테이블 기준 마커(id 0, 로봇 좌표 configs/aruco.yaml ref_marker)로 T_robot_cam 계산. 로봇 구동 없음.
예: python scripts/calib_extrinsics.py --frames 60 [--surface-z 0.006]   # 아이패드에 띄운 경우 화면 높이(m)
출력: configs/camera/extrinsics.yaml
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import yaml

from envs.common import PROJECT_ROOT
from envs.perception import CubeDetector, ref_marker_to_robot


def mean_rotation(Rs):
    U, _, Vt = np.linalg.svd(np.mean(Rs, axis=0))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--surface-z", type=float, default=0.0, help="기준 마커 면의 테이블 위 높이 (종이 0, 아이패드 약 0.006)")
    args = ap.parse_args()
    det = CubeDetector()
    cfg = det.cfg
    cfg["ref_marker"]["surface_z_m"] = args.surface_z
    rid = cfg["ref_marker"]["id"]
    Ts = []
    for _ in range(args.frames):
        img = det.grab()
        if img is None:
            continue
        p = det.marker_poses(img)
        if rid in p:
            Ts.append(p[rid])
        time.sleep(0.02)
    det.close()
    if len(Ts) < 10:
        print(f"기준 마커 검출 {len(Ts)}/{args.frames}프레임. 마커가 카메라에 잘 보이는지 확인해 주세요.")
        sys.exit(1)
    Ts = np.array(Ts)
    T_cam_ref = np.eye(4)
    T_cam_ref[:3, :3] = mean_rotation(Ts[:, :3, :3])
    T_cam_ref[:3, 3] = Ts[:, :3, 3].mean(0)
    T_robot_ref = ref_marker_to_robot(cfg)
    T_robot_cam = T_robot_ref @ np.linalg.inv(T_cam_ref)
    jitter_mm = (Ts[:, :3, 3].std(0) * 1000).round(3).tolist()
    cam_pos = T_robot_cam[:3, 3]
    out = {"T_robot_cam": T_robot_cam.round(6).tolist(), "frames_used": len(Ts), "frames_total": args.frames,
           "ref_marker_cam_jitter_mm": jitter_mm, "ref_marker_distance_m": float(np.linalg.norm(T_cam_ref[:3, 3])),
           "camera_position_robot_m": cam_pos.round(4).tolist(), "surface_z_m": args.surface_z,
           "date": time.strftime("%Y-%m-%d %H:%M")}
    p = PROJECT_ROOT / "configs/camera/extrinsics.yaml"
    p.write_text(yaml.safe_dump(out, sort_keys=False, allow_unicode=True))
    print(f"검출 {len(Ts)}/{args.frames}, 기준 마커 거리 {out['ref_marker_distance_m']:.3f} m, 흔들림 {jitter_mm} mm")
    print(f"카메라 위치(로봇 좌표) {cam_pos.round(3).tolist()} m -> {p}")


if __name__ == "__main__":
    main()
