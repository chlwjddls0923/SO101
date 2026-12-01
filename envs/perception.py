"""실물 큐브 검출 (ArUco, 상단 고정 카메라). 로봇 좌표(m)로 큐브 중심을 돌려준다.

- 외부 보정 T_robot_cam: configs/camera/extrinsics.yaml (scripts/calib_handeye.py로 생성: 로봇이 상자를 쥐고 여러 자세)
  한계: 외부 보정이 순기구학 기준이라 관절 오프셋 오차가 카메라 편향에 섞인다 (docs/workspace_layout.md)
- 큐브 마커(윗면) 검출 -> 카메라 좌표 -> 로봇 좌표 -> 윗면 중심에서 cube_center_below_top_m 만큼 아래 = 큐브 중심
- 검출이 끊기면(집게가 윗면을 가림): 그리퍼가 닫혀 있고 마지막 검출이 파지점 근처면 파지점(순기구학)으로 대체,
  아니면 마지막 검출값 유지. 어떤 방식으로 값을 냈는지 source로 기록한다.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np
import yaml

from envs.common import PROJECT_ROOT, load_yaml


def marker_obj_points(size: float) -> np.ndarray:
    h = size / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)


def ref_marker_to_robot(cfg: dict) -> np.ndarray:
    """기준 마커 좌표계 -> 로봇 좌표계 4x4. 인쇄 위쪽(마커 +y) = 로봇 +x, 마커 +x(오른쪽) = 로봇 -y, 마커 법선 = +z."""
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)
    c = cfg["ref_marker"]["center_xy_m"]
    T[:3, 3] = [c[0], c[1], cfg["ref_marker"].get("surface_z_m", 0.0)]
    return T


def pose_to_T(rvec, tvec) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float))[0]
    T[:3, 3] = np.asarray(tvec, float).ravel()
    return T


@dataclass
class Detection:
    xyz: np.ndarray | None      # 큐브 중심, 로봇 좌표 (m)
    yaw: float | None
    source: str                 # "aruco" | "fk_hold" | "last" | "none"
    t: float


class CubeDetector:
    def __init__(self, camera_index: int | None = None, open_camera: bool = True):
        self.cfg = load_yaml("configs/aruco.yaml")
        ic = yaml.safe_load((PROJECT_ROOT / self.cfg["camera"]["intrinsics_file"]).read_text())
        self.K, self.dist = np.array(ic["K"], float), np.array(ic["dist"], float)
        ep = PROJECT_ROOT / "configs/camera/extrinsics.yaml"
        self.T_robot_cam = np.array(yaml.safe_load(ep.read_text())["T_robot_cam"], float) if ep.exists() else None
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.cfg["dictionary"]))
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(d, params)
        self.cap = None
        if open_camera:
            idx = self.cfg["camera"]["index"] if camera_index is None else camera_index
            self.cap = cv2.VideoCapture(idx)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg["camera"]["width"])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg["camera"]["height"])
            for _ in range(10):
                self.cap.read()
        self.last: Detection | None = None

    def grab(self) -> np.ndarray | None:
        ok, img = self.cap.read()
        return img if ok else None

    def marker_poses(self, img: np.ndarray) -> dict[int, np.ndarray]:
        """보이는 마커(큐브, 기준)의 카메라 좌표 4x4 자세."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.det.detectMarkers(gray)
        out = {}
        if ids is None:
            return out
        sizes = {self.cfg["cube_marker"]["id"]: self.cfg["cube_marker"]["size_m"],
                 self.cfg["ref_marker"]["id"]: self.cfg["ref_marker"]["size_m"]}
        for c, i in zip(corners, ids.ravel()):
            if int(i) not in sizes:
                continue
            ok, rv, tv = cv2.solvePnP(marker_obj_points(sizes[int(i)]), c.reshape(4, 2), self.K, self.dist,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok:
                out[int(i)] = pose_to_T(rv, tv)
        return out

    def cube_from_pose(self, T_cam_cube: np.ndarray) -> tuple[np.ndarray, float]:
        T = self.T_robot_cam @ T_cam_cube
        top = T[:3, 3]
        center = top - T[:3, 2] * self.cfg["cube_center_below_top_m"]   # 마커 법선 반대 방향으로 반 변
        up = T[:3, 1]   # 마커 +y(1줄 방향) = 로봇에서 먼 쪽 = 상자 yaw (configs/aruco.yaml up_along)
        return center, float(np.arctan2(up[1], up[0]))

    def detect(self, img: np.ndarray | None = None, grasp_point: np.ndarray | None = None,
               gripper_closed: bool = False, fk_radius: float = 0.03) -> Detection:
        if self.T_robot_cam is None:
            raise RuntimeError("외부 보정(configs/camera/extrinsics.yaml)이 없습니다. scripts/calib_extrinsics.py 먼저")
        img = self.grab() if img is None else img
        t = time.time()
        poses = self.marker_poses(img) if img is not None else {}
        cid = self.cfg["cube_marker"]["id"]
        if cid in poses:
            xyz, yaw = self.cube_from_pose(poses[cid])
            self.last = Detection(xyz, yaw, "aruco", t)
            return self.last
        if (gripper_closed and grasp_point is not None and self.last is not None and self.last.xyz is not None
                and np.linalg.norm(self.last.xyz - grasp_point) < fk_radius):
            self.last = Detection(np.asarray(grasp_point, float).copy(), self.last.yaw, "fk_hold", t)
            return self.last
        if self.last is not None:
            return Detection(self.last.xyz, self.last.yaw, "last", t)
        return Detection(None, None, "none", t)

    def close(self):
        if self.cap is not None:
            self.cap.release()
