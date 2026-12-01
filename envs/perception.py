"""실물 상자 검출 (상단 고정 카메라). 로봇 좌표(m)로 상자 중심을 돌려준다.

- detector: topface (기본) = 윗면 인쇄 무늬 특징점 매칭(envs/topface.py). 윗면 중심 픽셀(사각형 대각선 교점)의 광선과
  테이블 위 윗면 높이 평면(top_height_m)의 교점 = 윗면 중심. yaw = 꼭짓점 A->B 광선 교점의 방향 (짧은 변 = 반지름 방향)
  PnP 깊이는 작은 윗면에서 흔들림이 커서(정지 7 mm) 위치에는 쓰지 않는다. 테이블 위에 놓인 상자에만 정확하다.
- detector: aruco = 윗면 마커 (대체 경로)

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
    source: str                 # "camera" | "fk_hold" | "last" | "none"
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
        self.kind = self.cfg.get("detector", "aruco")
        self.tf = None
        if self.kind == "topface":
            from envs.topface import TopFaceDetector
            tcfg = self.cfg["topface"]
            self.tf = TopFaceDetector(self.K, self.dist, ref_dir=PROJECT_ROOT / tcfg["ref_dir"])
            self.top_h = float(tcfg["top_height_m"])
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

    def pixel_to_plane(self, uv: np.ndarray, z: float) -> np.ndarray:
        """픽셀(Nx2) -> 로봇 좌표 높이 z 평면 위 점(Nx3)."""
        n = cv2.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), self.K, self.dist).reshape(-1, 2)
        d = self.T_robot_cam[:3, :3] @ np.c_[n, np.ones(len(n))].T
        o = self.T_robot_cam[:3, 3]
        s = (z - o[2]) / d[2]
        return (o[:, None] + d * s).T

    @staticmethod
    def quad_center(c: np.ndarray) -> np.ndarray:
        """사각형 대각선 교점 = 평면 윗면 중심의 투영 (원근에서도 정확)."""
        p1, p2, p3, p4 = [np.append(x, 1.0) for x in c]
        x = np.cross(np.cross(p1, p3), np.cross(p2, p4))
        return x[:2] / x[2]

    def topface_on_table(self, corners: np.ndarray) -> tuple[np.ndarray, float]:
        ctr = self.pixel_to_plane(self.quad_center(corners)[None], self.top_h)[0]
        a, b = self.pixel_to_plane(corners[:2], self.top_h)
        d = b - a
        return ctr - np.array([0, 0, self.cfg["cube_center_below_top_m"]]), float(np.arctan2(d[1], d[0]))

    def detect(self, img: np.ndarray | None = None, grasp_point: np.ndarray | None = None,
               gripper_closed: bool = False, fk_radius: float = 0.03) -> Detection:
        if self.T_robot_cam is None:
            raise RuntimeError("외부 보정(configs/camera/extrinsics.yaml)이 없습니다. scripts/calib_handeye.py 먼저")
        img = self.grab() if img is None else img
        t = time.time()
        held = (gripper_closed and grasp_point is not None and self.last is not None and self.last.xyz is not None
                and np.linalg.norm(self.last.xyz - grasp_point) < fk_radius)
        if self.kind == "topface":
            # 쥐고 들어 올린 상자는 평면 가정이 깨지므로 파지점(순기구학)을 우선
            if held:
                self.last = Detection(np.asarray(grasp_point, float).copy(), self.last.yaw, "fk_hold", t)
                return self.last
            res = self.tf.detect(img) if img is not None else None
            if res is not None and res.corners_px is not None:
                xyz, yaw = self.topface_on_table(res.corners_px)
                # 최근 검출(0.5 s 안, 1 cm 안) 중앙값: 가끔 튀는 프레임 제거 (정지 90프레임 중 최대 6 mm)
                self.hist = [h for h in getattr(self, "hist", []) if t - h[0] < 0.5 and np.linalg.norm(h[1] - xyz) < 0.01]
                self.hist = (self.hist + [(t, xyz, yaw)])[-self.cfg["topface"].get("median_frames", 5):]
                xyz = np.median([h[1] for h in self.hist], 0)
                yaw = float(np.angle(np.median([np.cos(h[2]) for h in self.hist]) + 1j * np.median([np.sin(h[2]) for h in self.hist])))
                self.last = Detection(xyz, yaw, "camera", t)
                return self.last
        else:
            poses = self.marker_poses(img) if img is not None else {}
            cid = self.cfg["cube_marker"]["id"]
            if cid in poses:
                xyz, yaw = self.cube_from_pose(poses[cid])
                self.last = Detection(xyz, yaw, "camera", t)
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
