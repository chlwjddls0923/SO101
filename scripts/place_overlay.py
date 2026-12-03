"""배치 보조 화면: 카메라 라이브 영상에 평가 위치의 상자 윤곽, 3.8 cm 변 방향선(반지름 방향), 목표 구역을 겹쳐 보여 준다.
검출된 상자가 목표 윤곽과 x, y 각각 ±5 mm, 회전 ±5° 안이면 초록색, 아니면 빨간색. 로봇 구동 없음.

키: n 다음 위치, p 이전 위치, q 종료
예: python scripts/place_overlay.py [--pos 0]
외부 보정(configs/camera/extrinsics.yaml)이 있어야 한다 (scripts/calib_handeye.py).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from envs.common import load_yaml
from envs.so101_pick_place import cube_half_extents

TOL_XY_M = 0.005
TOL_YAW_DEG = 5.0


class Overlay:
    def __init__(self, K, dist, T_robot_cam):
        self.K, self.dist = K, dist
        self.T_cam_robot = np.linalg.inv(T_robot_cam)
        task = load_yaml("configs/task.yaml")
        self.half = cube_half_extents(task["cube"])
        self.pan = np.asarray(task["cube"]["pan_axis_xy"], float)
        self.goal = np.asarray(task["goal"]["pos"], float)
        self.tol = task["success"]["tol_xy"]
        self.positions = [(p["id"], p["x"], p["y"]) for p in load_yaml("configs/eval_positions.yaml")["positions"]]

    def project(self, P):
        P = np.atleast_2d(P)
        Pc = (self.T_cam_robot[:3, :3] @ P.T).T + self.T_cam_robot[:3, 3]
        uv, _ = cv2.projectPoints(Pc, np.zeros(3), np.zeros(3), self.K, self.dist)
        return uv.reshape(-1, 2)

    def target_yaw(self, x, y):
        return float(np.arctan2(y - self.pan[1], x - self.pan[0]))

    def box_top(self, x, y, yaw):
        hx, hy, hz = self.half
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, -s], [s, c]])
        corners = np.array([[hx, hy], [hx, -hy], [-hx, -hy], [-hx, hy]]) @ R.T + [x, y]
        return np.c_[corners, np.full(4, 2 * hz)]

    def check(self, det_xyz, det_yaw, x, y):
        """목표 대비 (dx, dy) mm, dyaw deg, 범위 안 여부."""
        if det_xyz is None:
            return None, None, False
        d = (np.asarray(det_xyz[:2]) - [x, y]) * 1000
        # 상자는 180도 돌려도 같은 모양이라 180도 단위로 판정 (로고가 반대쪽이어도 됨)
        dyaw = np.degrees((det_yaw - self.target_yaw(x, y) + np.pi / 2) % np.pi - np.pi / 2)
        ok = bool(np.all(np.abs(d) <= TOL_XY_M * 1000) and abs(dyaw) <= TOL_YAW_DEG)
        return d, dyaw, ok

    def draw(self, img, idx, det_xyz=None, det_yaw=None):
        pid, x, y = self.positions[idx]
        d, dyaw, ok = self.check(det_xyz, det_yaw, x, y)
        col = (0, 200, 0) if ok else (0, 0, 255)
        # 목표 구역 (테이블 면)
        g = self.goal
        gz = np.array([[g[0] + self.tol, g[1] + self.tol, 0], [g[0] + self.tol, g[1] - self.tol, 0],
                       [g[0] - self.tol, g[1] - self.tol, 0], [g[0] - self.tol, g[1] + self.tol, 0]])
        cv2.polylines(img, [self.project(gz).astype(np.int32)], True, (255, 160, 0), 2)
        cv2.putText(img, "GOAL", tuple(self.project([g[0], g[1], 0])[0].astype(int) + [-20, 5]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 160, 0), 1)
        # 평가 위치의 상자 윗면 윤곽 + 3.8 cm 변 방향선 (반지름 방향, 로봇에서 먼 쪽 화살표)
        yaw = self.target_yaw(x, y)
        cv2.polylines(img, [self.project(self.box_top(x, y, yaw)).astype(np.int32)], True, col, 2)
        a = self.project([[x, y, 2 * self.half[2]], [x + 0.03 * np.cos(yaw), y + 0.03 * np.sin(yaw), 2 * self.half[2]]]).astype(int)
        cv2.arrowedLine(img, tuple(a[0]), tuple(a[1]), col, 2, tipLength=0.3)
        # 검출된 상자
        if det_xyz is not None:
            cv2.polylines(img, [self.project(self.box_top(det_xyz[0], det_xyz[1], det_yaw)).astype(np.int32)], True, (255, 255, 255), 1)
        txt = f"pos {pid} ({x * 100:.0f},{y * 100:+.0f} cm)  "
        txt += "no detection" if d is None else f"dx {d[0]:+.1f} dy {d[1]:+.1f} mm  dyaw {dyaw:+.1f} deg  {'OK' if ok else ''}"
        cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(img, txt, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        return img, ok

    def draw_goal(self, img, det_xyz=None, det_yaw=None):
        """시행 뒤 목표 확인 화면. 노란 사각형 = 상자 윗면 높이에서 본 허용 범위(±2 cm): 상자 윗면의 '중심'이 이 안이면 목표 안. 파란 사각형 = 테이블 면의 같은 범위."""
        g, t = self.goal, self.tol
        for z, col, w in ((0.0, (255, 160, 0), 1), (2 * self.half[2], (0, 255, 255), 2)):
            c = np.array([[g[0] + t, g[1] + t, z], [g[0] + t, g[1] - t, z], [g[0] - t, g[1] - t, z], [g[0] - t, g[1] + t, z]])
            cv2.polylines(img, [self.project(c).astype(np.int32)], True, col, w)
        txt = "FINAL  no detection (judge by eye)"
        if det_xyz is not None:
            cv2.polylines(img, [self.project(self.box_top(det_xyz[0], det_xyz[1], det_yaw)).astype(np.int32)], True, (255, 255, 255), 1)
            cv2.circle(img, tuple(int(v) for v in self.project([det_xyz[0], det_xyz[1], 2 * self.half[2]])[0]), 4, (0, 0, 255), -1)
            d = (np.asarray(det_xyz[:2]) - g[:2]) * 1000
            txt = f"FINAL  box center - goal: dx {d[0]:+.0f} dy {d[1]:+.0f} mm (tol 20)"
        cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(img, txt + "   [space: continue]", (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", type=int, default=0)
    args = ap.parse_args()
    from envs.perception import CubeDetector
    det = CubeDetector()
    ov = Overlay(det.K, det.dist, det.T_robot_cam)
    idx = args.pos
    while True:
        img = det.grab()
        if img is None:
            continue
        d = det.detect(img)
        det.last = None
        img, _ = ov.draw(img, idx, d.xyz, d.yaw)
        cv2.imshow("place_overlay (n: next, p: prev, q: quit)", img)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("n"):
            idx = (idx + 1) % len(ov.positions)
        if k == ord("p"):
            idx = (idx - 1) % len(ov.positions)
    det.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
