"""상자 윗면 무늬(인쇄된 대각선, 글자, 로고) 검출: 기준 이미지와 특징점(ORB/SIFT) 매칭 + 호모그래피 -> 윗면 4꼭짓점 -> solvePnP(IPPE).

마커 검출(envs/perception.py)과 같은 형식의 카메라 좌표 자세 T_cam_top(4x4)을 돌려준다.
  +y = 짧은 변(3.8 cm) 방향 = 상자 yaw 방향(기준 이미지에서 첫 클릭 A -> 둘째 클릭 B), +z = 윗면 법선(카메라 쪽)
기준: configs/topface/ref.png (기준 프레임), configs/topface/ref.yaml (윗면 꼭짓점 픽셀, 물체 좌표)
만들기: scripts/topface_ref.py
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from envs.common import PROJECT_ROOT

REF_DIR = PROJECT_ROOT / "configs/topface"


@dataclass
class TopFaceResult:
    T_cam_top: np.ndarray | None
    corners_px: np.ndarray | None   # 4x2 (A, B, C, D)
    n_matches: int
    n_inliers: int


def object_points(short_m: float, long_m: float, mirrored: bool) -> np.ndarray:
    """A -> B = 짧은 변(+y), B -> C = 긴 변. mirrored면 x 부호 반대 (클릭 방향에 따라 법선이 카메라를 향하도록)."""
    hy, hx = short_m / 2, long_m / 2
    s = -1.0 if mirrored else 1.0
    return np.array([[-s * hx, -hy, 0], [-s * hx, hy, 0], [s * hx, hy, 0], [s * hx, -hy, 0]], np.float32)


def order_corners(C: np.ndarray) -> np.ndarray:
    """클릭한 4점: A, B(검정/로고 쪽 짧은 변)는 유지하고 나머지 둘을 볼록 사각형이 되게 정렬한 뒤,
    화면에서 시계 방향(A->B->C->D, y 아래 방향 좌표에서 신발끈 넓이 > 0)이 되게 A, B를 맞바꿈. 모든 기준이 같은 규칙을 따르게."""
    C = np.asarray(C, np.float32)
    if not cv2.isContourConvex(C):
        C = C[[0, 1, 3, 2]]
    if not cv2.isContourConvex(C):
        raise ValueError("꼭짓점 4개로 볼록 사각형을 만들 수 없습니다")
    area = 0.5 * sum(C[i, 0] * C[(i + 1) % 4, 1] - C[(i + 1) % 4, 0] * C[i, 1] for i in range(4))
    if area < 0:
        C = C[[1, 0, 3, 2]]
    return C


class TopFaceDetector:
    """기준이 여러 장이면(ref.yaml + ref_*.yaml) 각 기준과 매칭해 인라이어가 가장 많은 것을 쓴다 (위치/조명에 따른 약화 보완)."""

    def __init__(self, K, dist, method: str | None = None, upscale: float | None = None, ref_dir=REF_DIR):
        ref_dir = Path(ref_dir)
        cfg = yaml.safe_load((ref_dir / "ref.yaml").read_text())
        self.cfg = cfg
        self.K, self.dist = K, dist
        self.method = method or cfg.get("method", "orb")
        self.up = float(upscale or cfg.get("upscale", 2.0))
        self.min_inliers = int(cfg.get("min_inliers", 12))
        self.obj = object_points(cfg["short_m"], cfg["long_m"], cfg["mirrored"])
        self.feat = self._make()
        norm = cv2.NORM_HAMMING if self.method == "orb" else cv2.NORM_L2
        self.matcher = cv2.BFMatcher(norm)
        self.refs = [self._load_ref(ref_dir / "ref.yaml", ref_dir / "ref.png")]
        for y in sorted(ref_dir.glob("ref_*.yaml")):
            png = y.with_suffix(".png")
            if png.exists():
                self.refs.append(self._load_ref(y, png))
        r0 = self.refs[0]
        self.ref_corners, self.kp_ref, self.des_ref, self.pts_ref = r0["corners"], r0["kp"], r0["des"], r0["pts"]
        self.n_ref = len(self.kp_ref)
        self.patch_size = r0["size"]
        self.last_corners = None
        self.hint_px = None   # 상자가 있을 것으로 예상하는 화면 위치(px). 추적이 끊겼을 때 전체 탐색 전에 이 근처를 먼저 본다
        self.last_ref = 0
        # 다시 찾기 범위: 기준들이 있는 영역(작업 공간) +- 상자 2.5개. 화면 전체를 뒤지면 프레임당 ~2 s
        allc = np.vstack([r["corners"] for r in self.refs])
        m = 2.5 * self.patch_size
        self.search_roi = (int(max(allc[:, 0].min() - m, 0)), int(max(allc[:, 1].min() - m, 0)),
                           int(allc[:, 0].max() + m), int(allc[:, 1].max() + m))

    def _load_ref(self, yml: Path, png: Path) -> dict:
        cfg = yaml.safe_load(yml.read_text())
        ref = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)   # 상자 주변만 자른 기준 (patch_origin_px = 원본 프레임에서의 왼쪽 위)
        org = np.array(cfg.get("patch_origin_px", [0, 0]), np.float32)
        corners = np.array(cfg["corners_px"], np.float32)        # 원본 프레임 좌표
        x0, y0, w, h = cv2.boundingRect(corners.astype(np.int32))
        pad = 4
        roi0 = np.array([x0 - pad, y0 - pad], np.float32)
        px0, py0 = int(x0 - pad - org[0]), int(y0 - pad - org[1])
        patch = ref[py0:py0 + h + 2 * pad, px0:px0 + w + 2 * pad]
        mask = np.zeros_like(patch)
        cv2.fillConvexPoly(mask, (corners - roi0).astype(np.int32), 255)
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        P = cv2.resize(patch, None, fx=self.up, fy=self.up, interpolation=cv2.INTER_CUBIC)
        M = cv2.resize(mask, None, fx=self.up, fy=self.up, interpolation=cv2.INTER_NEAREST)
        kp, des = self.feat.detectAndCompute(P, M)
        pts = np.array([k.pt for k in kp], np.float32) / self.up + roi0
        return {"name": yml.stem, "corners": corners, "kp": kp, "des": des, "pts": pts, "size": max(w, h)}

    def _make(self):
        if self.method == "orb":
            return cv2.ORB_create(4000, scaleFactor=1.2, nlevels=8, edgeThreshold=15, patchSize=15, fastThreshold=5)
        return cv2.SIFT_create(contrastThreshold=0.01)

    def detect(self, img: np.ndarray) -> TopFaceResult:
        """직전 검출 주변(추적)을 먼저 보고, 없거나 실패하면 화면을 겹치는 조각으로 나눠 다시 찾는다.
        (화면 전체를 한 번에 보면 바닥/옷 특징점이 개수 한도를 차지해 상자 특징점이 밀려남: 정지 상태 19/40)"""
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        H_, W_ = gray.shape
        best = TopFaceResult(None, None, 0, 0)
        if self.last_corners is not None:
            c = self.last_corners.mean(0)
            r = 1.5 * self.patch_size   # 추적 창 = 상자 크기 3배 (크면 주변 물체 특징점이 매칭을 방해)
            res = self._detect_roi(gray, int(max(c[0] - r, 0)), int(max(c[1] - r, 0)), int(min(c[0] + r, W_)), int(min(c[1] + r, H_)))
            if res.corners_px is not None:
                return self._accept(res)
            best = res
        if self.hint_px is not None:
            # 예상 위치 근처 먼저 (2026-12-02: 배치 화면/최종 검출에서 전체 탐색이 프레임당 1.6~2.7 s라 놓치면 다시 잡기 어려움)
            c = np.asarray(self.hint_px, float)
            r = 2.0 * self.patch_size
            res = self._detect_roi(gray, int(max(c[0] - r, 0)), int(max(c[1] - r, 0)), int(min(c[0] + r, W_)), int(min(c[1] + r, H_)))
            if res.corners_px is not None:
                c = res.corners_px.mean(0)
                r = 1.5 * self.patch_size
                res2 = self._detect_roi(gray, int(max(c[0] - r, 0)), int(max(c[1] - r, 0)), int(min(c[0] + r, W_)), int(min(c[1] + r, H_)))
                return self._accept(res2 if res2.corners_px is not None else res)
        t = int(3 * self.patch_size)          # 조각 한 변 (상자 윗면의 약 3배)
        step = t // 2
        found = None
        sx0, sy0 = self.search_roi[0], self.search_roi[1]
        sx1, sy1 = min(self.search_roi[2], W_), min(self.search_roi[3], H_)
        for y0 in sorted(set(list(range(sy0, max(sy1 - t, sy0) + 1, step)) + [max(sy1 - t, sy0)])):
            for x0 in sorted(set(list(range(sx0, max(sx1 - t, sx0) + 1, step)) + [max(sx1 - t, sx0)])):
                res = self._detect_roi(gray, x0, y0, min(x0 + t, W_), min(y0 + t, H_))
                if res.corners_px is not None and (found is None or res.n_inliers > found.n_inliers):
                    found = res
                    if res.n_inliers >= 2 * self.min_inliers:
                        break
            if found is not None and found.n_inliers >= 2 * self.min_inliers:
                break
        if found is None:
            return self._accept(best)
        # 찾은 위치 주변(추적과 같은 창)에서 다시 검출해 정확도를 추적과 같게
        c = found.corners_px.mean(0)
        r = 1.5 * self.patch_size
        res = self._detect_roi(gray, int(max(c[0] - r, 0)), int(max(c[1] - r, 0)), int(min(c[0] + r, W_)), int(min(c[1] + r, H_)))
        return self._accept(res if res.corners_px is not None else found)

    def _accept(self, res: TopFaceResult) -> TopFaceResult:
        self.last_corners = res.corners_px if res.T_cam_top is not None else None
        return res

    def _detect_roi(self, gray, x0, y0, x1, y1) -> TopFaceResult:
        # 창 위치를 64 px 격자에 맞춤: 같은 상자 위치면 같은 창 -> 특징점 위치가 프레임마다 같게 (창이 움직이면 흔들림이 커짐)
        G = 64
        x0, y0 = (x0 // G) * G, (y0 // G) * G
        x1, y1 = min(-(-x1 // G) * G, gray.shape[1]), min(-(-y1 // G) * G, gray.shape[0])
        roi = gray[y0:y1, x0:x1]
        R = cv2.resize(roi, None, fx=self.up, fy=self.up, interpolation=cv2.INTER_CUBIC)
        kp, des = self.feat.detectAndCompute(R, None)
        if des is None or len(kp) < 4:
            return TopFaceResult(None, None, 0, 0)
        best = TopFaceResult(None, None, 0, 0)
        best_c = None
        for ref in self.refs:
            if ref["des"] is None or len(ref["kp"]) < 4:
                continue
            knn = self.matcher.knnMatch(ref["des"], des, k=2)
            good = [m[0] for m in knn if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
            if len(good) < self.min_inliers:
                best = best if best.n_matches >= len(good) else TopFaceResult(None, None, len(good), 0)
                continue
            src = ref["pts"][[m.queryIdx for m in good]]
            dst = np.array([kp[m.trainIdx].pt for m in good], np.float32) / self.up + [x0, y0]
            H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 2.0, maxIters=3000, confidence=0.999)
            n_in = int(inl.sum()) if inl is not None else 0
            if H is None or n_in < self.min_inliers or n_in <= best.n_inliers:
                continue
            m = inl.ravel().astype(bool)
            H2, _ = cv2.findHomography(src[m], dst[m], 0)
            H = H2 if H2 is not None else H
            corners = cv2.perspectiveTransform(ref["corners"][None], H)[0]
            # 모양 검사: 볼록 사각형, 넓이가 기준의 0.5~2배, 변 길이 비가 기준과 30% 이내
            area0, area = cv2.contourArea(ref["corners"]), cv2.contourArea(corners)
            e0 = np.linalg.norm(np.roll(ref["corners"], -1, 0) - ref["corners"], axis=1)
            e = np.linalg.norm(np.roll(corners, -1, 0) - corners, axis=1)
            ratio = (e / max(e.mean(), 1e-6)) / (e0 / e0.mean())
            if (not cv2.isContourConvex(corners.astype(np.float32)) or not (0.5 * area0 < area < 2 * area0)
                    or np.any(np.abs(ratio - 1) > 0.3)):
                continue
            best = TopFaceResult(None, corners, len(good), n_in)
            best_c = ref["name"]
        if best.corners_px is None:
            return TopFaceResult(None, None, best.n_matches, 0)
        corners, good_n, n_in = best.corners_px, best.n_matches, best.n_inliers
        self.last_ref = best_c
        ok, rv, tv = cv2.solvePnP(self.obj, corners, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return TopFaceResult(None, None, good_n, n_in)
        T = np.eye(4)
        T[:3, :3] = cv2.Rodrigues(rv)[0]
        T[:3, 3] = tv.ravel()
        return TopFaceResult(T, corners, good_n, n_in)

    @staticmethod
    def draw(img, res: TopFaceResult, color=(0, 255, 0)):
        if res.corners_px is None:
            return img
        c = res.corners_px.astype(np.int32)
        cv2.polylines(img, [c], True, color, 2)
        ctr = res.corners_px.mean(0)
        # yaw 방향(A->B, 짧은 변 방향) 화살표
        d = res.corners_px[1] - res.corners_px[0]
        cv2.arrowedLine(img, tuple(ctr.astype(int)), tuple((ctr + d * 0.6).astype(int)), (0, 0, 255), 2, tipLength=0.3)
        cv2.circle(img, tuple(c[0]), 4, (255, 0, 0), -1)
        cv2.putText(img, "A", tuple(c[0] + [-14, 0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        return img
