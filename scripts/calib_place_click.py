"""놓고 물러나기 보정의 2단계 (로봇 구동 없음): 저장된 위치별 화면에서 상자 윗면 꼭짓점을 클릭해 외부 보정을 푼다.

1단계 scripts/calib_place.py --real 이 위치마다 놓은 순간의 순기구학 파지점과 화면(data/calib_place/frame_i.png)을 저장한다.
이 스크립트는 화면마다
  1) 전체 화면(축소)에서 상자를 클릭 -> 2) 확대 화면에서 윗면 꼭짓점 4개 클릭 (첫 두 점 = 검정/로고 쪽 짧은 변, 나머지는 아무 순서)
  -> 윗면 중심(대각선 교점) 픽셀
을 얻고, 놓은 파지점(x, y, 윗면 높이)과 평면 PnP로 T_robot_cam을 푼다. 한 점 빼고 예측 오차(leave-one-out)도 기록.
같은 화면들을 검출 기준(configs/topface/ref_ws{i})으로도 저장한다 (작업 공간의 실제 원근/방향).
키: u 되돌리기, Enter 다음, s 이 화면 건너뛰기, q 종료(그때까지로 풀기)
예: python scripts/calib_place_click.py [--no-refs]
출력: configs/camera/extrinsics.yaml, results/place_calib.json, configs/topface/ref_ws*.png/.yaml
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
import yaml

from calib_place import plane_error_mm, solve_extrinsics
from envs.common import PROJECT_ROOT, load_yaml
from envs.perception import CubeDetector
from envs.topface import order_corners

ZOOM = 5
SHOW = 0.6   # 전체 화면 표시 배율


def click_points(win, img, n, scale, origin=(0, 0), hint=""):
    pts = []

    def on(e, x, y, f, p):
        if e == cv2.EVENT_LBUTTONDOWN and len(pts) < n:
            pts.append((origin[0] + x / scale, origin[1] + y / scale))

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on)
    while True:
        v = img.copy()
        for k, (px, py) in enumerate(pts):
            q = (int((px - origin[0]) * scale), int((py - origin[1]) * scale))
            cv2.circle(v, q, 5, (0, 0, 255), -1)
            cv2.putText(v, "ABCD"[k] if n == 4 else "", (q[0] + 6, q[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(v, hint, (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow(win, v)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("u") and pts:
            pts.pop()
        if k in (ord("q"), ord("s")):
            cv2.destroyWindow(win)
            return chr(k)
        if k == 13 and len(pts) == n:
            cv2.destroyWindow(win)
            return np.array(pts, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-refs", action="store_true", help="검출 기준(ref_ws*)은 저장하지 않음")
    ap.add_argument("--runs", nargs="*", default=None, help="보정에 쓸 run (기본: 전부). 예: --runs run2")
    args = ap.parse_args()
    files = sorted((PROJECT_ROOT / "results").glob("place_calib_partial_run*.json"))
    parts = {f: json.loads(f.read_text()) for f in files}
    rows = []
    for f, data in parts.items():
        for r in data["rows"]:
            if "frame" in r:
                r["_file"], r["_run"] = f, data.get("run", f.stem.replace("place_calib_partial_", ""))
                rows.append(r)
    print(f"run {len(files)}개, 화면 {len(rows)}장, 이미 클릭한 화면 {sum('uv_clicked' in r for r in rows)}장 (건너뜀)")
    det = CubeDetector(open_camera=False)
    top_h = load_yaml("configs/aruco.yaml")["topface"]["top_height_m"]
    a = load_yaml("configs/aruco.yaml")
    ic = yaml.safe_load((PROJECT_ROOT / a["camera"]["intrinsics_file"]).read_text())
    K, dist = np.array(ic["K"]), np.array(ic["dist"])
    used = [r for r in rows if "uv_clicked" in r]
    for r in rows:
        if "uv_clicked" in r:
            continue
        img = cv2.imread(str(PROJECT_ROOT / r["frame"]))
        small = cv2.resize(img, None, fx=SHOW, fy=SHOW)
        res = click_points("1) click box", small, 1, SHOW, hint=f"[{r['i']}] click the box, Enter (s: skip, q: finish)")
        if isinstance(res, str):
            if res == "q":
                break
            continue
        cx, cy = res[0]
        R = 70
        x0, y0 = int(max(cx - R, 0)), int(max(cy - R, 0))
        crop = cv2.resize(img[y0:int(cy + R), x0:int(cx + R)], None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
        res = click_points("2) corners", crop, 4, ZOOM, origin=(x0, y0),
                           hint="A,B = black(logo) short edge, then other 2. u: undo, Enter")
        if isinstance(res, str):
            if res == "q":
                break
            continue
        try:
            C = order_corners(res)
        except ValueError as e:
            print(f"[{r['i']}] {e} -> 건너뜀")
            continue
        r["corners_clicked"] = C.round(2).tolist()
        r["uv_clicked"] = det.quad_center(C).round(3).tolist()
        e = np.linalg.norm(np.roll(C, -1, 0) - C, axis=1)
        msg = f"[{r['i']}] 클릭 중심 {np.round(r['uv_clicked'], 1).tolist()} px, 변 {np.round(e, 1).tolist()} px"
        if "uv_center" in r:
            msg += f", 자동 검출과 차이 {np.linalg.norm(np.array(r['uv_center']) - r['uv_clicked']):.1f} px"
        print(msg, flush=True)
        used.append(r)
        d = parts[r["_file"]]   # 클릭을 원래 run 파일에 바로 저장 (중간에 멈춰도 남게)
        r["_file"].write_text(json.dumps({**d, "rows": [{k: v for k, v in x.items() if not k.startswith("_")} for x in d["rows"]]},
                                         indent=2, ensure_ascii=False))
        if not args.no_refs:
            out = PROJECT_ROOT / "configs/topface"
            bx0, by0 = (C.min(0) - 40).astype(int).clip(0)
            bx1, by1 = (C.max(0) + 40).astype(int)
            name = f"ref_ws_{r['_run']}_{r['i']}"
            cv2.imwrite(str(out / f"{name}.png"), img[by0:by1, bx0:bx1])
            base = yaml.safe_load((out / "ref.yaml").read_text())
            cfg = {"corners_px": C.round(2).tolist(), "patch_origin_px": [int(bx0), int(by0)],
                   "short_m": base["short_m"], "long_m": base["long_m"], "mirrored": base["mirrored"],
                   "method": "orb", "upscale": 2.0, "min_inliers": 12,
                   "note": f"놓고 물러나기 보정 화면 {r['i']} (로봇이 놓은 위치/방향). A->B = 검정 쪽 짧은 변, 화면 시계 방향"}
            (out / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    cv2.destroyAllWindows()
    if args.runs:
        used = [r for r in used if r["_run"] in args.runs]
    if len(used) < 6:
        print(f"클릭한 위치 {len(used)}개 (6개 이상 필요). 보정하지 않았습니다.")
        return
    P = np.array([[r["release_grasp_point_m"][0], r["release_grasp_point_m"][1], top_h] for r in used])
    uv = np.array([r["uv_clicked"] for r in used])
    T_rc = solve_extrinsics(P, uv, K, dist)
    res = plane_error_mm(T_rc, uv, P, K, dist)
    loo = np.array([plane_error_mm(solve_extrinsics(P[np.arange(len(used)) != k], uv[np.arange(len(used)) != k], K, dist),
                                   uv[k:k + 1], P[k:k + 1], K, dist)[0] for k in range(len(used))])
    out = {"T_robot_cam": T_rc.round(6).tolist(), "camera_position_robot_m": T_rc[:3, 3].round(4).tolist(),
           "residual_mm_per_point": np.linalg.norm(res, axis=1).round(2).tolist(),
           "residual_rms_mm": float(np.sqrt((res ** 2).sum(1).mean())), "residual_max_mm": float(np.linalg.norm(res, axis=1).max()),
           "loo_err_mm_per_point": np.linalg.norm(loo, axis=1).round(2).tolist(),
           "loo_rms_mm": float(np.sqrt((loo ** 2).sum(1).mean())), "loo_max_mm": float(np.linalg.norm(loo, axis=1).max()),
           "points_used": len(used),
           "method": "place-and-retreat + 꼭짓점 클릭: 놓은 파지점(순기구학) <-> 클릭한 윗면 중심 픽셀, 평면 PnP. 관절 오프셋 오차와 놓을 때 밀림이 섞임",
           "date": time.strftime("%Y-%m-%d %H:%M"), "mode": "real"}
    (PROJECT_ROOT / "configs/camera/extrinsics.yaml").write_text(yaml.safe_dump(
        {k: out[k] for k in ["T_robot_cam", "camera_position_robot_m", "residual_rms_mm", "loo_rms_mm", "points_used", "method", "date"]},
        sort_keys=False, allow_unicode=True))
    out["runs"] = sorted({r["_run"] for r in used})
    (PROJECT_ROOT / "results/place_calib.json").write_text(json.dumps(
        {**out, "rows": [{k: v for k, v in r.items() if not k.startswith("_")} | {"run": r["_run"]} for r in used]}, indent=2, ensure_ascii=False))
    print(f"잔차 RMS {out['residual_rms_mm']:.2f} mm (최대 {out['residual_max_mm']:.2f}), "
          f"한 점 빼고 예측 RMS {out['loo_rms_mm']:.2f} mm (최대 {out['loo_max_mm']:.2f}), 점 {len(used)}개")
    print(f"카메라 위치(로봇 좌표) {out['camera_position_robot_m']} m")
    rn = np.linalg.norm(res, axis=1)
    for run in out["runs"]:
        m = np.array([r["_run"] == run for r in used])
        print(f"  {run}: 점 {m.sum()}개, 잔차 RMS {np.sqrt((rn[m] ** 2).mean()):.2f} mm")


if __name__ == "__main__":
    main()
