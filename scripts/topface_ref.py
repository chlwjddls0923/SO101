"""상자 윗면 기준 이미지 만들기 (로봇 구동 없음, 사용자가 터미널에서 실행).

1) 상자를 세워(3.8 x 5.7 cm 면이 위) 카메라 아래 가운데 근처에 둔다. 손을 치우고 스페이스 -> 15프레임 중앙값으로 고정
2) 확대 화면에서 윗면 꼭짓점 4개를 클릭: 첫 번째 -> 두 번째가 **짧은 변(3.8 cm)**, 나머지 둘은 어떤 순서든 됨(자동 정렬)
   (A -> B 방향이 상자 yaw = 평가 때 로봇에서 먼 쪽을 향하게 놓을 방향. 배치 화면 화살표와 같음)
   잘못 찍으면 u(하나 취소), 4개 다 찍으면 Enter 저장
출력: configs/topface/ref.png, ref.yaml
예: python scripts/topface_ref.py                 # 첫 기준
    python scripts/topface_ref.py --name ref_1    # 추가 기준 (다른 위치/방향). 검출기는 모든 기준과 매칭해 가장 좋은 것을 씀
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import yaml

from envs.common import PROJECT_ROOT, load_yaml
from envs.topface import object_points

ZOOM = 5


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="ref", help="ref(첫 기준, 덮어씀) 또는 ref_1, ref_2 ... (추가 기준: 다른 위치/방향/조명)")
    args = ap.parse_args()
    if args.name != "ref" and not args.name.startswith("ref_"):
        raise SystemExit("--name은 ref 또는 ref_로 시작해야 합니다")
    a = load_yaml("configs/aruco.yaml")
    ic = yaml.safe_load((PROJECT_ROOT / a["camera"]["intrinsics_file"]).read_text())
    K, dist = np.array(ic["K"]), np.array(ic["dist"])
    task = load_yaml("configs/task.yaml")["cube"]["size_m"]
    short_m, long_m = float(task[0]), float(task[1])
    cap = cv2.VideoCapture(a["camera"]["index"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a["camera"]["width"]); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a["camera"]["height"])
    click = []
    while True:
        ok, img = cap.read()
        if not ok:
            continue
        v = img.copy()
        cv2.putText(v, "box top center: click, then space to freeze (q: quit)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if click:
            cv2.circle(v, click[0], 6, (0, 0, 255), 2)
        cv2.imshow("topface_ref", v)
        cv2.setMouseCallback("topface_ref", lambda e, x, y, f, p: click[:] if e != cv2.EVENT_LBUTTONDOWN else click.__setitem__(slice(None), [(x, y)]))
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            return
        if k == ord(" ") and click:
            break
    ref = np.median(np.array([cap.read()[1] for _ in range(15)]), 0).astype(np.uint8)
    cap.release()
    cx, cy = click[0]
    R = 70
    x0, y0 = max(cx - R, 0), max(cy - R, 0)
    crop = ref[y0:cy + R, x0:cx + R]
    pts = []

    def on(e, x, y, f, p):
        if e == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x0 + x / ZOOM, y0 + y / ZOOM))

    cv2.namedWindow("topface_ref corners")
    cv2.setMouseCallback("topface_ref corners", on)
    names = ["A", "B", "C", "D"]
    while True:
        Z = cv2.resize(crop, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
        for i, (px, py) in enumerate(pts):
            q = (int((px - x0) * ZOOM), int((py - y0) * ZOOM))
            cv2.circle(Z, q, 5, (0, 0, 255), -1)
            cv2.putText(Z, names[i], (q[0] + 6, q[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if len(pts) > 1:
            cv2.polylines(Z, [((np.array(pts) - [x0, y0]) * ZOOM).astype(np.int32)], len(pts) == 4, (0, 255, 0), 1)
        msg = "A->B: short edge (3.8cm), then clockwise. u: undo, Enter: save" if len(pts) < 4 else "Enter: save, u: undo"
        cv2.putText(Z, msg, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.imshow("topface_ref corners", Z)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("u") and pts:
            pts.pop()
        if k == ord("q"):
            return
        if k == 13 and len(pts) == 4:
            break
    cv2.destroyAllWindows()
    C = np.array(pts, np.float32)
    # A, B는 그대로 두고 나머지 둘의 순서를 꼬이지 않는(볼록) 사각형이 되게 정렬 (Z자로 찍어도 됨)
    if not cv2.isContourConvex(C):
        C = C[[0, 1, 3, 2]]
    if not cv2.isContourConvex(C):
        raise SystemExit("꼭짓점 4개로 볼록 사각형을 만들 수 없습니다. 다시 찍어 주세요.")
    e = np.linalg.norm(np.roll(C, -1, 0) - C, axis=1)
    if e[0] + e[2] > e[1] + e[3]:
        print(f"경고: A->B 변({e[0]:.0f}px)이 B->C 변({e[1]:.0f}px)보다 깁니다. 짧은 변(3.8 cm)부터 찍었는지 확인하세요.")
    # 추가 기준: 기존 기준으로 같은 프레임을 검출해 꼭짓점 순서(A->B 물리적 변과 방향)가 같은지 확인, 다르면 맞춤
    if args.name != "ref" and (PROJECT_ROOT / "configs/topface/ref.yaml").exists():
        from envs.topface import TopFaceDetector
        r = TopFaceDetector(K, dist).detect(ref)
        if r.corners_px is None:
            print("경고: 기존 기준으로 이 프레임을 검출하지 못해 꼭짓점 순서를 확인할 수 없습니다. "
                  "A->B가 검정(로고) 쪽 짧은 변인지 직접 확인하세요.")
        else:
            shifts = [np.linalg.norm(np.roll(C, -k, 0) - r.corners_px, axis=1).mean() for k in range(4)]
            k = int(np.argmin(shifts))
            print(f"기존 기준 검출과 비교: 꼭짓점 평균 차이 {shifts[k]:.1f} px (순서 이동 {k})")
            if k != 0:
                print(f"  -> 클릭 순서를 기존 기준과 같게 {k}칸 돌립니다 (A->B 변을 맞춤)")
                C = np.roll(C, -k, 0)
            if shifts[k] > 8:
                print("  경고: 차이가 8 px보다 큽니다. 꼭짓점을 다시 찍는 것을 권합니다.")
    mirrored = False
    for mirrored in (False, True):
        ok, rv, tv = cv2.solvePnP(object_points(short_m, long_m, mirrored), C, K, dist, flags=cv2.SOLVEPNP_IPPE)
        if cv2.Rodrigues(rv)[0][:, 2] @ tv.ravel() < 0:
            break
    out = PROJECT_ROOT / "configs/topface"
    out.mkdir(parents=True, exist_ok=True)
    # 방이 찍힌 전체 프레임 대신 상자 주변만 저장 (레포에 커밋)
    bx0, by0 = (C.min(0) - 40).astype(int).clip(0)
    bx1, by1 = (C.max(0) + 40).astype(int)
    cv2.imwrite(str(out / f"{args.name}.png"), ref[by0:by1, bx0:bx1])
    cfg = {"corners_px": C.round(2).tolist(), "patch_origin_px": [int(bx0), int(by0)], "short_m": short_m, "long_m": long_m, "mirrored": mirrored,
           "method": "orb", "upscale": 2.0, "min_inliers": 12,
           "note": "A->B = 짧은 변(3.8 cm) = 상자 yaw 방향. scripts/topface_ref.py"}
    (out / f"{args.name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    print(f"저장: {out}/{args.name}.png, {args.name}.yaml  변 길이 px {np.round(e, 1).tolist()}, 카메라 거리 {np.linalg.norm(tv):.3f} m")


if __name__ == "__main__":
    main()
