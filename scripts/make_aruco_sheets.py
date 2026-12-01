"""인쇄용 ArUco 마커/ChArUco 보드 PDF 생성 (A4, 실제 크기). 출력: docs/aruco/*.pdf, *.png
인쇄할 때 '실제 크기(100%)'로 인쇄하고, 페이지의 5 cm 눈금자를 자로 재서 확인한다.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from envs.common import PROJECT_ROOT, load_yaml

A4 = (8.27, 11.69)  # inch
CM = 1 / 2.54


def marker_img(d, mid, px=600):
    return cv2.aruco.generateImageMarker(d, mid, px)


def place(fig, img, x_cm, y_cm, size_cm, label):
    ax = fig.add_axes([x_cm * CM / A4[0], y_cm * CM / A4[1], size_cm * CM / A4[0], size_cm * CM / A4[1]])
    ax.imshow(img, cmap="gray", interpolation="nearest", vmin=0, vmax=255)
    ax.axis("off")
    fig.text(x_cm * CM / A4[0], (y_cm - 0.6) * CM / A4[1], label, fontsize=7)


def ruler(fig, x_cm, y_cm):
    ax = fig.add_axes([x_cm * CM / A4[0], y_cm * CM / A4[1], 5 * CM / A4[0], 0.3 * CM / A4[1]])
    ax.set_xlim(0, 5); ax.set_ylim(0, 1)
    for i in range(6):
        ax.plot([i, i], [0, 1], "k", lw=0.8)
    ax.plot([0, 5], [0, 0], "k", lw=0.8)
    ax.axis("off")
    fig.text(x_cm * CM / A4[0], (y_cm + 0.5) * CM / A4[1], "5 cm 확인용 눈금 (자로 재서 5.0 cm인지 확인)", fontsize=7)


def main():
    cfg = load_yaml("configs/aruco.yaml")
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["dictionary"]))
    out = PROJECT_ROOT / "docs" / "aruco"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = ["AppleGothic", "sans-serif"]

    # 1쪽: 큐브 마커 6장 (예비 포함) + 기준 마커 2장 + 눈금자
    fig = plt.figure(figsize=A4)
    cm_ = cfg["cube_marker"]; rm = cfg["ref_marker"]
    for i in range(6):
        place(fig, marker_img(d, cm_["id"]), 2 + (i % 3) * 4, 22 + (i // 3) * 3.5, cm_["size_m"] * 100,
              f"큐브 id {cm_['id']}, {cm_['size_m'] * 100:.1f} cm")
    for i in range(2):
        place(fig, marker_img(d, rm["id"]), 2 + i * 8, 12, rm["size_m"] * 100,
              f"{cfg['dictionary']} id {rm['id']} / {rm['size_m'] * 100:.1f} cm (테이블 기준, 위쪽 = 로봇 +x)")
        fig.text((2 + i * 8 + 2.5) * CM / A4[0], (12 + 5.3) * CM / A4[1], "↑ +x (로봇 정면)", fontsize=7, ha="center")
    ruler(fig, 2, 6)
    fig.text(2 * CM / A4[0], 3 * CM / A4[1], "인쇄: 실제 크기(100%, 페이지 맞춤 끄기). 흰 여백을 남기고 자를 것.", fontsize=8)
    fig.savefig(out / "markers_A4.pdf"); plt.close(fig)

    # 2쪽: ChArUco 보드
    ch = cfg["charuco"]
    ids = list(range(ch["first_id"], ch["first_id"] + (ch["squares_x"] * ch["squares_y"]) // 2))
    board = cv2.aruco.CharucoBoard((ch["squares_x"], ch["squares_y"]), ch["square_m"], ch["marker_m"], d,
                                   ids=__import__("numpy").array(ids))
    w_cm, h_cm = ch["squares_x"] * ch["square_m"] * 100, ch["squares_y"] * ch["square_m"] * 100
    img = board.generateImage((int(w_cm * 100), int(h_cm * 100)), marginSize=0)
    fig = plt.figure(figsize=A4)
    place(fig, img, (21 - w_cm) / 2, 5, 0, "")
    fig.axes[-1].set_position([((21 - w_cm) / 2) * CM / A4[0], 5 * CM / A4[1], w_cm * CM / A4[0], h_cm * CM / A4[1]])
    fig.text(2 * CM / A4[0], 3.5 * CM / A4[1],
             f"ChArUco {ch['squares_x']}x{ch['squares_y']}, 칸 {ch['square_m'] * 100:.1f} cm, 마커 {ch['marker_m'] * 100:.1f} cm, "
             f"{cfg['dictionary']} id {ids[0]}~{ids[-1]} (렌즈 보정용). 딱딱한 판에 평평하게 붙일 것.", fontsize=8)
    ruler(fig, 2, 1.5)
    fig.savefig(out / "charuco_A4.pdf"); plt.close(fig)
    cv2.imwrite(str(out / f"cube_marker_id{cm_['id']}.png"), marker_img(d, cm_["id"]))
    cv2.imwrite(str(out / f"ref_marker_id{rm['id']}.png"), marker_img(d, rm["id"]))
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
