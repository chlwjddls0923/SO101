"""C2용 카메라 검출 오차 측정 (로봇 구동 없음, 사용자가 터미널에서 실행).
1부: 큐브를 알려진 위치 10곳에 차례로 놓고 위치마다 90프레임 검출 -> 위치별 편향(평균 - 실제), 흩어짐(프레임 간 표준편차)
2부: 같은 위치(0번)에 큐브를 5번 다시 놓기 -> 배치 반복 오차
예: python scripts/measure_detection.py [--frames 90]
출력: data/c2_measured/detect_frames.csv, detect_summary.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from envs.common import PROJECT_ROOT, load_yaml
from envs.perception import CubeDetector

POS_IDS = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]   # 평가 격자에서 고르게 10곳


def say(t):
    subprocess.Popen(["say", "-v", "Yuna", t])


def collect(det, n):
    rows, miss = [], 0
    for _ in range(n):
        d = det.detect()
        if d.source == "aruco":
            rows.append(d.xyz)
        else:
            miss += 1
        det.last = None
    return np.array(rows), miss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    grid = {p["id"]: (p["x"], p["y"]) for p in load_yaml("configs/eval_positions.yaml")["positions"]}
    from envs.so101_pick_place import cube_half_extents
    rest_z = float(cube_half_extents(load_yaml("configs/task.yaml")["cube"])[2])
    det = CubeDetector()
    frames, summary = [], {"positions": [], "replace": []}
    print("1부: 표시한 위치에 큐브를 놓습니다. 큐브 마커의 위쪽(화살표)이 로봇 정면(+x)을 향하게 놓아 주세요.")
    for k, pid in enumerate(POS_IDS):
        x, y = grid[pid]
        say(f"{k + 1}번째. 위치 {pid}번에 큐브를 놓고 엔터")
        input(f"[{k + 1}/10] 위치 id {pid} (로봇 x {x * 100:.1f}, y {y * 100:+.1f} cm)에 큐브를 놓고 손을 뗀 뒤 Enter: ")
        xyz, miss = collect(det, args.frames)
        true = np.array([x, y, rest_z])
        if len(xyz) == 0:
            print("  검출 실패 (0프레임). 마커가 보이는지 확인해 주세요.")
            summary["positions"].append({"id": pid, "detected": 0, "missed": miss})
            continue
        for f in xyz:
            frames.append({"part": "grid", "pos_id": pid, "true_x": x, "true_y": y, "true_z": rest_z,
                           "det_x": f[0], "det_y": f[1], "det_z": f[2]})
        bias = (xyz.mean(0) - true) * 1000
        std = xyz.std(0) * 1000
        summary["positions"].append({"id": pid, "detected": len(xyz), "missed": miss,
                                     "bias_mm": bias.round(2).tolist(), "std_mm": std.round(3).tolist()})
        print(f"  검출 {len(xyz)}/{args.frames}, 편향 {bias.round(1).tolist()} mm, 흩어짐 {std.round(2).tolist()} mm")
    print("\n2부: 위치 0번에 큐브를 5번 다시 놓습니다 (매번 들었다가 표시에 맞춰 다시 놓기).")
    x, y = grid[0]
    for r in range(5):
        say(f"다시 놓기 {r + 1}번째. 위치 0번에 놓고 엔터")
        input(f"[다시 놓기 {r + 1}/5] 큐브를 들었다가 위치 0번에 다시 놓고 Enter: ")
        xyz, miss = collect(det, args.frames // 3)
        if len(xyz):
            for f in xyz:
                frames.append({"part": "replace", "pos_id": 0, "true_x": x, "true_y": y, "true_z": rest_z,
                               "det_x": f[0], "det_y": f[1], "det_z": f[2]})
            summary["replace"].append({"mean_mm": (xyz.mean(0) * 1000).round(2).tolist(), "detected": len(xyz)})
            print(f"  평균 {(xyz.mean(0) * 1000).round(1).tolist()} mm")
    det.close()
    P = [p for p in summary["positions"] if p.get("detected")]
    if P:
        B = np.array([p["bias_mm"] for p in P]); S = np.array([p["std_mm"] for p in P])
        summary["overall"] = {"bias_mean_mm": B.mean(0).round(2).tolist(), "bias_std_across_pos_mm": B.std(0).round(2).tolist(),
                              "jitter_pooled_std_mm": np.sqrt((S ** 2).mean(0)).round(3).tolist(),
                              "detect_rate": float(sum(p["detected"] for p in P) / (args.frames * len(summary["positions"])))}
    if len(summary["replace"]) >= 2:
        M = np.array([r["mean_mm"] for r in summary["replace"]])
        summary["overall"]["placement_std_mm"] = M.std(0).round(2).tolist()
    summary["note"] = args.note
    summary["date"] = time.strftime("%Y-%m-%d %H:%M")
    out = PROJECT_ROOT / "data/c2_measured"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(frames).to_csv(out / "detect_frames.csv", index=False)
    (out / "detect_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n요약:", json.dumps(summary.get("overall", {}), ensure_ascii=False))
    say("측정이 끝났습니다")


if __name__ == "__main__":
    main()
