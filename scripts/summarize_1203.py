"""12/3 세션(보정표 v2) 표: C1 10, C2 20 + C0 기준점 10. 목표 쪽 카메라 치우침 보정 있음/없음 두 판정과 C1 집기 지표 (2026-12-03).
위치 확인을 사람 입력 대신 카메라 숫자로 바꿔 본 민감도다. 카메라 최종 검출이 없는 시행(last_obs)은 사람 입력을 그대로 쓴다.
출력: results/real_eval/session_1203.md, session_1203_trials.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import rejudge_real as rj
from envs.common import PROJECT_ROOT, load_yaml

BIAS = np.array([-6.0, -8.9])   # 12/2 C0 성공 24시행의 (카메라 최종 - 놓은 파지점) 평균 (docs/success_rule.md)
PAN = np.array([0.0388, 0.0])


def grip(x):
    """닫기 시작(명령 40도 아래)과 첫 쥠 판정 때의 높이 차, 실물 집게각, 쥔 뒤 조임(읽음값 - 명령) 중앙값."""
    z = np.load(PROJECT_ROOT / f"data/real_eval/{x.log}.npz", allow_pickle=True)
    t, raw = np.rad2deg(z["target"])[:, 5], np.rad2deg(z["grip_raw"])
    o = dict(close_dz=np.nan, close_raw=np.nan, close_radial=np.nan, hold_raw=np.nan, squeeze=np.nan)
    if (t < 40).any():
        k = int(np.argmax(t < 40))
        d = (z["gp"][k] - z["obj"][0]) * 1000
        u = (z["obj"][0][:2] - PAN) / np.linalg.norm(z["obj"][0][:2] - PAN)
        o.update(close_dz=d[2], close_raw=raw[k], close_radial=d[:2] @ u)
    h = z["source"] == "fk_hold"
    if h.any():
        o.update(hold_raw=raw[int(np.argmax(h))], squeeze=np.median((raw - t)[h]))
    return o


def main():
    R = PROJECT_ROOT / "results/real_eval"
    task = load_yaml("configs/task.yaml")
    goal, tol = np.array(task["goal"]["pos"], float)[:2], task["success"]["tol_xy"] * 1000

    def load(t, r, s):
        d = pd.read_csv(R / t)
        d = d[d.status != "estop"].merge(pd.read_csv(R / r)[["log", "rule_success", "release_height_mm"]], on="log")
        z = [np.load(PROJECT_ROOT / f"data/real_eval/{l}.npz", allow_pickle=True) for l in d.log]
        d["fk_ok"] = [bool(a and rj.release_event(q, goal, tol / 1000, rj.judge_angle_deg(q, True))[2]) for a, q in zip(d.raised_ever, z)]
        return d.assign(session=s)
    d = pd.concat([load("trials.csv", "rejudge.csv", "1202"), load("trials_v2.csv", "rejudge_v2.csv", "1203"),
                   load("trials_v2c0.csv", "rejudge_v2c0.csv", "1203")], ignore_index=True)
    cam = np.c_[(d.final_x - goal[0]) * 1000, (d.final_y - goal[1]) * 1000]
    has = (d.final_src == "camera").to_numpy()
    raw_in, cor_in = (np.abs(cam) <= tol).all(1), (np.abs(cam - BIAS) <= tol).all(1)
    d["cam"] = has
    # 정책이 스스로 놓은 것(각도와 파지점)은 같게 두고, '상자가 목표 안' 확인만 카메라 숫자로 바꾼다
    d["rule_cor"] = np.where(has, d.fk_ok & cor_in, d.rule_success).astype(bool)
    d["rule_raw"] = np.where(has, d.fk_ok & raw_in, d.rule_success).astype(bool)
    d = pd.concat([d, d.apply(grip, axis=1, result_type="expand")], axis=1)
    keep = ["session", "pos_id", "cond", "status", "success", "rule_success", "rule_cor", "rule_raw", "cam", "final_x", "final_y", "failure_type",
            "release_height_mm", "close_dz", "close_raw", "close_radial", "hold_raw", "squeeze", "log"]
    d[keep].round(4).to_csv(R / "session_1203_trials.csv", index=False)
    L = ["# 12/3 세션 요약 (보정표 v2, 재보정, 시작 자세 경유)", "",
         "- C0 기준점 10회는 **C1·C2 결과를 본 뒤 추가한 대조군**이고 C1·C2보다 나중에 쟀다. 조건당 5회라 기술 통계.",
         "- 주 판정 = 실물 집게 15.83도 + 놓은 순간 파지점 + 사람 확인. 사람 = 작업자 입력(위치 2 C2 정정 포함).",
         "- 치우침 보정 있음/없음 = 사람 확인 대신 최종 카메라 위치로 목표 안을 판정한 값(민감도). 화면 치우침 (-6.0, -8.9) mm를 뺌/안 뺌. 카메라 검출이 없는 시행은 주 판정 그대로.",
         "- 보정 범위는 12/3 6회째 시행 화면을 본 뒤 정했다. 보정 유무로 바뀌는 것은 12/3 C2뿐이다(7 -> 3). C0와 C1은 두 판정이 같다.",
         "- C2 위치 3, 17의 사람 입력은 작업자가 나중에 기억하지 못했다. 둘을 실패로 보면 주 판정 5/20.", "",
         "| 세션 | 조건 | n | 카메라 검출 있음 | 사람 | 주 판정 | 치우침 보정 있음 | 치우침 보정 없음 | 높이 40 mm 이하 |", "|---|---|---|---|---|---|---|---|---|"]
    for (s, c), g in d.groupby(["session", "cond"]):
        low = int((g.rule_success & (g.release_height_mm <= 40)).sum())
        L.append(f"| {s} | {c} | {len(g)} | {int(g.cam.sum())} | {int(g.success.sum())} | {int(g.rule_success.sum())} | {int(g.rule_cor.sum())} | {int(g.rule_raw.sum())} | {low} |")
    L += ["", "## 같은 위치 5곳 (0, 4, 8, 12, 16), 주 판정", "", "| 세션 | C0raw | C0sysid | C1 | C2 |", "|---|---|---|---|---|"]
    g5 = d[d.pos_id.isin([0, 4, 8, 12, 16])]
    for s, g in g5.groupby("session"):
        L.append(f"| {s} | " + " | ".join(f"{int(g[g.cond == c].rule_success.sum())}/{(g.cond == c).sum()}" for c in ["C0raw", "C0sysid", "C1", "C2"]) + " |")
    L += ["", "## C1 짝수 10곳: 집기 지표", "",
          "close_dz = 닫기 시작할 때 파지점 높이 - 상자 중심(mm), close_raw = 그때 실물 집게각, hold_raw = 첫 쥠 판정 때 실물 집게각, squeeze = 쥔 동안 (읽음값 - 명령) 중앙값(도, 1 미만이면 상자에 막히지 않음).", "",
          "| 위치 | 12/2 | dz | 앞뒤 | hold_raw | squeeze | 12/3 | dz | 앞뒤 | hold_raw | squeeze |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda v: "-" if pd.isna(v) else f"{v:.1f}"
    for p in range(0, 20, 2):
        row = [str(p)]
        for s in ("1202", "1203"):
            x = d[(d.session == s) & (d.cond == "C1") & (d.pos_id == p)].iloc[0]
            row += ["성공" if x.rule_success else "실패", f(x.close_dz), f(x.close_radial), f(x.hold_raw), f(x["squeeze"])]
        L.append("| " + " | ".join(row) + " |")
    L += ["", "읽는 법 (12/2 성공 -> 12/3 실패인 위치 0, 6, 14, 18):", "",
          "- 첫 쥠 판정 때 실물 집게각은 12/2 약 13.1~13.6도, 12/3 약 15.0~15.7도다. v2가 쥠 판정을 약 2도 일찍 켠다는 감사의 예상은 확인됐다.",
          "- 위치 0과 14는 닫기 시작 높이가 거의 같고(차이 1 mm 이하) 조임만 줄었다(4.2 -> 0.5, 2.9 -> 1.2). 'v2 -> 조임 감소' 가설과 맞지만 2회라 증명은 아니다.",
          "- 위치 6은 닫기 시작부터 4.8 mm 높고 4.9 mm 로봇 쪽이었다. 위치 18은 닫지 않았다. 이 두 실패는 쥠 판정 전에 갈려서 v2로 설명되지 않는다(닫기 시작 때 집게는 실물 42~43도이고, 두 보정표는 25도 이상에서 같은 값).",
          "- 12/3 집기 실패 중 높은 곳에서 닫은 5회(위치 0, 2, 4, 6, 8, dz 6~11 mm)도 닫기 시작 높이는 v2와 무관하다. 위치 2, 4, 8은 12/2에도 실패했다."]
    (R / "session_1203.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    e = d[(d.session == "1203") & d.cam & (d.rule_success != d.rule_cor)]
    print("\n주 판정 != 보정 있음:", e[["pos_id", "cond", "rule_success", "rule_cor"]].values.tolist())
    print(d[(d.cond == "C1")].groupby("session").close_raw.agg(["min", "max"]))


if __name__ == "__main__":
    main()
