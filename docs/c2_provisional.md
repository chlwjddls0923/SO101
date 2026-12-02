# 임시 C2 (2026-12-02, 실측 전)

로봇 측정 전에 C2 학습을 미리 해 두기 위한 임시 분포. `scripts/build_c2_provisional.py` -> `configs/dr/c2_provisional.yaml`,
학습 `bash scripts/overnight_v3.sh C2prov` (v3 방식: 실물 관측 방식으로 학생 학습, 시드 10개) -> `checkpoints/BCcond3_C2prov/`.

| 항목 | 임시값 | 출처 | 상태 |
|---|---|---|---|
| kp 배율 | x0.67~1.0 균등 | 정합 실측 빈손 x0.03 ~ 상자 x0.02 (`results/alignment.md` 보완) | 측정 |
| 제어 지연 | 0~33 ms 균등 | 정합 맞춤에서 kp x0.03일 때 0~33 ms 구분 안 됨 (`results/alignment.md` 최종 맞춤) | 측정 |
| 검출 필터 지연 | 66 ms (2스텝) | `results/detection_delay.json`. DR이 아니라 v3 관측 방식으로 들어감 | 측정 |
| 검출 흔들림 | x 0.23, y 0.31 mm (정규) | `results/topface_jitter.json` still_tiles_grid_median5 (5프레임 중앙값) | 측정 (카메라 픽셀 -> 고정 깊이 환산) |
| 관절 오프셋 | 정규, 표준편차 pan 0.26 / lift 0.38 / elbow 0.91 / wrist 0.38 / roll 0.28 deg, 그리퍼 0 | 정합 실행 로그 12개(25/50/100%, 상자 쥠)의 관절별 정지 구간(28~48개)에서 '실제 - 정합 시뮬' 정지 오차 RMS (`results/c2_provisional_joint_offset.json`) | 대리값 |
| 검출 편향 | 0 | - | **미측정** |
| 사람 배치 오차 | +-2 cm 균등 (C1과 같음) | - | 미측정 |
| 물체 마찰 | x0.5~1.5 (C1과 같음) | - | 미측정 |

관절 오프셋 주의: 빼기 전 '실제 - 명령' RMS는 pan 0.36 / lift 0.76 / elbow 1.55 / wrist 0.67 / roll 0.35 deg다. 정합 시뮬(kp x0.03, 관절 마찰 x5)이
같은 명령에서 중력 처짐과 정지 마찰 오차를 이미 만들므로 남은 부분만 넣었다. 엔코더 0점 오차가 아니라 서보 정지 오차의 대리값이다.

## 다시 학습하는 기준 (측정 전에 정함)

1. **성능 기준 (최종 판단)**: 실측으로 `configs/dr/c2_measured.yaml`을 만든 뒤, 임시 정책 10개를 실측 C2 환경과 임시 C2 환경에서
   실물 관측 방식(all)으로 평가한다.
   ```bash
   .venv/bin/python scripts/eval_obs_pipeline.py --conds BCcond3_C2prov --dr configs/dr/c2_provisional.yaml --modes all --reps 3 --tag _c2check_prov
   .venv/bin/python scripts/eval_obs_pipeline.py --conds BCcond3_C2prov --dr configs/dr/c2_measured.yaml --modes all --reps 3 --tag _c2check_meas
   ```
   **시드 10개 중앙값이 0.05 이상 떨어지거나, 실물에서 쓸 시드가 0.10 이상 떨어지면 다시 학습**한다 (`bash scripts/overnight_v3.sh C2`, 약 45분).
   근거: 정책마다 60회라 0.05 미만 차이는 시행 잡음 수준이고, 조건 간 실물 차이를 가르려면 30%p 이상이 필요해 그보다 훨씬 작은 차이는 결론을 바꾸지 않는다.
2. **값 기준 (빠른 점검, 하나라도 해당하면 1을 꼭 실행)**:
   - 검출 편향 실측 표준편차(축별)가 1.0 mm 초과 (gap 주입에서 2.5 mm 편향만으로 C0-raw 0.95 -> 0.75)
   - 관절 오프셋 실측 표준편차가 임시값과 관절별로 0.3도 넘게 다름 (gap 주입에서 0.5도 오프셋만으로 C0-raw 0.95 -> 0.72)
   - 검출 흔들림이 임시값의 2배 초과 (0.6 mm 초과)
   - 사람 배치 오차 실측 표준편차가 5.8 mm 미만 (임시 +-2 cm 균등의 절반 미만 -> C2가 이 축에서 C1과 같아짐)
3. 다시 학습하지 않으면 실물 평가에는 임시 정책을 쓰고, 보고서에 "C2 = 임시 분포로 학습, 실측 분포에서의 시뮬 성공률 차이 x"를 적는다.

참고: 외부 보정(`results/place_calib.json`)의 한 점 빼고 예측 오차가 이미 RMS 2.55 mm라, `build_c2.py`대로 이것을 편향 퍼짐으로 쓰면
값 기준 첫 항목에 걸릴 가능성이 높다.
