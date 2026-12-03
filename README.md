# SO:Real 주제 B: Sim-to-Real Gap 측정과 보정 (MuJoCo, SO-101)

MuJoCo에서 조건별 행동 복제(BC)로 학습한 pick and place 정책을 실물 SO-101로 zero-shot 이전했을 때의 성공률 하락을 측정하고,
도메인 랜덤화(DR) 조건 C0(없음) / C1(추측 범위) / C2(이 프로젝트에서 측정하거나 정합으로 정한 분포, 물체 마찰만 C1과 같은 추측값)를 비교한다.
작업 지시서: [topicB_sim2real_plan.md](topicB_sim2real_plan.md)

## 결과 요약 (2026-12-03 실물 측정 종료)

| 조건 | 시뮬 (20곳) | 실물 12/2 (20곳, 보정표 v1) | 실물 12/3 (보정표 v2) |
|---|---|---|---|
| C0raw (보정 없음) | 20/20 | 20/20 | 5/5 (사후 대조군) |
| C0sysid (동역학 정합) | 19/20 | 18/20 | 5/5 (사후 대조군) |
| C1 (정합 + 추측 DR) | 14/20 | 12/20 (첫 시도 미기록 1건: 11/20 병기) | 3/10 (12/2 같은 위치 6/10) |
| C2 (정합 + 실측 기반 DR) | 15/20 | 6/20 | 7/20 (판정 방식에 따라 3~7/20) |

- DR이 없는 정책은 실물에 거의 그대로 전이됐다. H1(크게 떨어진다)은 C0에서, H2(DR이 차이를 줄인다)와 H3(실측 DR이 추측 DR보다 같거나 낫다)은 지지되지 않았다.
- 조건당 정책 1개, 위치당 1회이고 원인이 섞여 있어 DR이 해롭다고도 할 수 없다. 12/2와 12/3은 보정표, 시작 자세, 외부 보정, 설치 위치가 다르다.

| 읽을 문서 | 내용 |
|---|---|
| [results/report/SO101_sim2real_report.pdf](results/report/SO101_sim2real_report.pdf), [docx](results/report/SO101_sim2real_report.docx), [md 원문](results/report/report.md) | 최종 보고서 |
| [results/report_draft.md](results/report_draft.md) | 보고서 초안 |
| [docs/limitations.md](docs/limitations.md) | 한계 전체 |
| [docs/success_rule.md](docs/success_rule.md) | 성공 판정 규칙과 정한 시점 |
| [results/real_eval/session_1203.md](results/real_eval/session_1203.md), [session_notes_1203.md](results/real_eval/session_notes_1203.md) | 12/3 세션 표와 작업자 관찰 메모 |
| [results/gap_causes.md](results/gap_causes.md) | gap 원인별 근거 |
| [results/epoch_c2env.md](results/epoch_c2env.md) | 에폭 비교, C2 환경 시뮬 평가 |
| [results/plan_deviations.md](results/plan_deviations.md) | 계획서 대비 변경과 하지 않은 것 |

### 기록된 결과를 다시 계산하기 (로봇 필요 없음)

```bash
git fetch origin topic-b-checkpoints && git archive origin/topic-b-checkpoints checkpoints | tar x   # 정책 체크포인트 (독립 브랜치)
for t in "" _v2 _v2c0; do .venv/bin/python scripts/rejudge_real.py --csv results/real_eval/trials$t.csv; done
.venv/bin/python scripts/analyze_real.py                                # 12/2 표
.venv/bin/python scripts/compare_sessions.py && .venv/bin/python scripts/summarize_1203.py && .venv/bin/python scripts/plot_real_failures.py   # 12/3 표와 그림
```
2026-12-03에 새로 받은 복사본에서 테스트 17개와 위 명령이 모두 실행되는 것을 확인했다(파이썬 환경은 기존 것을 사용).

## 폴더 구조

| 경로 | 내용 |
|---|---|
| `envs/` | Gymnasium 환경, DR, 실패 판정, 관절 변환, 정책 로더 |
| `configs/` | 작업/DR/학습/로봇/평가 위치 설정 (값은 코드에 쓰지 않고 여기에 둔다) |
| `scripts/` | 실행 스크립트 (정합, 학습, 시뮬/실물 평가, 분석) |
| `tests/` | pytest |
| `third_party/` | SO-101 MJCF (MuJoCo Menagerie) |
| `results/` | 결과 요약 (csv, md, 그림). `results/real_eval/*_dryrun*`, `trials_test*`는 시뮬 점검과 본 평가 전 시험 기록 |
| `data/real_eval/` | 실물 시행별 기록 npz 132개 (관절, 명령, 위치 숫자만. 사진 없음) |
| `data/c2_measured/` | C2 실측 원자료 |
| `docs/` | 한계, 판정 규칙, 배치 |
| `checkpoints/`, `runs/` | 작업 브랜치에는 없음. 체크포인트(BC 전체, PPO 최종본)는 브랜치 `topic-b-checkpoints` |

## 실행 순서

### 0. 환경 설치

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

### 1. 모델과 관절 기준 확인 (B-1)

```bash
.venv/bin/python -m pytest -q tests/test_joint_map.py              # 실물(deg, 0~100) <-> 시뮬(rad) 변환 테스트
.venv/bin/python -m mujoco.viewer --mjcf=third_party/robotstudio_so101/scene.xml   # 모델 보기 (선택)
```
저장소 파악 결과: [docs/B1_repo_survey.md](docs/B1_repo_survey.md)

### 2. 환경과 DR 확인 (B-2)

```bash
.venv/bin/python -m pytest -q tests/test_env.py                    # DR 범위/단위, 실패 판정 순서, 지연, 오프셋
.venv/bin/python scripts/check_scripted.py configs/dr/c0.yaml 20   # IK 규칙 정책으로 작업이 풀리는지 확인
.venv/bin/python scripts/check_scripted.py configs/dr/c1_guess.yaml 100
```
- 조건 선택: `SO101PickPlaceEnv("configs/dr/c1_guess.yaml")`. 작업/보상/판정 기준은 `configs/task.yaml`.
- `configs/dr/c2_measured.yaml`은 2026-12-02 실측값으로 채워졌다 (`scripts/build_c2.py`, 근거 자료 `data/c2_measured/`). 비어 있는 DR 설정으로 환경을 만들면 오류를 낸다.

### 캘리브레이션 (B-calib)

팀 공용 캘리브레이션 파일은 `configs/calibration/`에 있으며, 사용하려면 `~/.cache/huggingface/lerobot/calibration/robots/` 아래로 복사한다.
(리더 파일은 `.../calibration/teleoperators/` 아래)

```bash
mkdir -p ~/.cache/huggingface/lerobot/calibration
cp -R configs/calibration/robots configs/calibration/teleoperators ~/.cache/huggingface/lerobot/calibration/
```

| 팔 | id | 포트 (이 Mac) | 파일 |
|---|---|---|---|
| 팔로워 | `soreal_follower` | `/dev/tty.usbmodem5B901513581` | `configs/calibration/robots/so_follower/soreal_follower.json` |
| 리더 | `soreal_leader` | `/dev/tty.usbmodem5B910263121` | `configs/calibration/teleoperators/so_leader/soreal_leader.json` |

- 2026-12-01에 새로 캘리브레이션했다(기존 파일 없음). 이전에 다른 캘리브레이션으로 수집한 데이터와는 관절 기준이 다를 수 있다.
- 다시 캘리브레이션할 때 주의: "middle" 자세는 모양이 아니라 **각 관절의 양 끝 사이 가운데**다.
  한쪽 끝 근처에서 시작하면 범위 기록 중 값이 0/4095를 넘어가 잘못 저장된다(MIN 0 또는 MAX 4095가 보이면 Ctrl+C 후 다시).
- 포트 찾기: `.venv/bin/lerobot-find-port`
- 다시 캘리브레이션:
  ```bash
  .venv/bin/lerobot-calibrate --robot.type=so101_follower --robot.port=<팔로워 포트> --robot.id=soreal_follower
  .venv/bin/lerobot-calibrate --teleop.type=so101_leader --teleop.port=<리더 포트> --teleop.id=soreal_leader
  ```

### 관절 기준 실물 확인 (B-1 보완)

```bash
.venv/bin/python scripts/read_joints.py --label 자세1   # 팔로워 각도 읽기만 함 (토크 안 켬, 로봇 안 움직임)
```
토크를 끈 상태에서 손으로 자세를 잡고 읽어 `configs/joint_map.yaml`의 방향과 0점을 정했다(결과는 파일 주석 참고).

### 4. 정책 학습 (B-4)

```bash
.venv/bin/python scripts/train.py --cond C0 --seed 0 --timesteps 50000 --out checkpoints/_bench/C0_seed0   # 속도 측정
.venv/bin/python scripts/train.py --cond C0 --seed 0          # 2M 스텝 (configs/train.yaml)
.venv/bin/tensorboard --logdir runs                            # 학습 곡선, eval/c0_sim_success
.venv/bin/python scripts/diagnose.py --ckpt checkpoints/C0/seed0 --episodes 50   # 단계별 진단
```
체크포인트는 `checkpoints/{C0,C1,C2}/seed{n}/`(final.zip, vecnormalize.pkl, train_meta.json)에 저장되며 작업 브랜치에는 올리지 않는다 (공개본은 브랜치 `topic-b-checkpoints`).

#### BC 초기화 (B-4, PPO 시작점)

```bash
.venv/bin/python scripts/eval_scripted.py --episodes 200   # IK 정답 정책 조건별 성공률 -> results/ik_scripted_by_condition.csv
.venv/bin/python scripts/collect_demos.py                   # C0 IK 시연 (DART 노이즈) -> data/demos/c0_ik.npz (git 제외)
.venv/bin/python scripts/train_bc.py                        # BC -> checkpoints/BC (git 제외)
.venv/bin/python scripts/diagnose.py --ckpt checkpoints/BC --tag BC
.venv/bin/python scripts/train.py --cond C0 --seed 0        # configs/train.yaml init.checkpoint=checkpoints/BC 에서 시작
bash scripts/train_all.sh "C0 C1" "0 1 2"                    # 조건 x 시드 순차 학습
```
결과 요약: [results/b4_bc_ppo.md](results/b4_bc_ppo.md)

#### PPO v2 (2026-12-01, 상자 기준 v1에서 PPO가 BC보다 나빠져 수정)

- lr 3e-5, target_kl 0.01, clip 0.1
- 100k마다 **자기 조건 환경**의 랜덤 검증 위치 100회로 검증하고, 최고 시점(학습 시작 = BC 포함)을 `final.zip`으로 쓴다. 마지막 시점은 `last.zip`. 평가 격자 20곳은 최종 평가에만 쓴다.
- C1, C2는 DR 커리큘럼: 범위를 0에서 시작해 처음 50% 스텝 동안 목표 범위까지 선형으로 넓힌다.

```bash
.venv/bin/python scripts/train.py --cond C0sysid --seed 0   # 시드 1개 시험
.venv/bin/python scripts/train.py --cond C1 --seed 0
bash scripts/train_all.sh "C0sysid C1 C0raw" "0 1 2 3 4"
```

#### 주 비교: 조건별 BC (2026-12-01 결정. BC+PPO는 보조 결과)

```bash
.venv/bin/python scripts/collect_demos_cond.py --cond C1 --n-success 2900   # 조건 환경의 IK 성공 시연만 -> data/demos/C1_ik_success.npz
.venv/bin/python scripts/train_bc.py --demos data/demos/C1_ik_success.npz --out checkpoints/BCcond_C1/seed0 --seed 0
bash scripts/run_cond_bc.sh "C0raw C0sysid C1" 2900          # 위 과정 전체: 수집 -> BC 시드 5개 -> 평가 (results/sim_eval_bccond.csv)
.venv/bin/python scripts/analyze_selection_bias.py --cond C1  # 성공 시연의 선택 편향 확인
```
결과: [results/cond_bc.md](results/cond_bc.md), 한계 모음: [docs/limitations.md](docs/limitations.md)

### 5. 시뮬 평가 (B-5)

```bash
.venv/bin/python scripts/eval_sim.py --episodes 200   # 조건 C0raw/C0sysid/C1/C2 x 평가 환경 C0raw/C0/C1/C2 -> results/sim_eval.csv
.venv/bin/python scripts/eval_sim.py --conds C1 --envs C0 C1 --tag _C1   # 일부만 (병렬 실행용)
```
평가 환경: C0raw(기본 동역학), C0(정합, 실물에 가장 가까운 시뮬), C1(추측 DR, 참고), C2(실측 DR). C2 설정이 비어 있으면 그 환경과 C2 정책은 건너뛴다. 상자 기준 v1 결과: `results/sim_eval_box.csv`. 요약: [results/sim_eval.md](results/sim_eval.md)

### 3. 사전 정합 (B-3)

안전 장치(`envs/real_robot.py`, `configs/robot.yaml` safety):
- 비상정지: 실행 중 **터미널에서 아무 키나** 누르면 즉시 현재 자세를 유지하고 이후 명령을 멈춘다(토크는 유지, 팔이 떨어지지 않음).
  Ctrl+C도 같다. 끝낼 때는 팔을 받친 뒤 Enter를 눌러 토크를 끈다. 하드웨어 비상정지는 팔로워 12V 전원 분리(팔에 힘이 빠지므로 팔을 받칠 것).
- 토크 제한: 몸체 5관절 `Torque_Limit` 600/1000(RAM, 전원을 끄면 초기화), 그리퍼는 LeRobot 기본(Max_Torque 500, 보호 전류 250, 과부하 25%).
- 연결 시 토크를 켜기 전에 목표 위치를 현재 위치로 맞춰 팔이 튀지 않게 한다. 캘리브레이션이 파일과 다르면 진행하지 않는다.
- 명령마다 관절 범위(캘리브레이션 범위 안쪽 5°), 관절 속도(60°/s x speed), 파지점 반경 0.35 m 이하, 높이 1.1 cm 이상을 검사한다.
  궤적 전체를 실행 전에 같은 검사로 먼저 확인한다.

```bash
.venv/bin/python scripts/replay_compare.py --dry-run --speed 0.25        # 실물 대신 시뮬로 절차 검증 (로봇 안 움직임)
.venv/bin/python scripts/replay_compare.py --real --speed 0.25 --traj sine_seq   # 실물 첫 실행: 큐브 없이 25%
.venv/bin/python scripts/replay_compare.py --real --speed 0.5             # 이후 50%
```

### 6-0. 물체 검출 준비: ArUco (B-6)

- 규격: `configs/aruco.yaml` (DICT_4X4_50, 큐브 id 1 / 2.0 cm, 테이블 기준 id 0 / 5.0 cm, ChArUco 5x7 칸 3 cm)
- 인쇄: `docs/aruco/markers_A4.pdf`, `docs/aruco/charuco_A4.pdf` (실제 크기 100%로 인쇄, 페이지의 5 cm 눈금으로 확인)
- 배치(카메라 기반, 테이프 없음): [docs/workspace_layout.md](docs/workspace_layout.md)
- 상자 윗면 마커: DICT_4X4_50 id 1, 3.5 cm, 손으로 그림 (격자는 workspace_layout.md)
- macOS 카메라 권한: 시스템 설정 → 개인정보 보호 및 보안 → 카메라 → 스크립트를 실행하는 앱(Visual Studio Code 또는 터미널) 허용

```bash
.venv/bin/python scripts/make_aruco_sheets.py                    # 인쇄용 PDF 다시 만들기
.venv/bin/python scripts/calib_camera.py --camera 0 --seconds 40  # 렌즈 보정 -> configs/camera/intrinsics.yaml
# 인쇄 대신 화면에 띄울 때(화면 ChArUco는 빛번짐으로 해독 실패가 많아 체스판 사용). 칸 한 변을 자로 재서 m 단위로 넣는다
.venv/bin/python scripts/calib_camera.py --camera 0 --seconds 40 --delay 8 --square-m 0.0285 --pattern chessboard --voice   # 화면용 체스판 docs/aruco/chessboard_screen.png, 음성 안내
.venv/bin/python scripts/aruco_check.py --camera 0 --frames 300 --save results/aruco_check_cam0.json   # 검출률, 흔들림(mm)
```

#### 상자 윗면 무늬 검출 (B-6, 2026-12-01: 마커 대신)

```bash
.venv/bin/python scripts/topface_ref.py        # 기준 이미지: 상자를 세워 두고 윗면 꼭짓점 4개 클릭(A->B = 짧은 변) -> configs/topface/
.venv/bin/python scripts/topface_check.py      # 실시간 검출 화면, m: 90프레임 흔들림 측정 -> results/topface_jitter.json
```
결과: [results/topface_detector.md](results/topface_detector.md). `configs/aruco.yaml`의 `detector: aruco`로 마커 방식으로 되돌릴 수 있다.

#### 외부 보정, 배치, C2 실측 (B-6, 2026-12-02 갱신)

```bash
.venv/bin/python scripts/calib_place.py --dry-run                 # 시뮬 + 가상 카메라로 절차 검증
.venv/bin/python scripts/calib_place.py --real --speed 0.5        # 상자를 9곳에 놓고 화면 저장 (로봇 움직임, 처음에만 상자를 집게에 넣음)
.venv/bin/python scripts/calib_place_click.py --runs run2          # 저장 화면에서 꼭짓점 클릭 -> configs/camera/extrinsics.yaml, 기준 ref_ws*
.venv/bin/python scripts/calib_place.py --real --check             # 평가 세션 전 보정 점검 (한 곳)
.venv/bin/python scripts/place_overlay.py                         # 배치 화면 (±5 mm, ±5° 안이면 초록, 180° 돌려도 됨)
.venv/bin/python scripts/measure_detection.py                     # 10곳 배치 -> 흩어짐, 사람 배치 오차
.venv/bin/python scripts/measure_repeatability.py --real          # 관절 반복 10회 (로봇 움직임)
.venv/bin/python scripts/build_c2_provisional.py                  # (측정 전) 임시 C2 -> configs/dr/c2_provisional.yaml, 출처/재학습 기준: docs/c2_provisional.md
bash scripts/overnight_v3.sh C2prov                               # (측정 전) 임시 C2 v3 학습 (시드 10개) -> checkpoints/BCcond3_C2prov
.venv/bin/python scripts/build_c2.py                              # -> configs/dr/c2_measured.yaml
.venv/bin/python scripts/diag_kp_samples.py --cond C2prov         # kp DR 진단 (시연/검증 롤아웃에 실제 쓰인 kp, 게인 이중 곱 확인) -> results/diag_kp/ (--summarize)
# C2 재학습 판단: docs/c2_provisional.md 성능 기준 -> results/c2_retrain_check.md. DGX에서는 overnight_v3.sh와 같은 명령을 시드 병렬로 실행
bash scripts/run_cond_bc.sh "C2" 2900                             # C2 조건별 BC v2 (시드 10개)
bash scripts/overnight_v3.sh C2                                   # 또는 C2 v3 (실물 관측 방식 학습, 실물 평가를 v3로 할 때)
```
(쥔 채 검출하는 `calib_handeye.py`는 집게가 윗면을 가려 실물에서 쓰지 못했다.)

#### gap 주입 실험, 실물 평가, 분석 (B-6, B-7)

```bash
.venv/bin/python scripts/gap_injection.py --conds BCcond_C0raw --tag _C0raw   # 정합 시뮬에 gap 원인을 하나씩 주입 (조건별로 실행)
.venv/bin/python scripts/gap_injection.py --summarize                          # -> results/gap_injection.md
.venv/bin/python scripts/eval_obs_pipeline.py --conds BCcond_C0sysid --tag _C0sysid  # 실물 관측 방식(지연/가림/쥔 뒤 파지점) 재현 평가
.venv/bin/python scripts/eval_obs_pipeline.py --summarize                      # -> results/obs_pipeline.md
bash scripts/overnight_v3.sh                                                   # v3: 실물 관측 방식으로 학생 학습 (BCcond3_*, 시드 10개) -> results/bccond_v3_summary.md
.venv/bin/python scripts/eval_real.py --dry-run                                # 실물용 제어 루프를 시뮬에 연결해 절차 검증
.venv/bin/python scripts/eval_real.py --dry-run --rehearse --policy-prefix BCcond3 --conds C0raw C0sysid C1 C2prov --positions 7 13 \
    --tag _rehearsal --inject-estop 2 120 --answers "" "" r "f grasp" s   # 리허설: 터미널 확인/라벨 수정/비상정지 경로 (가짜 카메라 = 실물 관측 규칙)
.venv/bin/python scripts/eval_real.py --real --conds C0sysid --positions 7 12  # 첫 실물 시험 (실행 전 설명/확인)
.venv/bin/python scripts/build_gripper_map.py --contact                            # 집게 보정표 v2 (접촉 포화) -> configs/gripper_map_v2.yaml. 12/2 본 평가는 v1(gripper_map.yaml)
# --- 12/3 v2 보정표 재평가 (실행·판정·해석 규칙은 결과를 보기 전에 docs/success_rule.md 12/3 절에 고정) ---
# 결과 화면의 r, q는 쓰지 않는다 (기록 없이 사라짐). 비상정지는 Enter로 기록 후 --round 2. 시작 전 팔꿈치 24도 경유가 모든 시행에 들어간다 (start_elbow_deg 열)
.venv/bin/python scripts/place_overlay.py --pos 12                             # 사전 점검(카메라만, 팔 안 움직임): 윤곽/목표 사각형이 테이블과 맞는지, 상자가 초록으로 잡히는지
.venv/bin/python scripts/calib_place.py --real --check                         # 보정 점검 (팔 움직임, 약 3분, 4 mm 이하면 진행) -> results/calib_checks.json
.venv/bin/python scripts/eval_real.py --real --policy-prefix BCcond3 --conds C0sysid --positions 12 17 --grip-map configs/gripper_map_v2.yaml --tag _v2check  # 경로 확인 2시행 (표에 넣지 않음)
.venv/bin/python scripts/inspect_real_trials.py --csv results/real_eval/trials_v2check.csv   # 쥔 뒤 실물 5~8도 / 보정 16.9~17.1도인지 확인
.venv/bin/python scripts/eval_real.py --real --policy-prefix BCcond3 --conds C1 C2 --positions 0 2 4 6 8 10 12 14 16 18 --grip-map configs/gripper_map_v2.yaml --tag _v2  # 짝수 10곳, C1(같은 세션 대조)과 C2를 위치마다 섞어서. C1을 빼려면 --conds C2
.venv/bin/python scripts/eval_real.py --real --policy-prefix BCcond3 --conds C2 --positions 1 3 5 7 9 11 13 15 17 19 --grip-map configs/gripper_map_v2.yaml --tag _v2     # C2 홀수 10곳 (C2는 결과와 무관하게 20곳 고정)
.venv/bin/python scripts/rejudge_real.py --csv results/real_eval/trials_v2.csv                                   # 판정 (실물 집게 15.83도 = v1 환산 21도, 보정표와 무관) -> rejudge_v2.csv
.venv/bin/python scripts/analyze_real.py --csv results/real_eval/trials_v2.csv --out results/real_eval/summary_v2  # 표 2: 12/3 세션 안에서만 검정
.venv/bin/python scripts/success_rule_sensitivity.py --csv results/real_eval/trials_v2.csv                        # -> success_rule_sensitivity_v2.md (12/2 표를 덮어쓰지 않음)
.venv/bin/python scripts/eval_real.py --real --policy-prefix BCcond3 --conds C0raw C0sysid --positions 0 4 8 12 16 --grip-map configs/gripper_map_v2.yaml --tag _v2c0  # C0 기준점 (C1·C2 결과를 본 뒤 추가한 대조군)
.venv/bin/python scripts/rejudge_real.py --csv results/real_eval/trials_v2c0.csv                                 # -> rejudge_v2c0.csv
.venv/bin/python scripts/calib_place.py --real --check --check-regrasp         # 세션 전후 보정 점검 (로봇이 다시 집은 상자로 판정)
.venv/bin/python scripts/compare_sessions.py                                   # 12/2 대 12/3: 같은 위치끼리 나란히 + 집게 지표 -> results/real_eval/session_compare.md
.venv/bin/python scripts/summarize_1203.py                                     # 12/3 세션 표 (C0 기준점 포함, 치우침 보정 있음/없음) -> results/real_eval/session_1203.md
.venv/bin/python scripts/plot_real_failures.py                                 # 보고서 그림: 실패 유형, 놓은 순간 위치 오차
.venv/bin/python scripts/eval_epoch_c2env.py --jobs 8                          # 시뮬: 고른 에폭 대 60에폭, 최종 정책의 C2 환경 평가 -> results/epoch_c2env.md
# 정책 체크포인트(BC 전체, PPO 최종본)는 독립 브랜치 topic-b-checkpoints: git fetch origin topic-b-checkpoints && git archive origin/topic-b-checkpoints checkpoints | tar x
.venv/bin/python scripts/merge_final_trials.py                                 # (원자료 묶음, session 열 포함. 조건 간 검정에는 쓰지 않음) -> trials_final.csv
.venv/bin/python scripts/sim_held_offset.py --conds BCcond3_C2 --tag _C2        # 시뮬: 쥔 동안 집게 읽음값 오차 민감도 (시드 10개) -> results/held_offset_C2.csv
.venv/bin/python scripts/eval_sim_release_rule.py --conds BCcond3_C2 --tag _C2  # 시뮬: 실물과 같은 21도 놓기 규칙으로 평가 -> results/sim_release_rule_C2.csv
.venv/bin/python scripts/rejudge_real.py --csv results/real_eval/trials.csv      # 21도 규칙 재판정 -> rejudge.csv (analyze_real.py가 사용)
.venv/bin/python scripts/eval_real.py --real                                   # 본 평가 (v3 정책: --policy-prefix BCcond3)
# 본 평가 (4조건 x 20곳, 이어하기 가능) -> results/real_eval/trials.csv
.venv/bin/python scripts/analyze_real.py                                       # Wilson CI, Fisher 검정, 실패 유형 -> results/real_eval/summary.md/.png
                                                                               #  + 시뮬 vs 실물 표/그래프 summary_sim_vs_real.md/.png (실물 기록이 없으면 실물 칸 비움)
```
한계: [results/c2_measurement_limits.md](results/c2_measurement_limits.md), 전체: [docs/limitations.md](docs/limitations.md)

시뮬의 가림 계산은 `configs/camera/extrinsics.yaml`(12/3 재보정)을 읽는다. 12/2까지의 시뮬 수치를 똑같이 다시 내려면 `extrinsics_1202.yaml`을 써야 한다.
