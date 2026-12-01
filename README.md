# SO:Real 주제 B: Sim-to-Real Gap 측정과 보정 (MuJoCo, SO-101)

MuJoCo에서 PPO로 학습한 pick and place 정책을 실물 SO-101로 zero-shot 이전했을 때의 성공률 하락을 측정하고,
도메인 랜덤화(DR) 조건 C0(없음) / C1(추측 범위) / C2(주제 A 실측 분포)를 비교한다.
작업 지시서: [topicB_sim2real_plan.md](topicB_sim2real_plan.md)

## 폴더 구조

| 경로 | 내용 |
|---|---|
| `envs/` | Gymnasium 환경, DR, 실패 판정, 관절 변환, 정책 로더 |
| `configs/` | 작업/DR/학습/로봇/평가 위치 설정 (값은 코드에 쓰지 않고 여기에 둔다) |
| `scripts/` | 실행 스크립트 (정합, 학습, 시뮬/실물 평가, 분석) |
| `tests/` | pytest |
| `third_party/` | SO-101 MJCF (MuJoCo Menagerie) |
| `results/` | 결과 요약 (csv, md) |
| `checkpoints/`, `runs/` | 학습 체크포인트, 텐서보드 로그 (git 제외, 로컬에만 있음) |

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
- `configs/dr/c2_measured.yaml`은 주제 A 데이터가 들어오기 전까지 비어 있고, 그 상태로 C2를 쓰면 오류를 낸다.
