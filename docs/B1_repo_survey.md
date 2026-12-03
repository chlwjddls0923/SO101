# B-1 저장소 파악 결과 (2026-12-01)

## 시작 시점 상태
- 작업 폴더(`so101/`)에는 작업 지시서만 있었다. 기존 MuJoCo 환경, SO-101 MJCF, LeRobot 설정은 없었다.
- 원격 레포 `chlwjddls0923/SO101`은 비어 있었다(커밋 0개).
- 기존 LeRobot 캘리브레이션 파일: 이 Mac, 팀원 노트북, 팀 톡방 어디에도 없음 → B-calib에서 새로 캘리브레이션.

## 실행 환경
- Apple M4 (10코어, 16 GB), CUDA 없음. 학습은 CPU(SubprocVecEnv)로 한다.
- Python 3.11 venv. 버전은 `requirements.txt` 참고.

## SO-101 모델
- MuJoCo Menagerie `robotstudio_so101` (commit 79a68d4, 2026-11-27)을 `third_party/robotstudio_so101/`에 복사.
- TheRobotStudio `so101_new_calib.xml` 기반. LeRobot의 새 캘리브레이션 방식(각 관절 범위의 중앙 = 0)에 맞춘 모델이다.
- 관절 이름이 LeRobot과 같다: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper.
- 액추에이터: position, kp=998.22, kv=2.731, forcerange ±2.94. 모델 주석에 따르면 서보 P 게인 16을 가정한 값이고,
  LeRobot 0.4.4 `SOFollower.configure()`도 P_Coefficient=16으로 설정한다.
- 관절이 모두 0이면 팔이 +x 방향으로 뻗는다(그리퍼 끝 위치 0.39, 0, 0.25 m). 작업 공간은 로봇 앞쪽 +x로 잡았다.
- 그리퍼 관절: 0 근처에서 닫히고 값이 클수록 열린다(범위 −0.17 ~ 1.75 rad). 2.5 cm 큐브는 약 0.15 rad에서 잡힌다.

## 관절 기준 (실물 vs 시뮬)
- LeRobot 0.4.4 `so101_follower`(`use_degrees=True`): 몸체 5관절은 도(deg) 단위이고 0 = 캘리브레이션 범위 중앙.
  그리퍼는 0~100(RANGE_0_100).
- 시뮬은 rad 단위이고 0점은 같은 기준(new calib)으로 가정한다.
- 변환: `envs/joint_map.py` + `configs/joint_map.yaml` (관절별 sign, offset_deg, 그리퍼 선형 사상).
  기본값은 sign=+1, offset=0이다. **회전 방향과 0점은 캘리브레이션 후 실물에서 확인해 확정해야 한다(TBD).**
- 테스트: `tests/test_joint_map.py` (왕복 변환, 기본값 단위 변환).
