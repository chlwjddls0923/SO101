#!/usr/bin/env bash
# 2026-12-02 밤 (사용자 수면 중, 로봇 없음): 시뮬 검증 3가지를 순서대로
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
echo "[1] 관측 파이프라인 재현 $(date '+%H:%M')"
for c in C0raw C0sysid C1; do .venv/bin/python scripts/eval_obs_pipeline.py --conds BCcond_$c --reps 3 --tag _$c > logs/obs_$c.log 2>&1 & done; wait
.venv/bin/python scripts/eval_obs_pipeline.py --summarize 2>&1 | grep -v Warn
echo "[2] gap 조합 주입 $(date '+%H:%M')"
for c in C0raw C0sysid C1; do .venv/bin/python scripts/gap_injection.py --combos --conds BCcond_$c --reps 3 --tag _$c > logs/gapcombo_$c.log 2>&1 & done; wait
.venv/bin/python scripts/gap_injection.py --combos --summarize 2>&1 | grep -v Warn
echo "[3] PPO 보조 C1 시드 1~4 $(date '+%H:%M')"
bash scripts/train_all.sh "C1" "1 2 3 4"
.venv/bin/python scripts/eval_sim.py --conds C1 --envs C0raw C0 C1 --episodes 200 --tag _ppo_v2_C1 2>&1 | grep -v Warn
echo "[끝] $(date '+%H:%M')"
