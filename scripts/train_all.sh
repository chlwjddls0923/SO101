#!/usr/bin/env bash
# 조건 x 시드 순차 학습. 예: bash scripts/train_all.sh "C0 C1" "0 1 2"
set -euo pipefail
cd "$(dirname "$0")/.."
CONDS=${1:-"C0sysid C1 C2"}
SEEDS=${2:-"0 1 2 3 4"}
for c in $CONDS; do
  for s in $SEEDS; do
    if [ -f "checkpoints/$c/seed$s/final.zip" ]; then echo "[skip] $c seed$s (이미 있음)"; continue; fi
    echo "[train] $c seed$s $(date '+%F %T')"
    .venv/bin/python scripts/train.py --cond "$c" --seed "$s" 2>&1 | grep -v Warning > "results/train_${c}_seed${s}.log"
    grep -E '"steps_per_s"|"wall_s"' "results/train_${c}_seed${s}.log" | tr -d '\n'; echo
  done
done
