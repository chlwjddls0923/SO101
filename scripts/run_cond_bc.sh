#!/usr/bin/env bash
# 주 비교: 조건별 BC. 각 조건 환경에서 IK 성공 시연만 같은 개수로 모아 BC 학습 (시드 5개), 시뮬 평가.
# 예: bash scripts/run_cond_bc.sh "C0raw C0sysid C1" 2900
set -euo pipefail
cd "$(dirname "$0")/.."
CONDS=${1:-"C0raw C0sysid C1"}
NSUCC=${2:-2900}
mkdir -p logs
for c in $CONDS; do   # 수집은 조건별로 병렬
  [ -f "data/demos/${c}_ik_success.npz" ] && { echo "[skip] demos $c"; continue; }
  .venv/bin/python scripts/collect_demos_cond.py --cond "$c" --n-success "$NSUCC" --max-attempts 20000 > "logs/demos_${c}.log" 2>&1 &
done
wait
for c in $CONDS; do tail -1 "logs/demos_${c}.log" 2>/dev/null || true; done
for c in $CONDS; do
  for s in 0 1 2 3 4; do
    out="checkpoints/BCcond_${c}/seed${s}"
    [ -f "$out/final.zip" ] && continue
    .venv/bin/python scripts/train_bc.py --demos "data/demos/${c}_ik_success.npz" --out "$out" --seed "$s" 2>&1 | grep -v Warn | tail -1
  done
done
.venv/bin/python scripts/eval_sim.py --conds $(for c in $CONDS; do printf "BCcond_%s " "$c"; done) --envs C0raw C0 C1 --episodes 200 --tag _bccond 2>&1 | grep -v Warn
