#!/usr/bin/env bash
# 주 비교: 조건별 BC (v2, 2026-12-01).
# 조건마다(병렬): 그 조건 환경에서 비대칭 교사(참값 상태) IK 성공 시연 NSUCC개 수집 -> BC 시드 SEEDS개
#   (에폭 선택 = 자기 조건 환경 랜덤 검증 위치 100회 롤아웃 최고) -> 평가 격자 C0raw / C0 / C1 각 200회
# 예: bash scripts/run_cond_bc.sh "C0raw C0sysid C1" 2900 "0 1 2 3 4 5 6 7 8 9"
set -euo pipefail
cd "$(dirname "$0")/.."
CONDS=${1:-"C0raw C0sysid C1"}
NSUCC=${2:-2900}
SEEDS=${3:-"0 1 2 3 4 5 6 7 8 9"}
mkdir -p logs
pipeline() {
  local c=$1
  [ -f "data/demos/${c}_ik_success.npz" ] || \
    .venv/bin/python scripts/collect_demos_cond.py --cond "$c" --n-success "$NSUCC" --max-attempts 20000 --teacher privileged > "logs/demos_${c}.log" 2>&1
  tail -1 "logs/demos_${c}.log"
  for s in $SEEDS; do
    out="checkpoints/BCcond_${c}/seed${s}"
    [ -f "$out/final.zip" ] && continue
    .venv/bin/python scripts/train_bc.py --demos "data/demos/${c}_ik_success.npz" --out "$out" --seed "$s" --cond "$c" \
      > "logs/bc_${c}_seed${s}.log" 2>&1
    echo "[$c seed$s] $(tail -1 "logs/bc_${c}_seed${s}.log" | .venv/bin/python -c 'import json,sys; m=json.loads(sys.stdin.read()); print(m["selected"], m["wall_s"])')"
  done
}
for c in $CONDS; do pipeline "$c" & done
wait
.venv/bin/python scripts/eval_sim.py --conds $(for c in $CONDS; do printf "BCcond_%s " "$c"; done) --envs C0raw C0 C1 C2 --episodes 200 --tag "_bccond_$(echo $CONDS | tr " " "_")" 2>&1 | grep -v Warn
