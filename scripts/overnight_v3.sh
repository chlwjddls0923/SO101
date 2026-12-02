#!/usr/bin/env bash
# 조건별 BC v3 (2026-12-02 새벽): 학생 관측을 실물 관측 방식(검출 지연 + 카메라 가림 시 마지막 값 + 쥔 뒤 파지점)으로 학습.
# v2(checkpoints/BCcond_*)는 그대로 두고 checkpoints/BCcond3_*에 저장. 세 조건 같은 방식 -> 비교 공정성 유지.
# 사용: bash scripts/overnight_v3.sh [조건들]  (기본 "C0raw C0sysid C1", C2: bash scripts/overnight_v3.sh C2)
set -uo pipefail
CONDS=${1:-"C0raw C0sysid C1"}
cd "$(dirname "$0")/.."
mkdir -p logs
pipeline() {
  local c=$1
  local demos="data/demos/${c}_ik_success_pipe.npz"
  [ -f "$demos" ] || .venv/bin/python scripts/collect_demos_cond.py --cond "$c" --n-success 2900 --max-attempts 20000 \
      --teacher privileged --obs-pipeline --out "$demos" > "logs/demos3_${c}.log" 2>&1
  tail -1 "logs/demos3_${c}.log"
  for s in 0 1 2 3 4 5 6 7 8 9; do
    out="checkpoints/BCcond3_${c}/seed${s}"
    [ -f "$out/final.zip" ] && continue
    .venv/bin/python scripts/train_bc.py --demos "$demos" --out "$out" --seed "$s" --cond "$c" --obs-pipeline > "logs/bc3_${c}_seed${s}.log" 2>&1
    echo "[$c seed$s] $(tail -1 "logs/bc3_${c}_seed${s}.log" | .venv/bin/python -c 'import json,sys; m=json.loads(sys.stdin.read()); print(m["selected"], m["wall_s"])')"
  done
  .venv/bin/python scripts/eval_obs_pipeline.py --conds "BCcond3_${c}" --reps 3 --tag "_v3_${c}" > "logs/obs3_${c}.log" 2>&1
}
echo "[시작] $(date '+%H:%M')"
for c in $CONDS; do pipeline "$c" & done
wait
.venv/bin/python scripts/eval_obs_pipeline.py --summarize 2>&1 | grep -v Warn
.venv/bin/python scripts/eval_sim.py --conds $(for c in $CONDS; do printf "BCcond3_%s " "$c"; done) --envs ${EVAL_ENVS:-C0raw C0 C1 C2 C2prov} --episodes 200 --tag "_bccond_v3_$(echo $CONDS | tr " " "_")" 2>&1 | grep -v Warn | tail -3
echo "[끝] $(date '+%H:%M')"
