#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-help}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../../.." && pwd)"
PYTHON="${R28_PYTHON:-/home/ai_diagnosis/SG/.venv/bin/python}"
DEVICE="${DEVICE:-cuda}"
VENDOR="${OGBENCH_VENDOR:-/home/ai_diagnosis/SG/sn/third_party/ogbench-e344-v1.2.1}"
IMPLS="${OGBENCH_IMPLS_ROOT:-$VENDOR/impls}"
PARENT="$ROOT/projects/tfsn_consequence_value_iteration/ogbench_antmaze_large"
R27="$PARENT/sequential_executor_r27"
PROTOCOL="$HERE/protocol.json"
DEVELOPMENT="$PARENT/DEVELOPMENT_PROTOCOL.json"
AUDIT_PROTOCOL="$PARENT/EXECUTOR_ADAPTIVE_REACH_AUDIT_PROTOCOL.json"
EXECUTOR_RECORD="$ROOT/projects/tfsn_consequence_value_iteration/results/ogbench_antmaze_large_r18/executor/seed0/executor.json"
SIGMA_FREEZE="$PARENT/outcome_executor_r24/SIGMA_FREEZE_V3.json"
R21_ROOT="$ROOT/projects/tfsn_consequence_value_iteration/results/ogbench_antmaze_large_r18/executor/seed0/adaptive_reach_audit_r21"
R21_BANK="$R21_ROOT/bank.npz"
R21_META="$R21_ROOT/bank.json"
VALIDATION="/home/ai_diagnosis/SG/sn/datasets/ogbench/antmaze-large-navigate-v0-val.npz"
BASE_ACTOR="$R27/artifacts/frozen_crl_actor.npz"
TRAINING_BANK="$R27/artifacts/recorded_transition_bank.npz"
R27_TRAINING="$ROOT/projects/tfsn_consequence_value_iteration/results/ogbench_antmaze_large_r27_sequential_executor/seed42/training_summary_502400_steps.json"
R27_AUDIT="$ROOT/projects/tfsn_consequence_value_iteration/results/ogbench_antmaze_large_r27_sequential_executor/seed42/audit_502400_steps.json"
PREFLIGHT="$HERE/artifacts/preflight.json"
OUTPUT="$ROOT/projects/tfsn_consequence_value_iteration/results/ogbench_antmaze_large_r28_exact_hindsight_residual/seed42"
CHECKPOINTS="$OUTPUT/checkpoints"
CHECKPOINT_NAME="SequentialExactHERResidualOGBenchAntMazeLarge"

export PYTHONPATH="$IMPLS:$VENDOR:$ROOT:/home/ai_diagnosis/SG/sn${PYTHONPATH:+:$PYTHONPATH}"
export OGBENCH_IMPLS_ROOT="$IMPLS"
export OGBENCH_DATASET_DIR="/home/ai_diagnosis/SG/sn/datasets/ogbench"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/r28-matplotlib}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
unset MUJOCO_GL

requested=(500000 1000000 1500000 2000000 2500000)
actual=(502400 1008000 1520000 2032000 2544000)

compile() {
  "$PYTHON" -m json.tool "$PROTOCOL" >/dev/null
  "$PYTHON" -m py_compile "$HERE"/*.py
  bash -n "$HERE/run.sh"
  "$PYTHON" -m unittest \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.sequential_executor_r28.test_r28
}

verify() {
  [[ -f "$BASE_ACTOR" ]] || { echo "Prepare the frozen R27 CRL actor first." >&2; exit 2; }
  [[ -f "$TRAINING_BANK" ]] || { echo "Prepare the frozen R27 recorded-transition bank first." >&2; exit 2; }
  compile
  mkdir -p "$HERE/artifacts"
  "$PYTHON" -m projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.sequential_executor_r28.verify \
    --protocol "$PROTOCOL" --development-protocol "$DEVELOPMENT" \
    --audit-protocol "$AUDIT_PROTOCOL" --executor-record "$EXECUTOR_RECORD" \
    --sigma-freeze "$SIGMA_FREEZE" --training-bank "$TRAINING_BANK" \
    --r21-bank "$R21_BANK" --base-actor "$BASE_ACTOR" \
    --r27-protocol "$R27/protocol.json" --r27-training-summary "$R27_TRAINING" \
    --r27-audit "$R27_AUDIT" --output "$PREFLIGHT"
}

checkpoint_path() {
  local stage="$1"
  echo "$CHECKPOINTS/${CHECKPOINT_NAME}_${actual[$stage]}_steps.zip"
}

summary_path() {
  local stage="$1"
  echo "$OUTPUT/training_summary_${actual[$stage]}_steps.json"
}

audit_path() {
  local stage="$1"
  echo "$OUTPUT/audit_${actual[$stage]}_steps.json"
}

train_stage() {
  local stage="$1"
  verify
  local args=(
    --protocol "$PROTOCOL" --sigma-freeze "$SIGMA_FREEZE"
    --training-bank "$TRAINING_BANK" --base-actor "$BASE_ACTOR"
    --output "$OUTPUT" --requested-target-steps "${requested[$stage]}" --device "$DEVICE"
  )
  if (( stage > 0 )); then
    local prior=$((stage - 1))
    [[ -f "$(audit_path "$prior")" ]] || {
      echo "Audit the preceding R28 curriculum stage first." >&2
      exit 2
    }
    args+=(--resume-checkpoint "$(checkpoint_path "$prior")")
  fi
  "$PYTHON" -m projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.sequential_executor_r28.train "${args[@]}"
}

audit_stage() {
  local stage="$1"
  verify
  local training_summary
  training_summary="$(summary_path "$stage")"
  [[ -f "$training_summary" ]] || {
    echo "R28 stage $((stage + 1)) has not completed training; missing $training_summary" >&2
    exit 2
  }
  "$PYTHON" -m projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.sequential_executor_r27.audit \
    --protocol "$PROTOCOL" --development-protocol "$DEVELOPMENT" \
    --training-summary "$training_summary" --training-bank "$TRAINING_BANK" \
    --base-actor "$BASE_ACTOR" --r21-bank "$R21_BANK" --r21-bank-meta "$R21_META" \
    --validation "$VALIDATION" --output "$(audit_path "$stage")" --device "$DEVICE"
}

case "$MODE" in
  compile) compile ;;
  verify) verify ;;
  train-stage1-500k) train_stage 0 ;;
  audit-stage1-500k) audit_stage 0 ;;
  train-stage2-1m) train_stage 1 ;;
  audit-stage2-1m) audit_stage 1 ;;
  train-stage3-1p5m) train_stage 2 ;;
  audit-stage3-1p5m) audit_stage 2 ;;
  train-stage4-2m) train_stage 3 ;;
  audit-stage4-2m) audit_stage 3 ;;
  train-stage5-2p5m) train_stage 4 ;;
  audit-stage5-2p5m) audit_stage 4 ;;
  status)
    find "$OUTPUT" -maxdepth 2 -type f \( -name 'training_summary_*.json' -o -name 'audit_*.json' \) -print 2>/dev/null | sort
    ;;
  *)
    echo "Usage: $0 {compile|verify|train-stage1-500k|audit-stage1-500k|train-stage2-1m|audit-stage2-1m|train-stage3-1p5m|audit-stage3-1p5m|train-stage4-2m|audit-stage4-2m|train-stage5-2p5m|audit-stage5-2p5m|status}" >&2
    exit 2
    ;;
esac
