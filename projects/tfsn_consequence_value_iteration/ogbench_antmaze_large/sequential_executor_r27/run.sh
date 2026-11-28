#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-help}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../../.." && pwd)"
TRAIN_PYTHON="${R27_TRAIN_PYTHON:-/home/ai_diagnosis/SG/.venv/bin/python}"
EXPORT_PYTHON="${R27_EXPORT_PYTHON:-/home/ai_diagnosis/anaconda3/envs/e344-ogbench/bin/python}"
DEVICE="${DEVICE:-cuda}"
VENDOR="${OGBENCH_VENDOR:-/home/ai_diagnosis/SG/sn/third_party/ogbench-e344-v1.2.1}"
IMPLS="${OGBENCH_IMPLS_ROOT:-$VENDOR/impls}"
SN_ROOT="${SN_ROOT:-/home/ai_diagnosis/SG/sn}"
DATASET_DIR="${OGBENCH_DATASET_DIR:-/home/ai_diagnosis/SG/sn/datasets/ogbench}"
PARENT="$ROOT/projects/tfsn_consequence_value_iteration/ogbench_antmaze_large"
PROTOCOL="$HERE/protocol.json"
DEVELOPMENT="$PARENT/DEVELOPMENT_PROTOCOL.json"
AUDIT_PROTOCOL="$PARENT/EXECUTOR_ADAPTIVE_REACH_AUDIT_PROTOCOL.json"
EXECUTOR_RECORD="$ROOT/projects/tfsn_consequence_value_iteration/results/ogbench_antmaze_large_r18/executor/seed0/executor.json"
SIGMA_FREEZE="$PARENT/outcome_executor_r24/SIGMA_FREEZE_V3.json"
R21_ROOT="$ROOT/projects/tfsn_consequence_value_iteration/results/ogbench_antmaze_large_r18/executor/seed0/adaptive_reach_audit_r21"
R21_BANK="$R21_ROOT/bank.npz"
R21_META="$R21_ROOT/bank.json"
TRAIN_DATASET="$DATASET_DIR/antmaze-large-navigate-v0.npz"
VALIDATION="$DATASET_DIR/antmaze-large-navigate-v0-val.npz"
DATASET_AUDIT="$ROOT/projects/tfsn_consequence_value_iteration/results/ogbench_antmaze_large_r18/audit/dataset.json"
BASE_ACTOR="$HERE/artifacts/frozen_crl_actor.npz"
TRAINING_BANK="$HERE/artifacts/recorded_transition_bank.npz"
TRAINING_BANK_META="$HERE/artifacts/recorded_transition_bank.json"
PREFLIGHT="$HERE/artifacts/preflight.json"
OUTPUT="$ROOT/projects/tfsn_consequence_value_iteration/results/ogbench_antmaze_large_r27_sequential_executor/seed42"
CHECKPOINTS="$OUTPUT/checkpoints"
CHECKPOINT_NAME="SequentialResidualOGBenchAntMazeLarge"

export PYTHONPATH="$IMPLS:$VENDOR:$ROOT:$SN_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OGBENCH_IMPLS_ROOT="$IMPLS"
export OGBENCH_DATASET_DIR="$DATASET_DIR"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/r27-matplotlib}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
unset MUJOCO_GL

requested=(500000 1000000 1500000 2000000 2500000)
actual=(502400 1008000 1520000 2032000 2544000)

export_actor() {
  mkdir -p "$HERE/artifacts"
  JAX_PLATFORMS=cpu "$EXPORT_PYTHON" -m projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.sequential_executor_r27.export_crl_actor \
    --protocol "$PROTOCOL" --executor-record "$EXECUTOR_RECORD" \
    --train-dataset "$TRAIN_DATASET" --r21-bank "$R21_BANK" --output "$BASE_ACTOR"
}

prepare_bank() {
  mkdir -p "$HERE/artifacts"
  "$TRAIN_PYTHON" -m projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.sequential_executor_r27.prepare_bank \
    --protocol "$PROTOCOL" --dataset-audit "$DATASET_AUDIT" \
    --training-dataset "$TRAIN_DATASET" --output "$TRAINING_BANK" \
    --metadata "$TRAINING_BANK_META"
}

compile() {
  "$TRAIN_PYTHON" -m json.tool "$PROTOCOL" >/dev/null
  "$TRAIN_PYTHON" -m py_compile "$HERE"/*.py
  bash -n "$HERE/run.sh"
  "$TRAIN_PYTHON" -m unittest \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.sequential_executor_r27.test_r27
}

verify() {
  [[ -f "$BASE_ACTOR" ]] || export_actor
  [[ -f "$TRAINING_BANK" ]] || prepare_bank
  compile
  "$TRAIN_PYTHON" -m projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.sequential_executor_r27.verify \
    --protocol "$PROTOCOL" --development-protocol "$DEVELOPMENT" \
    --audit-protocol "$AUDIT_PROTOCOL" --executor-record "$EXECUTOR_RECORD" \
    --sigma-freeze "$SIGMA_FREEZE" --training-bank "$TRAINING_BANK" \
    --r21-bank "$R21_BANK" --base-actor "$BASE_ACTOR" --output "$PREFLIGHT"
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
      echo "Audit the preceding R27 curriculum stage first." >&2
      exit 2
    }
    args+=(--resume-checkpoint "$(checkpoint_path "$prior")")
  fi
  "$TRAIN_PYTHON" -m projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.sequential_executor_r27.train "${args[@]}"
}

audit_stage() {
  local stage="$1"
  verify
  local training_summary
  training_summary="$(summary_path "$stage")"
  [[ -f "$training_summary" ]] || {
    echo "R27 stage $((stage + 1)) has not completed training; missing $training_summary" >&2
    echo "Run the matching train-stage command before its audit command." >&2
    exit 2
  }
  "$TRAIN_PYTHON" -m projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.sequential_executor_r27.audit \
    --protocol "$PROTOCOL" --development-protocol "$DEVELOPMENT" \
    --training-summary "$training_summary" --training-bank "$TRAINING_BANK" \
    --base-actor "$BASE_ACTOR" --r21-bank "$R21_BANK" --r21-bank-meta "$R21_META" \
    --validation "$VALIDATION" --output "$(audit_path "$stage")" --device "$DEVICE"
}

case "$MODE" in
  export-actor) export_actor ;;
  prepare-bank) prepare_bank ;;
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
    echo "Usage: $0 {export-actor|prepare-bank|compile|verify|train-stage1-500k|audit-stage1-500k|train-stage2-1m|audit-stage2-1m|train-stage3-1p5m|audit-stage3-1p5m|train-stage4-2m|audit-stage4-2m|train-stage5-2p5m|audit-stage5-2p5m|status}" >&2
    exit 2
    ;;
esac
