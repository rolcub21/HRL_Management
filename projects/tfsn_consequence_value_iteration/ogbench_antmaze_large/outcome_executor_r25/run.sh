#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-help}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../../.." && pwd)"
TRAIN_PYTHON="${R25_TRAIN_PYTHON:-/home/ai_diagnosis/SG/.venv/bin/python}"
DEVICE="${DEVICE:-cuda}"
VENDOR="${OGBENCH_VENDOR:-/home/ai_diagnosis/SG/sn/third_party/ogbench-e344-v1.2.1}"
IMPLS="${OGBENCH_IMPLS_ROOT:-$VENDOR/impls}"
SN_ROOT="${SN_ROOT:-/home/ai_diagnosis/SG/sn}"
DATASET_DIR="${OGBENCH_DATASET_DIR:-/home/ai_diagnosis/SG/sn/datasets/ogbench}"
PARENT="$ROOT/projects/tfsn_consequence_value_iteration/ogbench_antmaze_large"
R24="$PARENT/outcome_executor_r24"
PROTOCOL="$HERE/protocol.json"
SIGMA_FREEZE="$R24/SIGMA_FREEZE_V3.json"
TRAINING_BANK="$R24/artifacts/empirical_reach_bank.npz"
DEVELOPMENT_PROTOCOL="$PARENT/DEVELOPMENT_PROTOCOL.json"
VALIDATION_DATASET="$DATASET_DIR/antmaze-large-navigate-v0-val.npz"
PREFLIGHT="$HERE/preflight.json"
R21_ROOT="$ROOT/projects/tfsn_consequence_value_iteration/results/ogbench_antmaze_large_r18/executor/seed0/adaptive_reach_audit_r21"
R21_BANK="$R21_ROOT/bank.npz"
R21_BANK_META="$R21_ROOT/bank.json"
OUTPUT="$ROOT/projects/tfsn_consequence_value_iteration/results/ogbench_antmaze_large_r25_potential_executor/seed42"
CHECKPOINTS="$OUTPUT/checkpoints"
CHECKPOINT_NAME="PotentialShapedOGBenchAntMazeLarge"

export PYTHONPATH="$IMPLS:$VENDOR:$ROOT:$SN_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OGBENCH_IMPLS_ROOT="$IMPLS"
export OGBENCH_DATASET_DIR="$DATASET_DIR"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/r25-matplotlib}"
unset MUJOCO_GL
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

actual_steps() {
  local requested="$1"
  local batch=16000
  echo $(( ((requested + batch - 1) / batch) * batch ))
}

compile() {
  "$TRAIN_PYTHON" -m json.tool "$PROTOCOL" >/dev/null
  "$TRAIN_PYTHON" -m py_compile "$HERE"/*.py "$R24/train.py" "$R24/audit.py"
  bash -n "$HERE/run.sh"
  "$TRAIN_PYTHON" -m unittest \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.outcome_executor_r24.test_r24 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.outcome_executor_r25.test_r25
}

verify() {
  compile
  [[ -f "$SIGMA_FREEZE" && -f "$TRAINING_BANK" ]] || {
    echo "R25 requires the already frozen R24 v3 sigma and empirical reach bank." >&2
    exit 2
  }
  "$TRAIN_PYTHON" -m projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.outcome_executor_r25.verify \
    --protocol "$PROTOCOL" --sigma-freeze "$SIGMA_FREEZE" \
    --training-bank "$TRAINING_BANK" --output "$PREFLIGHT"
}

checkpoint_path() {
  local actual
  actual="$(actual_steps "$1")"
  echo "$CHECKPOINTS/${CHECKPOINT_NAME}_${actual}_steps.zip"
}

summary_path() {
  local actual
  actual="$(actual_steps "$1")"
  echo "$OUTPUT/training_summary_${actual}_steps.json"
}

audit_path() {
  local actual
  actual="$(actual_steps "$1")"
  echo "$OUTPUT/audit_${actual}_steps.json"
}

require_failed_gate() {
  local requested="$1"
  local report
  report="$(audit_path "$requested")"
  [[ -f "$report" ]] || {
    echo "Audit the preceding R25 checkpoint before continuing." >&2
    exit 2
  }
  "$TRAIN_PYTHON" - "$report" <<'PY'
import json
import sys

report = json.load(open(sys.argv[1]))
if report["gate"]["executor_accepted"]:
    raise SystemExit(
        "The preceding R25 checkpoint passed; the stopping rule forbids more training."
    )
PY
}

train_target() {
  local requested="$1"
  local resume="${2:-}"
  verify
  local arguments=(
    --protocol "$PROTOCOL" --sigma-freeze "$SIGMA_FREEZE"
    --training-bank "$TRAINING_BANK" --output "$OUTPUT"
    --requested-target-steps "$requested" --device "$DEVICE"
  )
  if [[ -n "$resume" ]]; then
    arguments+=(--resume-checkpoint "$resume")
  fi
  "$TRAIN_PYTHON" -m projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.outcome_executor_r25.train "${arguments[@]}"
}

audit_target() {
  local requested="$1"
  verify
  local summary
  summary="$(summary_path "$requested")"
  [[ -f "$summary" && -f "$R21_BANK" && -f "$R21_BANK_META" ]] || {
    echo "R25 training summary and frozen R21 bank are required." >&2
    exit 2
  }
  "$TRAIN_PYTHON" -m projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.outcome_executor_r25.audit \
    --protocol "$PROTOCOL" --development-protocol "$DEVELOPMENT_PROTOCOL" \
    --sigma-freeze "$SIGMA_FREEZE" --training-summary "$summary" \
    --training-bank "$TRAINING_BANK" --r21-bank "$R21_BANK" \
    --r21-bank-meta "$R21_BANK_META" --validation "$VALIDATION_DATASET" \
    --output "$(audit_path "$requested")" --device "$DEVICE"
}

case "$MODE" in
  compile) compile ;;
  verify) verify ;;
  train-500k) train_target 500000 ;;
  audit-500k) audit_target 500000 ;;
  resume-1m)
    require_failed_gate 500000
    train_target 1000000 "$(checkpoint_path 500000)"
    ;;
  audit-1m) audit_target 1000000 ;;
  resume-2m)
    require_failed_gate 1000000
    train_target 2000000 "$(checkpoint_path 1000000)"
    ;;
  audit-2m) audit_target 2000000 ;;
  resume-5m)
    require_failed_gate 2000000
    train_target 5000000 "$(checkpoint_path 2000000)"
    ;;
  audit-5m) audit_target 5000000 ;;
  status)
    echo "R25 is a separate from-scratch potential-shaped revision; it never resumes R24."
    [[ -f "$PREFLIGHT" ]] && echo "R25 preflight: passed" || echo "R25 preflight: pending"
    find "$OUTPUT" -maxdepth 2 -type f \( -name 'training_summary_*.json' -o -name 'audit_*.json' \) -print 2>/dev/null | sort
    ;;
  *)
    echo "Usage: $0 {compile|verify|status|train-500k|audit-500k|resume-1m|audit-1m|resume-2m|audit-2m|resume-5m|audit-5m}" >&2
    exit 2
    ;;
esac
