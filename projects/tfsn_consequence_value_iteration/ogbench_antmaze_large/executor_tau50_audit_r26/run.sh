#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-run}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../../.." && pwd)"
PYTHON_BIN="${OGBENCH_PYTHON:-/home/ai_diagnosis/anaconda3/envs/e344-ogbench/bin/python}"
STATIC_PYTHON="${STATIC_PYTHON:-/home/ai_diagnosis/SG/.venv/bin/python}"
VENDOR="${OGBENCH_VENDOR:-/home/ai_diagnosis/SG/sn/third_party/ogbench-e344-v1.2.1}"
IMPLS="${OGBENCH_IMPLS_ROOT:-$VENDOR/impls}"
DATASET_DIR="${OGBENCH_DATASET_DIR:-/home/ai_diagnosis/SG/sn/datasets/ogbench}"
SN_ROOT="${SN_ROOT:-/home/ai_diagnosis/SG/sn}"
PARENT="$ROOT/projects/tfsn_consequence_value_iteration/ogbench_antmaze_large"
PROTOCOL="$HERE/protocol.json"
DEVELOPMENT_PROTOCOL="$PARENT/DEVELOPMENT_PROTOCOL.json"
OUT="$ROOT/projects/tfsn_consequence_value_iteration/results/ogbench_antmaze_large_r26_tau50_audit"
PREFLIGHT="$OUT/preflight.json"
DATASET_AUDIT="$ROOT/projects/tfsn_consequence_value_iteration/results/ogbench_antmaze_large_r18/audit/dataset.json"
EXECUTOR="$ROOT/projects/tfsn_consequence_value_iteration/results/ogbench_antmaze_large_r18/executor/seed0/executor.json"
TRAIN_DATASET="$DATASET_DIR/antmaze-large-navigate-v0.npz"
VALIDATION_DATASET="$DATASET_DIR/antmaze-large-navigate-v0-val.npz"
BANK="$OUT/bank.npz"
BANK_META="$OUT/bank.json"
REPORT="$OUT/audit.json"

export PYTHONPATH="$IMPLS:$VENDOR:$ROOT:$SN_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OGBENCH_IMPLS_ROOT="$IMPLS"
export OGBENCH_DATASET_DIR="$DATASET_DIR"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

verify() {
  "$STATIC_PYTHON" -m json.tool "$PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m py_compile \
    "$PARENT/audit_executor_adaptive_reach.py" "$HERE/verify.py"
  bash -n "$HERE/run.sh"
  "$STATIC_PYTHON" -m unittest \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_executor_audit
  "$STATIC_PYTHON" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.executor_tau50_audit_r26.verify \
    --protocol "$PROTOCOL" --development-protocol "$DEVELOPMENT_PROTOCOL" \
    --output "$PREFLIGHT"
}

freeze() {
  verify
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.audit_executor_adaptive_reach freeze \
    --protocol "$PROTOCOL" --development-protocol "$DEVELOPMENT_PROTOCOL" \
    --dataset-audit "$DATASET_AUDIT" --validation "$VALIDATION_DATASET" \
    --bank "$BANK" --bank-meta "$BANK_META"
}

evaluate() {
  [[ -f "$BANK" && -f "$BANK_META" ]] || freeze
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.audit_executor_adaptive_reach evaluate \
    --protocol "$PROTOCOL" --development-protocol "$DEVELOPMENT_PROTOCOL" \
    --dataset-audit "$DATASET_AUDIT" --executor "$EXECUTOR" \
    --train-dataset "$TRAIN_DATASET" --validation "$VALIDATION_DATASET" \
    --bank "$BANK" --bank-meta "$BANK_META" --output "$REPORT"
}

case "$MODE" in
  verify) verify ;;
  freeze) freeze ;;
  evaluate) evaluate ;;
  run)
    freeze
    evaluate
    ;;
  status)
    [[ -f "$PREFLIGHT" ]] && echo "R26 preflight: ready" || echo "R26 preflight: pending"
    [[ -f "$BANK_META" ]] && echo "R26 tau50 bank: frozen" || echo "R26 tau50 bank: pending"
    [[ -f "$REPORT" ]] && echo "R26 tau50 audit: complete" || echo "R26 tau50 audit: pending"
    ;;
  *)
    echo "Usage: $0 {verify|freeze|evaluate|run|status}" >&2
    exit 2
    ;;
esac
