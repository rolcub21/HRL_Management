#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-help}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
PYTHON_BIN="${OGBENCH_PYTHON:-/home/ai_diagnosis/anaconda3/envs/e344-ogbench/bin/python}"
STATIC_PYTHON="${STATIC_PYTHON:-/home/ai_diagnosis/SG/.venv/bin/python}"
VENDOR="${OGBENCH_VENDOR:-/home/ai_diagnosis/SG/sn/third_party/ogbench-e344-v1.2.1}"
IMPLS="${OGBENCH_IMPLS_ROOT:-$VENDOR/impls}"
DATASET_DIR="${OGBENCH_DATASET_DIR:-/home/ai_diagnosis/SG/sn/datasets/ogbench}"
SN_ROOT="${SN_ROOT:-/home/ai_diagnosis/SG/sn}"
OUT="${OGBENCH_TFSN_LARGE_OUT:-$ROOT/projects/tfsn_consequence_value_iteration/results/ogbench_antmaze_large_r18}"
PROTOCOL="$HERE/DEVELOPMENT_PROTOCOL.json"
PREPARATION_PROTOCOL="$HERE/PREPARATION_PROTOCOL.json"
MULTISEED_PREPARATION_PROTOCOL="$HERE/PREPARATION_MULTISEED_PROTOCOL.json"
EXECUTOR_FREEZE="$HERE/EXECUTOR_FREEZE.json"
FINETUNE_PROTOCOL="$HERE/EXECUTOR_FINETUNE_PROTOCOL.json"
MIXED_FINETUNE_PROTOCOL="$HERE/EXECUTOR_FINETUNE_MIXED_PROTOCOL.json"
ADAPTIVE_REACH_AUDIT_PROTOCOL="$HERE/EXECUTOR_ADAPTIVE_REACH_AUDIT_PROTOCOL.json"
AUDIT="$OUT/audit"
RUN_ROOT="$OUT/executor/seed0/reference_runs"
GROUP="TF_SN_R74_OGBench_AntMazeLarge_CRL_seed0"
TRAIN_DATASET="$DATASET_DIR/antmaze-large-navigate-v0.npz"
VALIDATION_DATASET="$DATASET_DIR/antmaze-large-navigate-v0-val.npz"
EXECUTOR_RECORD="$OUT/executor/seed0/executor.json"
CHAIN_ROOT="$OUT/executor/seed0/chained_audit"
CHAIN_BANK="$CHAIN_ROOT/bank.npz"
CHAIN_BANK_META="$CHAIN_ROOT/bank.json"
CHAIN_REPORT="$CHAIN_ROOT/audit.json"
FINETUNE_ROOT="$OUT/executor/seed0/chained_finetune_r19"
FINETUNE_500_RECORD="$FINETUNE_ROOT/steps_0500000/executor.json"
FINETUNE_1000_RECORD="$FINETUNE_ROOT/steps_1000000/executor.json"
FINETUNE_500_AUDIT="$FINETUNE_ROOT/steps_0500000/chained_audit.json"
FINETUNE_1000_AUDIT="$FINETUNE_ROOT/steps_1000000/chained_audit.json"
MIXED_FINETUNE_ROOT="$OUT/executor/seed0/chained_mixed_finetune_r20"
MIXED_FINETUNE_500_RECORD="$MIXED_FINETUNE_ROOT/steps_0500000/executor.json"
MIXED_FINETUNE_1000_RECORD="$MIXED_FINETUNE_ROOT/steps_1000000/executor.json"
MIXED_FINETUNE_500_AUDIT="$MIXED_FINETUNE_ROOT/steps_0500000/chained_audit.json"
MIXED_FINETUNE_1000_AUDIT="$MIXED_FINETUNE_ROOT/steps_1000000/chained_audit.json"
ADAPTIVE_REACH_ROOT="$OUT/executor/seed0/adaptive_reach_audit_r21"
ADAPTIVE_REACH_BANK="$ADAPTIVE_REACH_ROOT/bank.npz"
ADAPTIVE_REACH_BANK_META="$ADAPTIVE_REACH_ROOT/bank.json"
ADAPTIVE_REACH_REPORT="$ADAPTIVE_REACH_ROOT/audit.json"
PREPARATION_OUT="$OUT/preparation_seed0_r23"
SUPPLIED_R29_PROTOCOL="$HERE/supplied_goal_development_r29/protocol.json"
SUPPLIED_R29_OUT="$OUT/supplied_goal_development_r29"
SUPPLIED_R29_PANEL="$SUPPLIED_R29_OUT/panel.json"
HIDDEN_R30_PROTOCOL="$HERE/hidden_goal_development_r30/protocol.json"
HIDDEN_R30_OUT="$OUT/hidden_goal_development_r30"
HIDDEN_R30_PANEL="$HIDDEN_R30_OUT/panel.json"
SEALED_R31_PROTOCOL="$HERE/SEALED_EVALUATION_PROTOCOL_R31.json"
SEALED_R31_HIDDEN_PANEL="$HERE/panels/hidden_goal_sealed_r31.json"
SEALED_R31_OUT="$OUT/sealed_evaluation_r31"
DIRECT_CRL_R32_PROTOCOL="$HERE/DIRECT_CRL_NATIVE_PROTOCOL_R32.json"
DIRECT_CRL_R32_OUT="$OUT/direct_crl_native_r32"
ROUTER_R33_PROTOCOL="$HERE/ROUTER_DIAGNOSIS_PROTOCOL_R33.json"
ROUTER_R33_OUT="$OUT/router_diagnosis_r33"
ROUTER_R34_PROTOCOL="$HERE/ROUTER_EFFICIENCY_PROTOCOL_R34.json"
ROUTER_R34_OUT="$OUT/router_efficiency_r34"
INDEPENDENT_R35_PROTOCOL="$HERE/INDEPENDENT_EPISODE_PROTOCOL_R35.json"
INDEPENDENT_R35_OUT="$OUT/independent_episode_r35"
FIRST_ARRIVAL_R36_PROTOCOL="$HERE/FIRST_ARRIVAL_ROUTER_PROTOCOL_R36.json"
FIRST_ARRIVAL_R36_OUT="$OUT/first_arrival_router_r36"
LONG_ROUTE_R37_PROTOCOL="$HERE/LONG_ROUTE_PAIRED_PROTOCOL_R37.json"
LONG_ROUTE_R37_OUT="$OUT/long_route_paired_r37"
LONG_ROUTE_R37_PANEL="$LONG_ROUTE_R37_OUT/panel.json"
DIRECT_XY_R38_PROTOCOL="$HERE/DIRECT_XY_COMMAND_PROTOCOL_R38.json"
DIRECT_XY_R38_OUT="$OUT/direct_xy_command_r38"
STOCHASTIC_R39_PROTOCOL="$HERE/STOCHASTIC_LANDING_ROUTER_PROTOCOL_R39.json"
STOCHASTIC_R39_OUT="$OUT/stochastic_landing_router_r39"
STOCHASTIC_R39_TRANSITIONS="$STOCHASTIC_R39_OUT/transitions"
STOCHASTIC_R39_GATE="$STOCHASTIC_R39_OUT/long_route_gate"
STOCHASTIC_R40_PROTOCOL="$HERE/STOCHASTIC_LANDING_ROUTER_PROTOCOL_R40.json"
STOCHASTIC_R40_OUT="$OUT/stochastic_landing_router_r40"
STOCHASTIC_R40_ADOPTION="$STOCHASTIC_R40_OUT/transition_adoption.json"
STOCHASTIC_R40_GATE="$STOCHASTIC_R40_OUT/long_route_gate"
PAIRED_R41_PROTOCOL="$HERE/PAIRED_ROUTING_PANEL_PROTOCOL_R41.json"
PAIRED_R41_OUT="$OUT/paired_routing_panel_r41"
PAIRED_R41_PANEL="$PAIRED_R41_OUT/panel.json"
NATIVE_R42_PROTOCOL="$HERE/NATIVE_R40_PROTOCOL_R42.json"
NATIVE_R42_OUT="$OUT/native_r40_seed0_r42"

export PYTHONPATH="$IMPLS:$VENDOR:$ROOT:$SN_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OGBENCH_IMPLS_ROOT="$IMPLS"
export OGBENCH_DATASET_DIR="$DATASET_DIR"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/tfsn-ogbench-matplotlib}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

verify() {
  "$STATIC_PYTHON" -m json.tool "$PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$PREPARATION_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$MULTISEED_PREPARATION_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$EXECUTOR_FREEZE" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$FINETUNE_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$MIXED_FINETUNE_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$ADAPTIVE_REACH_AUDIT_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$SUPPLIED_R29_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$HIDDEN_R30_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$SEALED_R31_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$SEALED_R31_HIDDEN_PANEL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$DIRECT_CRL_R32_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$ROUTER_R33_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$ROUTER_R34_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$INDEPENDENT_R35_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$FIRST_ARRIVAL_R36_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$LONG_ROUTE_R37_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$DIRECT_XY_R38_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$STOCHASTIC_R39_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$STOCHASTIC_R40_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$PAIRED_R41_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$NATIVE_R42_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m py_compile \
    "$HERE/preflight.py" "$HERE/run_official_main.py" \
    "$HERE/record_executor.py" "$HERE/audit_executor.py" \
    "$HERE/audit_preparation_protocol.py" \
    "$HERE/audit_executor_adaptive_reach.py" \
    "$HERE/finetune_executor.py" "$HERE/gate_finetuned_executor.py" \
    "$HERE/preparation_r23/executor.py" \
    "$HERE/preparation_r23/collect_bootstrap.py" \
    "$HERE/preparation_r23/prepare_stage.py" \
    "$HERE/preparation_r23/collect_alignment.py" \
    "$HERE/preparation_r23/audit_bridges.py" \
    "$HERE/preparation_r23/audit_final.py" \
    "$HERE/preparation_r23/contract.py" \
    "$ROOT/projects/tfsn_consequence_value_iteration/shared/audit_frozen_r30_latent_resolution.py" \
    "$HERE/preparation_r23/test_r23.py" \
    "$HERE/supplied_goal_development_r29/evaluate.py" \
    "$HERE/supplied_goal_development_r29/test_r29.py"
  "$STATIC_PYTHON" -m py_compile \
    "$HERE/hidden_goal_development_r30/evaluate.py"
  "$STATIC_PYTHON" -m py_compile \
    "$HERE/freeze_sealed_hidden_panel_r31.py" \
    "$HERE/sealed_evaluation_r31.py" \
    "$HERE/direct_crl_native_r32.py" \
    "$HERE/router_diagnosis_r33.py" \
    "$HERE/router_efficiency_r34.py" \
    "$HERE/independent_episode_r35.py" \
    "$HERE/first_arrival_router_r36.py" \
    "$HERE/test_first_arrival_router_r36.py" \
    "$HERE/long_route_paired_r37.py" \
    "$HERE/test_long_route_paired_r37.py" \
    "$HERE/direct_xy_command_r38.py" \
    "$HERE/test_direct_xy_command_r38.py" \
    "$HERE/stochastic_landing_router_r39.py" \
    "$HERE/test_stochastic_landing_router_r39.py" \
    "$HERE/stochastic_landing_router_r40.py" \
    "$HERE/test_stochastic_landing_router_r40.py" \
    "$HERE/paired_routing_panel_r41.py" \
    "$HERE/test_paired_routing_panel_r41.py" \
    "$HERE/native_r40_seed0_r42.py" \
    "$HERE/test_native_r40_seed0_r42.py" \
    "$ROOT/projects/tfsn_consequence_value_iteration/shared/stochastic_landing_backup.py" \
    "$HERE/test_router_efficiency_r34.py"
  bash -n "$HERE/run.sh"
  PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" \
    "$STATIC_PYTHON" -m unittest \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_executor_audit \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_finetune_executor \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_router_efficiency_r34 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_first_arrival_router_r36 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_long_route_paired_r37 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_direct_xy_command_r38 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_stochastic_landing_router_r39 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_stochastic_landing_router_r40 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_paired_routing_panel_r41 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_native_r40_seed0_r42 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.test_r23 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.supplied_goal_development_r29.test_r29
  "$STATIC_PYTHON" "$HERE/preflight.py" verify --output "$AUDIT/static.json"
}

audit_frozen_latent_resolution() {
  "$STATIC_PYTHON" -m \
    projects.tfsn_consequence_value_iteration.shared.audit_frozen_r30_latent_resolution \
    --output "$PREPARATION_OUT/audit/frozen_r30_latent_resolution.json"
}

prepare_tfsn_multiseed() {
  local preparation_seed="$1"
  local preparation_out="$OUT/preparation_seed${preparation_seed}_r31"
  "$STATIC_PYTHON" "$HERE/audit_preparation_protocol.py" \
    --protocol "$MULTISEED_PREPARATION_PROTOCOL" \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --preparation-seed "$preparation_seed" \
    --output "$preparation_out/audit/protocol.json"
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap \
    --protocol "$MULTISEED_PREPARATION_PROTOCOL" \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --dataset-audit "$AUDIT/dataset.json" --train-dataset "$TRAIN_DATASET" \
    --preparation-seed "$preparation_seed" --output "$preparation_out"
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.prepare_stage \
    --stage bootstrap --output "$preparation_out" --device cuda \
    --protocol "$MULTISEED_PREPARATION_PROTOCOL" \
    --preparation-seed "$preparation_seed" \
    --executor-checkpoint-sha256 3c8cdfcae99399d70ff5de0407f5b641b6b7fc8cb4c9d33ce8edb1326de187cd \
    prepare-runtime
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_alignment \
    --protocol "$MULTISEED_PREPARATION_PROTOCOL" \
    --executor-freeze "$EXECUTOR_FREEZE" --train-dataset "$TRAIN_DATASET" \
    --preparation-seed "$preparation_seed" \
    --output "$preparation_out" --device cuda
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.prepare_stage \
    --stage final --output "$preparation_out" --device cuda \
    --protocol "$MULTISEED_PREPARATION_PROTOCOL" \
    --preparation-seed "$preparation_seed" \
    --executor-checkpoint-sha256 3c8cdfcae99399d70ff5de0407f5b641b6b7fc8cb4c9d33ce8edb1326de187cd \
    prepare-runtime
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.audit_bridges \
    --preparation "$preparation_out" \
    --output "$preparation_out/audit/bridge_wall_crossing.json"
  "$STATIC_PYTHON" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.audit_final \
    --protocol "$MULTISEED_PREPARATION_PROTOCOL" \
    --preparation-seed "$preparation_seed" \
    --preparation "$preparation_out" \
    --bridge-wall-audit "$preparation_out/audit/bridge_wall_crossing.json" \
    --output "$preparation_out/audit/final_specification.json"
}

hidden_r30_args() {
  printf '%s\n' \
    --preparation "$PREPARATION_OUT" \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --panel "$HIDDEN_R30_PANEL" \
    --output "$HIDDEN_R30_OUT"
}

freeze_hidden_goal_development_r30() {
  mapfile -t hidden_args < <(hidden_r30_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.hidden_goal_development_r30.evaluate \
    freeze-panel "${hidden_args[@]}"
}

audit_hidden_goal_development_r30() {
  "$STATIC_PYTHON" -m \
    projects.tfsn_consequence_value_iteration.shared.audit_latent_resolution_r30
  mapfile -t hidden_args < <(hidden_r30_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.hidden_goal_development_r30.evaluate \
    audit "${hidden_args[@]}"
}

evaluate_hidden_goal_development_r30() {
  mapfile -t hidden_args < <(hidden_r30_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.hidden_goal_development_r30.evaluate \
    evaluate "${hidden_args[@]}"
}

audit_preparation_protocol() {
  "$STATIC_PYTHON" "$HERE/audit_preparation_protocol.py" \
    --protocol "$PREPARATION_PROTOCOL" \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --output "$OUT/preparation_seed0_r23/audit/protocol.json"
}

collect_preparation_bootstrap_seed0() {
  audit_preparation_protocol
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap \
    --protocol "$PREPARATION_PROTOCOL" \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --dataset-audit "$AUDIT/dataset.json" \
    --train-dataset "$TRAIN_DATASET" \
    --output "$PREPARATION_OUT"
}

prepare_bootstrap_runtime_seed0() {
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.prepare_stage \
    --stage bootstrap --output "$PREPARATION_OUT" --device cuda \
    --executor-checkpoint-sha256 3c8cdfcae99399d70ff5de0407f5b641b6b7fc8cb4c9d33ce8edb1326de187cd \
    prepare-runtime
}

collect_preparation_alignment_seed0() {
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_alignment \
    --protocol "$PREPARATION_PROTOCOL" \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --output "$PREPARATION_OUT" --device cuda
}

prepare_final_runtime_seed0() {
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.prepare_stage \
    --stage final --output "$PREPARATION_OUT" --device cuda \
    --executor-checkpoint-sha256 3c8cdfcae99399d70ff5de0407f5b641b6b7fc8cb4c9d33ce8edb1326de187cd \
    prepare-runtime
}

audit_final_bridges_seed0() {
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.audit_bridges \
    --preparation "$PREPARATION_OUT" \
    --output "$PREPARATION_OUT/audit/bridge_wall_crossing.json"
}

audit_final_preparation_seed0() {
  "$STATIC_PYTHON" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.audit_final \
    --protocol "$PREPARATION_PROTOCOL" \
    --preparation "$PREPARATION_OUT" \
    --bridge-wall-audit "$PREPARATION_OUT/audit/bridge_wall_crossing.json" \
    --output "$PREPARATION_OUT/audit/final_specification.json"
}

supplied_r29_args() {
  printf '%s\n' \
    --protocol "$SUPPLIED_R29_PROTOCOL" \
    --preparation "$PREPARATION_OUT" \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --panel "$SUPPLIED_R29_PANEL" \
    --output "$SUPPLIED_R29_OUT"
}

freeze_supplied_goal_development_r29() {
  mapfile -t supplied_args < <(supplied_r29_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.supplied_goal_development_r29.evaluate \
    freeze-panel "${supplied_args[@]}"
}

audit_supplied_goal_development_r29() {
  mapfile -t supplied_args < <(supplied_r29_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.supplied_goal_development_r29.evaluate \
    audit "${supplied_args[@]}"
}

evaluate_supplied_goal_development_r29() {
  mapfile -t supplied_args < <(supplied_r29_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.supplied_goal_development_r29.evaluate \
    evaluate "${supplied_args[@]}" --device cuda
}

first_arrival_r36_args() {
  printf '%s\n' \
    --protocol "$FIRST_ARRIVAL_R36_PROTOCOL" \
    --preparation "$PREPARATION_OUT" \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --panel "$SUPPLIED_R29_PANEL" \
    --parent-summary "$SUPPLIED_R29_OUT/summary.json" \
    --output "$FIRST_ARRIVAL_R36_OUT"
}

audit_first_arrival_router_r36() {
  mapfile -t first_arrival_args < <(first_arrival_r36_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.first_arrival_router_r36 \
    audit "${first_arrival_args[@]}"
}

evaluate_first_arrival_router_r36() {
  mapfile -t first_arrival_args < <(first_arrival_r36_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.first_arrival_router_r36 \
    evaluate "${first_arrival_args[@]}" --device cuda
}

long_route_r37_args() {
  printf '%s\n' \
    --protocol "$LONG_ROUTE_R37_PROTOCOL" \
    --preparation "$PREPARATION_OUT" \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --panel "$LONG_ROUTE_R37_PANEL" \
    --output "$LONG_ROUTE_R37_OUT"
}

freeze_long_route_panel_r37() {
  mapfile -t long_route_args < <(long_route_r37_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.long_route_paired_r37 \
    freeze-panel "${long_route_args[@]}"
}

audit_long_route_paired_r37() {
  mapfile -t long_route_args < <(long_route_r37_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.long_route_paired_r37 \
    audit "${long_route_args[@]}"
}

evaluate_long_route_paired_r37() {
  mapfile -t long_route_args < <(long_route_r37_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.long_route_paired_r37 \
    evaluate "${long_route_args[@]}" --device cuda
}

evaluate_direct_xy_command_r38() {
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.direct_xy_command_r38 \
    --protocol "$DIRECT_XY_R38_PROTOCOL" \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --output "$DIRECT_XY_R38_OUT"
}

stochastic_r39_args() {
  printf '%s\n' \
    --protocol "$STOCHASTIC_R39_PROTOCOL" \
    --r37-protocol "$LONG_ROUTE_R37_PROTOCOL" \
    --preparation "$PREPARATION_OUT" \
    --preparation-protocol "$PREPARATION_PROTOCOL" \
    --preparation-seed 0 \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --panel "$LONG_ROUTE_R37_PANEL" \
    --transitions "$STOCHASTIC_R39_TRANSITIONS" \
    --output "$STOCHASTIC_R39_GATE"
}

prepare_stochastic_transitions_r39() {
  mapfile -t stochastic_args < <(stochastic_r39_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.stochastic_landing_router_r39 \
    prepare-transitions "${stochastic_args[@]}" --device cuda
}

audit_stochastic_landing_router_r39() {
  mapfile -t stochastic_args < <(stochastic_r39_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.stochastic_landing_router_r39 \
    audit "${stochastic_args[@]}" --device cpu
}

evaluate_stochastic_landing_router_r39() {
  mapfile -t stochastic_args < <(stochastic_r39_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.stochastic_landing_router_r39 \
    evaluate-gate "${stochastic_args[@]}" --device cuda
}

stochastic_r40_args() {
  printf '%s\n' \
    --protocol "$STOCHASTIC_R40_PROTOCOL" \
    --preparation "$PREPARATION_OUT" \
    --preparation-protocol "$PREPARATION_PROTOCOL" \
    --preparation-seed 0 \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --adoption "$STOCHASTIC_R40_ADOPTION" \
    --output "$STOCHASTIC_R40_GATE"
}

adopt_stochastic_transitions_r40() {
  mapfile -t stochastic_args < <(stochastic_r40_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.stochastic_landing_router_r40 \
    adopt "${stochastic_args[@]}" --device cpu
}

audit_stochastic_landing_router_r40() {
  mapfile -t stochastic_args < <(stochastic_r40_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.stochastic_landing_router_r40 \
    audit "${stochastic_args[@]}" --device cpu
}

evaluate_stochastic_landing_router_r40() {
  mapfile -t stochastic_args < <(stochastic_r40_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.stochastic_landing_router_r40 \
    evaluate "${stochastic_args[@]}" --device cuda
}

paired_r41_args() {
  printf '%s\n' \
    --protocol "$PAIRED_R41_PROTOCOL" \
    --r40-protocol "$STOCHASTIC_R40_PROTOCOL" \
    --preparation "$PREPARATION_OUT" \
    --preparation-protocol "$PREPARATION_PROTOCOL" \
    --preparation-seed 0 \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --adoption "$STOCHASTIC_R40_ADOPTION" \
    --panel "$PAIRED_R41_PANEL" \
    --output "$PAIRED_R41_OUT"
}

freeze_paired_routing_panel_r41() {
  mapfile -t paired_args < <(paired_r41_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.paired_routing_panel_r41 \
    freeze-panel "${paired_args[@]}" --device cpu
}

audit_paired_routing_panel_r41() {
  mapfile -t paired_args < <(paired_r41_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.paired_routing_panel_r41 \
    audit "${paired_args[@]}" --device cpu
}

evaluate_paired_routing_panel_r41() {
  mapfile -t paired_args < <(paired_r41_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.paired_routing_panel_r41 \
    evaluate "${paired_args[@]}" --device cuda
}

native_r42_args() {
  printf '%s\n' \
    --protocol "$NATIVE_R42_PROTOCOL" \
    --r40-protocol "$STOCHASTIC_R40_PROTOCOL" \
    --preparation "$PREPARATION_OUT" \
    --preparation-protocol "$PREPARATION_PROTOCOL" \
    --preparation-seed 0 \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --adoption "$STOCHASTIC_R40_ADOPTION" \
    --output "$NATIVE_R42_OUT"
}

audit_native_r40_seed0_r42() {
  mapfile -t native_args < <(native_r42_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.native_r40_seed0_r42 \
    audit "${native_args[@]}" --device cpu
}

evaluate_native_r40_seed0_r42() {
  mapfile -t native_args < <(native_r42_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.native_r40_seed0_r42 \
    evaluate "${native_args[@]}" --device cuda
}

runtime() {
  JAX_PLATFORMS=cpu "$PYTHON_BIN" "$HERE/preflight.py" runtime \
    --vendor "$VENDOR" --output "$AUDIT/runtime.json"
}

gpu() {
  "$PYTHON_BIN" "$HERE/preflight.py" runtime --require-gpu \
    --vendor "$VENDOR" --output "$AUDIT/gpu.json"
}

download() {
  "$PYTHON_BIN" -c "import ogbench; ogbench.download_datasets(['antmaze-large-navigate-v0'], dataset_dir='$DATASET_DIR')"
}

dataset() {
  "$PYTHON_BIN" "$HERE/preflight.py" dataset --dataset-dir "$DATASET_DIR" --output "$AUDIT/dataset.json"
}

train_executor_seed0() {
  [[ -f "$AUDIT/static.json" && -f "$AUDIT/runtime.json" && -f "$AUDIT/gpu.json" && -f "$AUDIT/dataset.json" ]] || {
    echo "Run preflight before executor training." >&2
    exit 2
  }
  mkdir -p "$RUN_ROOT"
  (
    cd "$IMPLS"
    "$PYTHON_BIN" "$HERE/run_official_main.py" \
      --env_name=antmaze-large-navigate-v0 \
      --agent=agents/crl.py --agent.alpha=0.1 \
      --seed=0 --train_steps=1000000 --log_interval=5000 --save_interval=1000000 \
      --eval_interval=1000001 --eval_tasks=0 --eval_episodes=0 --video_episodes=0 \
      --save_dir="$RUN_ROOT" --run_group="$GROUP"
  )
  "$PYTHON_BIN" "$HERE/record_executor.py" \
    --run-root "$RUN_ROOT" --protocol "$PROTOCOL" \
    --output "$EXECUTOR_RECORD"
}

freeze_executor_audit_seed0() {
  [[ -f "$EXECUTOR_RECORD" && -f "$TRAIN_DATASET" && -f "$VALIDATION_DATASET" ]] || {
    echo "Executor record and both audited datasets are required." >&2
    exit 2
  }
  "$PYTHON_BIN" "$HERE/audit_executor.py" freeze \
    --protocol "$PROTOCOL" --dataset-audit "$AUDIT/dataset.json" \
    --validation "$VALIDATION_DATASET" \
    --bank "$CHAIN_BANK" --bank-meta "$CHAIN_BANK_META"
}

audit_executor_seed0() {
  freeze_executor_audit_seed0
  "$PYTHON_BIN" "$HERE/audit_executor.py" evaluate \
    --protocol "$PROTOCOL" --dataset-audit "$AUDIT/dataset.json" \
    --executor "$EXECUTOR_RECORD" \
    --train-dataset "$TRAIN_DATASET" --validation "$VALIDATION_DATASET" \
    --bank "$CHAIN_BANK" --bank-meta "$CHAIN_BANK_META" \
    --output "$CHAIN_REPORT"
}

audit_executor_adaptive_reach_seed0() {
  [[ -f "$EXECUTOR_RECORD" && -f "$TRAIN_DATASET" && -f "$VALIDATION_DATASET" ]] || {
    echo "The official executor record and both audited datasets are required." >&2
    exit 2
  }
  "$PYTHON_BIN" -m projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.audit_executor_adaptive_reach freeze \
    --protocol "$ADAPTIVE_REACH_AUDIT_PROTOCOL" \
    --development-protocol "$PROTOCOL" --dataset-audit "$AUDIT/dataset.json" \
    --validation "$VALIDATION_DATASET" --bank "$ADAPTIVE_REACH_BANK" \
    --bank-meta "$ADAPTIVE_REACH_BANK_META"
  "$PYTHON_BIN" -m projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.audit_executor_adaptive_reach evaluate \
    --protocol "$ADAPTIVE_REACH_AUDIT_PROTOCOL" \
    --development-protocol "$PROTOCOL" --dataset-audit "$AUDIT/dataset.json" \
    --executor "$EXECUTOR_RECORD" --train-dataset "$TRAIN_DATASET" \
    --validation "$VALIDATION_DATASET" --bank "$ADAPTIVE_REACH_BANK" \
    --bank-meta "$ADAPTIVE_REACH_BANK_META" --output "$ADAPTIVE_REACH_REPORT"
}

finetune_executor_500k() {
  "$PYTHON_BIN" -m projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.finetune_executor \
    --protocol "$FINETUNE_PROTOCOL" --development-protocol "$PROTOCOL" \
    --dataset-audit "$AUDIT/dataset.json" --executor "$EXECUTOR_RECORD" \
    --train-dataset "$TRAIN_DATASET" --target-steps 500000 \
    --output-root "$FINETUNE_ROOT"
}

finetune_executor_1m() {
  [[ -f "$FINETUNE_500_RECORD" ]] || {
    echo "The 500k fine-tuning checkpoint is required before the 1M continuation." >&2
    exit 2
  }
  "$PYTHON_BIN" -m projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.finetune_executor \
    --protocol "$FINETUNE_PROTOCOL" --development-protocol "$PROTOCOL" \
    --dataset-audit "$AUDIT/dataset.json" --executor "$EXECUTOR_RECORD" \
    --train-dataset "$TRAIN_DATASET" --target-steps 1000000 \
    --output-root "$FINETUNE_ROOT" --resume-record "$FINETUNE_500_RECORD"
}

finetune_mixed_executor_500k() {
  "$PYTHON_BIN" -m projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.finetune_executor \
    --protocol "$MIXED_FINETUNE_PROTOCOL" --development-protocol "$PROTOCOL" \
    --dataset-audit "$AUDIT/dataset.json" --executor "$EXECUTOR_RECORD" \
    --train-dataset "$TRAIN_DATASET" --target-steps 500000 \
    --output-root "$MIXED_FINETUNE_ROOT"
}

finetune_mixed_executor_1m() {
  [[ -f "$MIXED_FINETUNE_500_RECORD" ]] || {
    echo "The mixed 500k checkpoint is required before the 1M continuation." >&2
    exit 2
  }
  "$PYTHON_BIN" -m projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.finetune_executor \
    --protocol "$MIXED_FINETUNE_PROTOCOL" --development-protocol "$PROTOCOL" \
    --dataset-audit "$AUDIT/dataset.json" --executor "$EXECUTOR_RECORD" \
    --train-dataset "$TRAIN_DATASET" --target-steps 1000000 \
    --output-root "$MIXED_FINETUNE_ROOT" \
    --resume-record "$MIXED_FINETUNE_500_RECORD"
}

audit_finetuned_executor() {
  local finetune_protocol="$1"
  local record="$2"
  local candidate="$3"
  local gate_output="$4"
  [[ -f "$record" && -f "$CHAIN_REPORT" ]] || {
    echo "The fine-tuned executor record and frozen baseline audit are required." >&2
    exit 2
  }
  freeze_executor_audit_seed0
  "$PYTHON_BIN" "$HERE/audit_executor.py" evaluate \
    --protocol "$PROTOCOL" --dataset-audit "$AUDIT/dataset.json" \
    --executor "$record" --train-dataset "$TRAIN_DATASET" \
    --validation "$VALIDATION_DATASET" --bank "$CHAIN_BANK" \
    --bank-meta "$CHAIN_BANK_META" --output "$candidate"
  "$PYTHON_BIN" -m projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.gate_finetuned_executor \
    --protocol "$finetune_protocol" --baseline "$CHAIN_REPORT" \
    --candidate "$candidate" --executor "$record" --output "$gate_output"
}

case "$MODE" in
  verify) verify ;;
  runtime) verify; runtime ;;
  gpu) verify; gpu ;;
  download) verify; runtime; download ;;
  preflight) verify; runtime; gpu; dataset ;;
  train-executor-seed0) verify; runtime; gpu; dataset; train_executor_seed0 ;;
  record-executor-seed0)
    "$PYTHON_BIN" "$HERE/record_executor.py" \
      --run-root "$RUN_ROOT" --protocol "$PROTOCOL" \
      --output "$EXECUTOR_RECORD"
    ;;
  freeze-executor-audit-seed0) verify; runtime; dataset; freeze_executor_audit_seed0 ;;
  audit-executor-seed0) verify; runtime; gpu; dataset; audit_executor_seed0 ;;
  audit-executor-adaptive-reach-seed0)
    verify; runtime; gpu; dataset; audit_executor_adaptive_reach_seed0
    ;;
  audit-preparation-protocol)
    verify; audit_preparation_protocol
    ;;
  audit-frozen-latent-resolution)
    verify; audit_frozen_latent_resolution
    ;;
  freeze-sealed-hidden-panel-r31)
    verify; dataset; audit_frozen_latent_resolution
    "$STATIC_PYTHON" -m \
      projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.freeze_sealed_hidden_panel_r31 \
      --validation-dataset "$VALIDATION_DATASET" \
      --output "$SEALED_R31_HIDDEN_PANEL"
    ;;
  audit-sealed-protocol-r31)
    verify
    "$PYTHON_BIN" -m \
      projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.sealed_evaluation_r31 \
      audit --protocol "$SEALED_R31_PROTOCOL" \
      --hidden-panel "$SEALED_R31_HIDDEN_PANEL" \
      --executor-freeze "$EXECUTOR_FREEZE" \
      --train-dataset "$TRAIN_DATASET" \
      --validation-dataset "$VALIDATION_DATASET" \
      --output "$SEALED_R31_OUT" --device cpu
    ;;
  evaluate-sealed-supplied-r31)
    verify; runtime; gpu; dataset; audit_frozen_latent_resolution
    "$PYTHON_BIN" -m \
      projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.sealed_evaluation_r31 \
      supplied --protocol "$SEALED_R31_PROTOCOL" \
      --hidden-panel "$SEALED_R31_HIDDEN_PANEL" \
      --executor-freeze "$EXECUTOR_FREEZE" \
      --train-dataset "$TRAIN_DATASET" \
      --validation-dataset "$VALIDATION_DATASET" \
      --output "$SEALED_R31_OUT" --device cuda
    ;;
  evaluate-sealed-hidden-r31)
    verify; runtime; gpu; dataset; audit_frozen_latent_resolution
    "$PYTHON_BIN" -m \
      projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.sealed_evaluation_r31 \
      hidden --protocol "$SEALED_R31_PROTOCOL" \
      --hidden-panel "$SEALED_R31_HIDDEN_PANEL" \
      --executor-freeze "$EXECUTOR_FREEZE" \
      --train-dataset "$TRAIN_DATASET" \
      --validation-dataset "$VALIDATION_DATASET" \
      --output "$SEALED_R31_OUT" --device cuda
    ;;
  evaluate-direct-crl-native-r32)
    verify; runtime; gpu; dataset
    "$PYTHON_BIN" -m \
      projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.direct_crl_native_r32 \
      --protocol "$DIRECT_CRL_R32_PROTOCOL" \
      --executor-freeze "$EXECUTOR_FREEZE" \
      --train-dataset "$TRAIN_DATASET" \
      --output "$DIRECT_CRL_R32_OUT"
    ;;
  diagnose-router-start-values-r33)
    verify; runtime; gpu; dataset
    "$PYTHON_BIN" -m \
      projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.router_diagnosis_r33 \
      --protocol "$ROUTER_R33_PROTOCOL" \
      --parent-protocol "$SEALED_R31_PROTOCOL" \
      --sealed-summary "$SEALED_R31_OUT/supplied/seed0/summary.json" \
      --executor-freeze "$EXECUTOR_FREEZE" \
      --train-dataset "$TRAIN_DATASET" \
      --validation-dataset "$VALIDATION_DATASET" \
      --output "$ROUTER_R33_OUT" --device cuda
    ;;
  diagnose-router-efficiency-r34)
    verify; runtime; gpu; dataset
    "$PYTHON_BIN" -m \
      projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.router_efficiency_r34 \
      --protocol "$ROUTER_R34_PROTOCOL" \
      --router-protocol "$ROUTER_R33_PROTOCOL" \
      --router-output "$ROUTER_R33_OUT" \
      --direct-protocol "$DIRECT_CRL_R32_PROTOCOL" \
      --direct-reference "$DIRECT_CRL_R32_OUT/summary.json" \
      --sealed-reference "$SEALED_R31_OUT/supplied/seed0/summary.json" \
      --latent-resolution-audit "$PREPARATION_OUT/audit/frozen_r30_latent_resolution.json" \
      --executor-freeze "$EXECUTOR_FREEZE" \
      --train-dataset "$TRAIN_DATASET" \
      --output "$ROUTER_R34_OUT"
    ;;
  audit-independent-episode-r35)
    verify; runtime; dataset
    "$PYTHON_BIN" -m \
      projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.independent_episode_r35 \
      audit --protocol "$INDEPENDENT_R35_PROTOCOL" \
      --executor-freeze "$EXECUTOR_FREEZE" \
      --train-dataset "$TRAIN_DATASET" \
      --validation-dataset "$VALIDATION_DATASET" \
      --output "$INDEPENDENT_R35_OUT" --device cuda
    ;;
  evaluate-independent-episode-r35)
    verify; runtime; gpu; dataset
    "$PYTHON_BIN" -m \
      projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.independent_episode_r35 \
      evaluate --protocol "$INDEPENDENT_R35_PROTOCOL" \
      --executor-freeze "$EXECUTOR_FREEZE" \
      --train-dataset "$TRAIN_DATASET" \
      --validation-dataset "$VALIDATION_DATASET" \
      --output "$INDEPENDENT_R35_OUT" --device cuda
    ;;
  audit-first-arrival-router-r36)
    verify; runtime; dataset; audit_first_arrival_router_r36
    ;;
  evaluate-first-arrival-router-r36)
    verify; runtime; gpu; dataset; audit_first_arrival_router_r36
    evaluate_first_arrival_router_r36
    ;;
  freeze-long-route-panel-r37)
    verify; runtime; dataset
    freeze_long_route_panel_r37
    ;;
  audit-long-route-paired-r37)
    verify; runtime; dataset
    audit_long_route_paired_r37
    ;;
  evaluate-long-route-paired-r37)
    verify; runtime; gpu; dataset
    freeze_long_route_panel_r37
    audit_long_route_paired_r37
    evaluate_long_route_paired_r37
    ;;
  evaluate-direct-xy-command-r38)
    verify; runtime; gpu; dataset
    evaluate_direct_xy_command_r38
    ;;
  prepare-stochastic-transitions-r39)
    verify; runtime; gpu; dataset
    prepare_stochastic_transitions_r39
    ;;
  audit-stochastic-landing-router-r39)
    verify; runtime; dataset
    audit_stochastic_landing_router_r39
    ;;
  evaluate-stochastic-landing-router-r39)
    verify; runtime; gpu; dataset
    audit_stochastic_landing_router_r39
    evaluate_stochastic_landing_router_r39
    ;;
  adopt-stochastic-transitions-r40)
    verify; runtime; dataset
    adopt_stochastic_transitions_r40
    ;;
  audit-stochastic-landing-router-r40)
    verify; runtime; dataset
    audit_stochastic_landing_router_r40
    ;;
  evaluate-stochastic-landing-router-r40)
    verify; runtime; gpu; dataset
    audit_stochastic_landing_router_r40
    evaluate_stochastic_landing_router_r40
    ;;
  freeze-paired-routing-panel-r41)
    verify; runtime; dataset
    freeze_paired_routing_panel_r41
    ;;
  audit-paired-routing-panel-r41)
    verify; runtime; dataset
    audit_paired_routing_panel_r41
    ;;
  evaluate-paired-routing-panel-r41)
    verify; runtime; gpu; dataset
    audit_paired_routing_panel_r41
    evaluate_paired_routing_panel_r41
    ;;
  audit-native-r40-seed0-r42)
    verify; runtime; dataset
    audit_native_r40_seed0_r42
    ;;
  evaluate-native-r40-seed0-r42)
    verify; runtime; gpu; dataset
    audit_native_r40_seed0_r42
    evaluate_native_r40_seed0_r42
    ;;
  collect-preparation-bootstrap-seed0)
    verify; runtime; gpu; dataset; collect_preparation_bootstrap_seed0
    ;;
  prepare-bootstrap-runtime-seed0)
    verify; runtime; gpu; dataset; audit_preparation_protocol
    prepare_bootstrap_runtime_seed0
    ;;
  collect-preparation-alignment-seed0)
    verify; runtime; gpu; dataset; audit_preparation_protocol
    collect_preparation_alignment_seed0
    ;;
  prepare-final-runtime-seed0)
    verify; runtime; gpu; dataset; audit_preparation_protocol
    prepare_final_runtime_seed0
    ;;
  audit-final-bridges-seed0)
    verify; runtime; dataset; audit_preparation_protocol
    audit_final_bridges_seed0
    ;;
  audit-final-preparation-seed0)
    verify; audit_preparation_protocol
    audit_final_preparation_seed0
    ;;
  freeze-supplied-goal-development-r29)
    verify; runtime; dataset; audit_preparation_protocol
    freeze_supplied_goal_development_r29
    ;;
  audit-supplied-goal-development-r29)
    verify; runtime; dataset; audit_preparation_protocol
    audit_supplied_goal_development_r29
    ;;
  evaluate-supplied-goal-development-r29)
    verify; runtime; gpu; dataset; audit_preparation_protocol
    freeze_supplied_goal_development_r29
    audit_supplied_goal_development_r29
    evaluate_supplied_goal_development_r29
    ;;
  freeze-hidden-goal-development-r30)
    verify; runtime; dataset; audit_preparation_protocol
    freeze_hidden_goal_development_r30
    ;;
  audit-hidden-goal-development-r30)
    verify; runtime; dataset; audit_preparation_protocol
    audit_hidden_goal_development_r30
    ;;
  evaluate-hidden-goal-development-r30)
    verify; runtime; gpu; dataset; audit_preparation_protocol
    freeze_hidden_goal_development_r30
    audit_hidden_goal_development_r30
    evaluate_hidden_goal_development_r30
    ;;
  prepare-tfsn-seed0)
    verify; runtime; gpu; dataset; collect_preparation_bootstrap_seed0
    prepare_bootstrap_runtime_seed0
    collect_preparation_alignment_seed0
    prepare_final_runtime_seed0
    audit_final_bridges_seed0
    audit_final_preparation_seed0
    ;;
  prepare-tfsn-seed1)
    verify; runtime; gpu; dataset; audit_frozen_latent_resolution
    prepare_tfsn_multiseed 1
    ;;
  prepare-tfsn-seed2)
    verify; runtime; gpu; dataset; audit_frozen_latent_resolution
    prepare_tfsn_multiseed 2
    ;;
  finetune-executor-500k) verify; runtime; gpu; dataset; finetune_executor_500k ;;
  audit-finetuned-executor-500k)
    verify; runtime; gpu; dataset
    audit_finetuned_executor "$FINETUNE_PROTOCOL" "$FINETUNE_500_RECORD" "$FINETUNE_500_AUDIT" "$FINETUNE_ROOT/steps_0500000/gate.json"
    ;;
  finetune-executor-1m) verify; runtime; gpu; dataset; finetune_executor_1m ;;
  audit-finetuned-executor-1m)
    verify; runtime; gpu; dataset
    audit_finetuned_executor "$FINETUNE_PROTOCOL" "$FINETUNE_1000_RECORD" "$FINETUNE_1000_AUDIT" "$FINETUNE_ROOT/steps_1000000/gate.json"
    ;;
  finetune-mixed-executor-500k)
    verify; runtime; gpu; dataset; finetune_mixed_executor_500k
    ;;
  audit-mixed-finetuned-executor-500k)
    verify; runtime; gpu; dataset
    audit_finetuned_executor "$MIXED_FINETUNE_PROTOCOL" "$MIXED_FINETUNE_500_RECORD" "$MIXED_FINETUNE_500_AUDIT" "$MIXED_FINETUNE_ROOT/steps_0500000/gate.json"
    ;;
  finetune-mixed-executor-1m)
    verify; runtime; gpu; dataset; finetune_mixed_executor_1m
    ;;
  audit-mixed-finetuned-executor-1m)
    verify; runtime; gpu; dataset
    audit_finetuned_executor "$MIXED_FINETUNE_PROTOCOL" "$MIXED_FINETUNE_1000_RECORD" "$MIXED_FINETUNE_1000_AUDIT" "$MIXED_FINETUNE_ROOT/steps_1000000/gate.json"
    ;;
  *)
    echo "Usage: $0 {verify|runtime|gpu|download|preflight|train-executor-seed0|record-executor-seed0|freeze-executor-audit-seed0|audit-executor-seed0|audit-executor-adaptive-reach-seed0|audit-preparation-protocol|collect-preparation-bootstrap-seed0|prepare-bootstrap-runtime-seed0|collect-preparation-alignment-seed0|prepare-final-runtime-seed0|audit-final-bridges-seed0|audit-final-preparation-seed0|prepare-tfsn-seed0|freeze-supplied-goal-development-r29|audit-supplied-goal-development-r29|evaluate-supplied-goal-development-r29|diagnose-router-start-values-r33|diagnose-router-efficiency-r34|audit-independent-episode-r35|evaluate-independent-episode-r35|audit-first-arrival-router-r36|evaluate-first-arrival-router-r36|freeze-long-route-panel-r37|audit-long-route-paired-r37|evaluate-long-route-paired-r37|evaluate-direct-xy-command-r38|prepare-stochastic-transitions-r39|audit-stochastic-landing-router-r39|evaluate-stochastic-landing-router-r39|adopt-stochastic-transitions-r40|audit-stochastic-landing-router-r40|evaluate-stochastic-landing-router-r40|freeze-paired-routing-panel-r41|audit-paired-routing-panel-r41|evaluate-paired-routing-panel-r41|audit-native-r40-seed0-r42|evaluate-native-r40-seed0-r42|finetune-executor-500k|audit-finetuned-executor-500k|finetune-executor-1m|audit-finetuned-executor-1m|finetune-mixed-executor-500k|audit-mixed-finetuned-executor-500k|finetune-mixed-executor-1m|audit-mixed-finetuned-executor-1m}" >&2
    exit 2
    ;;
esac
