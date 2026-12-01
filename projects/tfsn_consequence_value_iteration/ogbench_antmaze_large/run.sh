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
ROUTING_ALIGNED_R47_PROTOCOL="$HERE/PREPARATION_ROUTING_ALIGNED_PROTOCOL_R47.json"
ROUTING_ALIGNED_R47_MULTI_PROTOCOL="$HERE/PREPARATION_ROUTING_ALIGNED_MULTISEED_PROTOCOL_R47.json"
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
HIDDEN_R43_PROTOCOL="$HERE/HIDDEN_R40_DEVELOPMENT_PROTOCOL_R43.json"
HIDDEN_R43_OUT="$OUT/hidden_r40_development_r43"
HARD_ROUTING_R44_PROTOCOL="$HERE/HARD_TOPOLOGICAL_ROUTING_PROTOCOL_R44.json"
HARD_ROUTING_R44_OUT="$OUT/hard_topological_routing_r44"
HARD_ROUTING_R44_PANEL="$HARD_ROUTING_R44_OUT/panel.json"
FAILURE_R45_PROTOCOL="$HERE/R40_FAILURE_DIAGNOSIS_PROTOCOL_R45.json"
FAILURE_R45_OUT="$OUT/r40_failure_diagnosis_r45/report.json"
CROSSING_R46_PROTOCOL="$HERE/R40_CROSSING_INVERSION_REPLAY_PROTOCOL_R46.json"
CROSSING_R46_OUT="$OUT/r40_crossing_inversion_replay_r46"
ROUTING_ALIGNED_R48_PROTOCOL="$HERE/ROUTING_ALIGNED_GATE_PROTOCOL_R48.json"
ROUTING_ALIGNED_R48_OUT="$OUT/routing_aligned_gate_r48"
ROUTING_ALIGNED_R47_OUT="$OUT/preparation_seed0_r47"
NATIVE_R47_R49_PROTOCOL="$HERE/NATIVE_R47_MULTISEED_PROTOCOL_R49.json"
NATIVE_R47_R49_OUT="$OUT/native_r47_multiseed_r49"
NATIVE_R47_FAILURE_R50_PROTOCOL="$HERE/NATIVE_R47_FAILURE_AUDIT_PROTOCOL_R50.json"
NATIVE_R47_FAILURE_R50_OUT="$OUT/native_r47_failure_audit_r50/report.json"
FIRST_FLIP_R51_PROTOCOL="$HERE/R47_FIRST_FLIP_CANDIDATE_PROTOCOL_R51.json"
FIRST_FLIP_R51_ROOT="$OUT/r47_first_flip_candidate_replay_r51"
FIRST_FLIP_R51_OUT="$FIRST_FLIP_R51_ROOT/report.json"
FIRST_FLIP_R51_CANDIDATES="$FIRST_FLIP_R51_ROOT/candidates.npz"
FLIP_R52_PROTOCOL="$HERE/NATIVE_R47_FLIP_DISCRIMINATION_PROTOCOL_R52.json"
FLIP_R52_ROOT="$OUT/native_r47_flip_discrimination_r52"
FLIP_R52_OUT="$FLIP_R52_ROOT/report.json"
FLIP_R52_ARTIFACT="$FLIP_R52_ROOT/commands.npz"
FLIP_R53_PROTOCOL="$HERE/POSTURE_DENSITY_FLIP_READOUT_PROTOCOL_R53.json"
FLIP_R53_ROOT="$OUT/posture_density_flip_readout_r53"
FLIP_R53_OUT="$FLIP_R53_ROOT/report.json"
FLIP_R53_ARTIFACT="$FLIP_R53_ROOT/readout.npz"
DENSITY_R54_PROTOCOL="$HERE/POSTURE_DENSITY_ROUTER_PROTOCOL_R54.json"
DENSITY_R54_OUT="$OUT/posture_density_router_r54"
TARGET_R55_PROTOCOL="$HERE/TARGET_CANDIDATE_ROUTER_PROTOCOL_R55.json"
TARGET_R55_OUT="$OUT/target_candidate_router_r55"
BUDGET_R56_PROTOCOL="$HERE/EXTENDED_BUDGET_DIAGNOSTIC_PROTOCOL_R56.json"
BUDGET_R56_OUT="$OUT/extended_budget_diagnostic_r56"
DIRECT_TARGET_R57_PROTOCOL="$HERE/DIRECT_TARGET_MODEL_AUDIT_PROTOCOL_R57.json"
DIRECT_TARGET_R57_OUT="$OUT/direct_target_model_audit_r57"
SCORE_DECOMPOSITION_R58_PROTOCOL="$HERE/R55_SCORE_DECOMPOSITION_PROTOCOL_R58.json"
SCORE_DECOMPOSITION_R58_OUT="$OUT/r55_score_decomposition_r58"
CONTINUATION_SOURCE_R59_PROTOCOL="$HERE/R55_CONTINUATION_SOURCE_PROTOCOL_R59.json"
CONTINUATION_SOURCE_R59_OUT="$OUT/r55_continuation_source_r59"
BRIDGE_LINEAGE_R60_PROTOCOL="$HERE/R55_BRIDGE_LINEAGE_PROTOCOL_R60.json"
BRIDGE_LINEAGE_R60_OUT="$OUT/r55_bridge_lineage_r60"
DEAD_HEAD_R61_PROTOCOL="$HERE/DEAD_OUTCOME_HEAD_PROTOCOL_R61.json"
DEAD_HEAD_R61_OUT="$OUT/dead_outcome_head_r61"
INCIDENT_DEAD_HEAD_R62_PROTOCOL="$HERE/INCIDENT_DEAD_OUTCOME_HEAD_PROTOCOL_R62.json"
INCIDENT_DEAD_HEAD_R62_OUT="$OUT/incident_dead_outcome_head_r62"
HELDOUT_CALIBRATION_R63_PROTOCOL="$HERE/R53_HELDOUT_CALIBRATION_PROTOCOL_R63.json"
HELDOUT_CALIBRATION_R63_OUT="$OUT/r53_heldout_calibration_r63"
LOG_ODDS_CALIBRATION_R64_PROTOCOL="$HERE/R53_LOG_ODDS_CALIBRATION_PROTOCOL_R64.json"
LOG_ODDS_CALIBRATION_R64_OUT="$OUT/r53_log_odds_calibration_r64"
BRIDGE_VALUE_R65_PROTOCOL="$HERE/R55_BRIDGE_VALUE_DECOMPOSITION_PROTOCOL_R65.json"
BRIDGE_VALUE_R65_OUT="$OUT/r55_bridge_value_decomposition_r65"
MEMBER_REWEIGHT_R66_PROTOCOL="$HERE/R55_MEMBER_REWEIGHTING_PROTOCOL_R66.json"
MEMBER_REWEIGHT_R66_OUT="$OUT/r55_member_reweighting_r66"
DOUBLE_ESTIMATION_R67_PROTOCOL="$HERE/R55_DOUBLE_ESTIMATION_TARGET_PROTOCOL_R67.json"
DOUBLE_ESTIMATION_R67_OUT="$OUT/r55_double_estimation_target_r67"
ALL_BRIDGE_R68_PROTOCOL="$HERE/R55_ALL_BRIDGE_RESELECTION_PROTOCOL_R68.json"
ALL_BRIDGE_R68_OUT="$OUT/r55_all_bridge_reselection_r68"
CORRECTED_ROUTER_R69_PROTOCOL="$HERE/R68_CORRECTED_ROUTER_UPPER_BOUND_PROTOCOL_R69.json"
CORRECTED_ROUTER_R69_OUT="$OUT/r68_corrected_router_upper_bound_r69"
CROSSFIT_BRIDGE_R70_PROTOCOL="$HERE/CROSSFIT_BRIDGE_ROUTER_PROTOCOL_R70.json"
CROSSFIT_BRIDGE_R70_OUT="$OUT/crossfit_bridge_router_r70"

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
  "$STATIC_PYTHON" -m json.tool "$ROUTING_ALIGNED_R47_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$ROUTING_ALIGNED_R47_MULTI_PROTOCOL" >/dev/null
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
  "$STATIC_PYTHON" -m json.tool "$HIDDEN_R43_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$HARD_ROUTING_R44_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$FAILURE_R45_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$CROSSING_R46_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$ROUTING_ALIGNED_R48_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$NATIVE_R47_R49_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$NATIVE_R47_FAILURE_R50_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$FIRST_FLIP_R51_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$FLIP_R52_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$FLIP_R53_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$DENSITY_R54_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$TARGET_R55_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$BUDGET_R56_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$DIRECT_TARGET_R57_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$SCORE_DECOMPOSITION_R58_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$CONTINUATION_SOURCE_R59_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$BRIDGE_LINEAGE_R60_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$DEAD_HEAD_R61_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$INCIDENT_DEAD_HEAD_R62_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$HELDOUT_CALIBRATION_R63_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$LOG_ODDS_CALIBRATION_R64_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$BRIDGE_VALUE_R65_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$MEMBER_REWEIGHT_R66_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$DOUBLE_ESTIMATION_R67_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$ALL_BRIDGE_R68_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$CORRECTED_ROUTER_R69_PROTOCOL" >/dev/null
  "$STATIC_PYTHON" -m json.tool "$CROSSFIT_BRIDGE_R70_PROTOCOL" >/dev/null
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
    "$HERE/router_failure_diagnosis_r45.py" \
    "$HERE/r40_crossing_inversion_replay_r46.py"
  "$STATIC_PYTHON" -m py_compile \
    "$HERE/preparation_r47/bootstrap_stochastic.py" \
    "$HERE/preparation_r47/collect_alignment.py" \
    "$HERE/preparation_r47/test_r47.py" \
    "$HERE/routing_aligned_gate_r48.py" \
    "$HERE/test_routing_aligned_gate_r48.py" \
    "$HERE/native_r47_multiseed_r49.py" \
    "$HERE/test_native_r47_multiseed_r49.py" \
    "$HERE/native_r47_failure_audit_r50.py" \
    "$HERE/test_native_r47_failure_audit_r50.py" \
    "$HERE/r47_first_flip_candidate_replay_r51.py" \
    "$HERE/test_r47_first_flip_candidate_replay_r51.py" \
    "$HERE/native_r47_flip_discrimination_r52.py" \
    "$HERE/test_native_r47_flip_discrimination_r52.py" \
    "$HERE/posture_density_flip_readout_r53.py" \
    "$HERE/test_posture_density_flip_readout_r53.py" \
    "$HERE/posture_density_router_r54.py" \
    "$HERE/target_candidate_router_r55.py" \
    "$HERE/test_target_candidate_router_r55.py" \
    "$HERE/extended_budget_diagnostic_r56.py" \
    "$HERE/test_extended_budget_diagnostic_r56.py" \
    "$HERE/direct_target_model_audit_r57.py" \
    "$HERE/test_direct_target_model_audit_r57.py" \
    "$HERE/r55_score_decomposition_r58.py" \
    "$HERE/test_r55_score_decomposition_r58.py" \
    "$HERE/r59_value_tables.py" \
    "$HERE/r55_continuation_source_r59.py" \
    "$HERE/test_r55_continuation_source_r59.py" \
    "$HERE/r55_bridge_lineage_r60.py" \
    "$HERE/test_r55_bridge_lineage_r60.py" \
    "$HERE/dead_outcome_head_r61.py" \
    "$HERE/test_dead_outcome_head_r61.py" \
    "$HERE/incident_dead_outcome_head_r62.py" \
    "$HERE/test_incident_dead_outcome_head_r62.py" \
    "$HERE/r53_heldout_calibration_r63.py" \
    "$HERE/test_r53_heldout_calibration_r63.py" \
    "$HERE/r53_log_odds_calibration_r64.py" \
    "$HERE/test_r53_log_odds_calibration_r64.py" \
    "$HERE/r55_bridge_value_decomposition_r65.py" \
    "$HERE/test_r55_bridge_value_decomposition_r65.py" \
    "$HERE/r55_member_reweighting_r66.py" \
    "$HERE/test_r55_member_reweighting_r66.py" \
    "$HERE/r55_double_estimation_target_r67.py" \
    "$HERE/test_r55_double_estimation_target_r67.py" \
    "$HERE/r55_all_bridge_reselection_r68.py" \
    "$HERE/test_r55_all_bridge_reselection_r68.py" \
    "$HERE/r68_corrected_router_upper_bound_r69.py" \
    "$HERE/test_r68_corrected_router_upper_bound_r69.py" \
    "$HERE/crossfit_bridge_router_r70.py" \
    "$HERE/test_crossfit_bridge_router_r70.py"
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
    "$HERE/hidden_r40_development_r43.py" \
    "$HERE/test_hidden_r40_development_r43.py" \
    "$HERE/hard_topological_routing_r44.py" \
    "$HERE/test_hard_topological_routing_r44.py" \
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
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_hidden_r40_development_r43 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_hard_topological_routing_r44 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.test_r23 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r47.test_r47 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_routing_aligned_gate_r48 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_native_r47_multiseed_r49 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_native_r47_failure_audit_r50 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_r47_first_flip_candidate_replay_r51 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_native_r47_flip_discrimination_r52 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_posture_density_flip_readout_r53 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_target_candidate_router_r55 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_extended_budget_diagnostic_r56 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_direct_target_model_audit_r57 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_r55_score_decomposition_r58 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_r55_continuation_source_r59 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_r55_bridge_lineage_r60 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_dead_outcome_head_r61 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_incident_dead_outcome_head_r62 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_r53_heldout_calibration_r63 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_r53_log_odds_calibration_r64 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_r55_bridge_value_decomposition_r65 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_r55_member_reweighting_r66 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_r55_double_estimation_target_r67 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_r55_all_bridge_reselection_r68 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_r68_corrected_router_upper_bound_r69 \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.test_crossfit_bridge_router_r70 \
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

prepare_tfsn_routing_aligned_r47() {
  local preparation_seed="$1"
  local preparation_protocol="$ROUTING_ALIGNED_R47_PROTOCOL"
  if [[ "$preparation_seed" != "0" ]]; then
    preparation_protocol="$ROUTING_ALIGNED_R47_MULTI_PROTOCOL"
  fi
  local preparation_out="$OUT/preparation_seed${preparation_seed}_r47"
  "$STATIC_PYTHON" "$HERE/audit_preparation_protocol.py" \
    --protocol "$preparation_protocol" \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --preparation-seed "$preparation_seed" \
    --output "$preparation_out/audit/protocol.json"
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.collect_bootstrap \
    --protocol "$preparation_protocol" \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --dataset-audit "$AUDIT/dataset.json" --train-dataset "$TRAIN_DATASET" \
    --preparation-seed "$preparation_seed" --output "$preparation_out"
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.prepare_stage \
    --stage bootstrap --output "$preparation_out" --device cuda \
    --protocol "$preparation_protocol" \
    --preparation-seed "$preparation_seed" \
    --executor-checkpoint-sha256 3c8cdfcae99399d70ff5de0407f5b641b6b7fc8cb4c9d33ce8edb1326de187cd \
    prepare-runtime
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r47.bootstrap_stochastic \
    --protocol "$preparation_protocol" \
    --preparation-seed "$preparation_seed" \
    --stage bootstrap --output "$preparation_out" --device cuda
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r47.collect_alignment \
    --protocol "$preparation_protocol" \
    --executor-freeze "$EXECUTOR_FREEZE" --train-dataset "$TRAIN_DATASET" \
    --preparation-seed "$preparation_seed" \
    --output "$preparation_out" --device cuda
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.prepare_stage \
    --stage final --output "$preparation_out" --device cuda \
    --protocol "$preparation_protocol" \
    --preparation-seed "$preparation_seed" \
    --executor-checkpoint-sha256 3c8cdfcae99399d70ff5de0407f5b641b6b7fc8cb4c9d33ce8edb1326de187cd \
    prepare-runtime
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r47.bootstrap_stochastic \
    --protocol "$preparation_protocol" \
    --preparation-seed "$preparation_seed" \
    --stage final --output "$preparation_out" --device cuda
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.audit_bridges \
    --preparation "$preparation_out" \
    --output "$preparation_out/audit/bridge_wall_crossing.json"
  "$STATIC_PYTHON" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.preparation_r23.audit_final \
    --protocol "$preparation_protocol" \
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

hidden_r43_args() {
  printf '%s\n' \
    --r40-protocol "$STOCHASTIC_R40_PROTOCOL" \
    --preparation "$PREPARATION_OUT" \
    --preparation-protocol "$PREPARATION_PROTOCOL" \
    --preparation-seed 0 \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --adoption "$STOCHASTIC_R40_ADOPTION" \
    --panel "$HIDDEN_R30_PANEL" \
    --output "$HIDDEN_R43_OUT"
}

audit_hidden_r40_development_r43() {
  mapfile -t hidden_args < <(hidden_r43_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.hidden_r40_development_r43 \
    audit "${hidden_args[@]}" --device cpu
}

evaluate_hidden_r40_development_r43() {
  mapfile -t hidden_args < <(hidden_r43_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.hidden_r40_development_r43 \
    evaluate "${hidden_args[@]}" --device cuda
}

hard_routing_r44_args() {
  printf '%s\n' \
    --protocol "$HARD_ROUTING_R44_PROTOCOL" \
    --r40-protocol "$STOCHASTIC_R40_PROTOCOL" \
    --preparation "$PREPARATION_OUT" \
    --preparation-protocol "$PREPARATION_PROTOCOL" \
    --preparation-seed 0 \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --adoption "$STOCHASTIC_R40_ADOPTION" \
    --panel "$HARD_ROUTING_R44_PANEL" \
    --output "$HARD_ROUTING_R44_OUT"
}

freeze_hard_topological_routing_r44() {
  mapfile -t hard_args < <(hard_routing_r44_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.hard_topological_routing_r44 \
    freeze-panel "${hard_args[@]}" --device cpu
}

audit_hard_topological_routing_r44() {
  mapfile -t hard_args < <(hard_routing_r44_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.hard_topological_routing_r44 \
    audit "${hard_args[@]}" --device cpu
}

evaluate_hard_topological_routing_r44() {
  mapfile -t hard_args < <(hard_routing_r44_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.hard_topological_routing_r44 \
    evaluate "${hard_args[@]}" --device cuda
}

routing_aligned_r48_args() {
  printf '%s\n' \
    --protocol "$ROUTING_ALIGNED_R48_PROTOCOL" \
    --r44-protocol "$HARD_ROUTING_R44_PROTOCOL" \
    --preparation "$ROUTING_ALIGNED_R47_OUT" \
    --preparation-protocol "$ROUTING_ALIGNED_R47_PROTOCOL" \
    --preparation-seed 0 \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --panel "$HARD_ROUTING_R44_PANEL" \
    --r44-summary "$HARD_ROUTING_R44_OUT/summary.json" \
    --final-audit "$ROUTING_ALIGNED_R47_OUT/audit/final_specification.json" \
    --transitions "$ROUTING_ALIGNED_R47_OUT/final/stochastic_r40_r47/metadata.json" \
    --output "$ROUTING_ALIGNED_R48_OUT"
}

audit_routing_aligned_r47_hard_r48() {
  mapfile -t routing_aligned_args < <(routing_aligned_r48_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.routing_aligned_gate_r48 \
    audit "${routing_aligned_args[@]}" --device cpu
}

evaluate_routing_aligned_r47_hard_r48() {
  mapfile -t routing_aligned_args < <(routing_aligned_r48_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.routing_aligned_gate_r48 \
    evaluate "${routing_aligned_args[@]}" --device cuda
}

native_r47_r49_args() {
  printf '%s\n' \
    --protocol "$NATIVE_R47_R49_PROTOCOL" \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --output "$NATIVE_R47_R49_OUT"
}

audit_native_r47_multiseed_r49() {
  mapfile -t native_r47_args < <(native_r47_r49_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.native_r47_multiseed_r49 \
    audit "${native_r47_args[@]}" --device cpu
}

evaluate_native_r47_multiseed_r49() {
  mapfile -t native_r47_args < <(native_r47_r49_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.native_r47_multiseed_r49 \
    evaluate "${native_r47_args[@]}" --device cuda
}

evaluate_native_r47_seed0_r49() {
  mapfile -t native_r47_args < <(native_r47_r49_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.native_r47_multiseed_r49 \
    evaluate-seed "${native_r47_args[@]}" \
    --preparation-seed 0 --device cuda
}

audit_native_r47_failures_r50() {
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.native_r47_failure_audit_r50 \
    --protocol "$NATIVE_R47_FAILURE_R50_PROTOCOL" \
    --output "$NATIVE_R47_FAILURE_R50_OUT"
}

replay_r47_first_flip_candidates_r51() {
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r47_first_flip_candidate_replay_r51 \
    --protocol "$FIRST_FLIP_R51_PROTOCOL" \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --device cuda \
    --output "$FIRST_FLIP_R51_OUT" \
    --candidates "$FIRST_FLIP_R51_CANDIDATES"
}

audit_native_r47_flip_discrimination_r52() {
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.native_r47_flip_discrimination_r52 \
    --protocol "$FLIP_R52_PROTOCOL" \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --device cuda \
    --output "$FLIP_R52_OUT" \
    --artifact "$FLIP_R52_ARTIFACT"
}

audit_posture_density_flip_readout_r53() {
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.posture_density_flip_readout_r53 \
    --protocol "$FLIP_R53_PROTOCOL" \
    --device cpu \
    --output "$FLIP_R53_OUT" \
    --artifact "$FLIP_R53_ARTIFACT"
}

posture_density_r54_args() {
  printf '%s\n' \
    --protocol "$DENSITY_R54_PROTOCOL" \
    --r44-protocol "$HARD_ROUTING_R44_PROTOCOL" \
    --preparation "$ROUTING_ALIGNED_R47_OUT" \
    --preparation-protocol "$ROUTING_ALIGNED_R47_PROTOCOL" \
    --preparation-seed 0 \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --panel "$HARD_ROUTING_R44_PANEL" \
    --output "$DENSITY_R54_OUT"
}

prepare_posture_density_router_r54() {
  mapfile -t density_args < <(posture_density_r54_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.posture_density_router_r54 \
    prepare-transitions "${density_args[@]}" --device cuda
}

audit_posture_density_router_r54() {
  mapfile -t density_args < <(posture_density_r54_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.posture_density_router_r54 \
    audit "${density_args[@]}" --device cpu
}

evaluate_posture_density_router_r54() {
  mapfile -t density_args < <(posture_density_r54_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.posture_density_router_r54 \
    evaluate "${density_args[@]}" --device cuda
}

target_candidate_r55_args() {
  printf '%s\n' \
    --protocol "$TARGET_R55_PROTOCOL" \
    --r44-protocol "$HARD_ROUTING_R44_PROTOCOL" \
    --preparation "$ROUTING_ALIGNED_R47_OUT" \
    --preparation-protocol "$ROUTING_ALIGNED_R47_PROTOCOL" \
    --preparation-seed 0 \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --panel "$HARD_ROUTING_R44_PANEL" \
    --output "$TARGET_R55_OUT"
}

audit_target_candidate_router_r55() {
  mapfile -t target_args < <(target_candidate_r55_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.target_candidate_router_r55 \
    audit "${target_args[@]}" --device cpu
}

evaluate_target_candidate_router_r55() {
  mapfile -t target_args < <(target_candidate_r55_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.target_candidate_router_r55 \
    evaluate "${target_args[@]}" --device cuda
}

extended_budget_r56_args() {
  printf '%s\n' \
    --protocol "$BUDGET_R56_PROTOCOL" \
    --r44-protocol "$HARD_ROUTING_R44_PROTOCOL" \
    --preparation "$ROUTING_ALIGNED_R47_OUT" \
    --preparation-protocol "$ROUTING_ALIGNED_R47_PROTOCOL" \
    --preparation-seed 0 \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --panel "$HARD_ROUTING_R44_PANEL" \
    --output "$BUDGET_R56_OUT"
}

audit_extended_budget_r56() {
  mapfile -t budget_args < <(extended_budget_r56_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.extended_budget_diagnostic_r56 \
    audit "${budget_args[@]}" --device cpu
}

evaluate_extended_budget_r56() {
  mapfile -t budget_args < <(extended_budget_r56_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.extended_budget_diagnostic_r56 \
    evaluate "${budget_args[@]}" --device cuda
}

direct_target_r57_args() {
  printf '%s\n' \
    --protocol "$DIRECT_TARGET_R57_PROTOCOL" \
    --r55-protocol "$TARGET_R55_PROTOCOL" \
    --r44-protocol "$HARD_ROUTING_R44_PROTOCOL" \
    --preparation "$ROUTING_ALIGNED_R47_OUT" \
    --preparation-protocol "$ROUTING_ALIGNED_R47_PROTOCOL" \
    --preparation-seed 0 \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --panel "$HARD_ROUTING_R44_PANEL" \
    --output "$DIRECT_TARGET_R57_OUT"
}

audit_direct_target_model_r57() {
  mapfile -t direct_target_args < <(direct_target_r57_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.direct_target_model_audit_r57 \
    audit "${direct_target_args[@]}" --device cpu
}

evaluate_direct_target_model_r57() {
  mapfile -t direct_target_args < <(direct_target_r57_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.direct_target_model_audit_r57 \
    evaluate "${direct_target_args[@]}" --device cuda
}

score_decomposition_r58_args() {
  printf '%s\n' \
    --protocol "$SCORE_DECOMPOSITION_R58_PROTOCOL" \
    --r55-protocol "$TARGET_R55_PROTOCOL" \
    --r44-protocol "$HARD_ROUTING_R44_PROTOCOL" \
    --preparation "$ROUTING_ALIGNED_R47_OUT" \
    --preparation-protocol "$ROUTING_ALIGNED_R47_PROTOCOL" \
    --preparation-seed 0 \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --panel "$HARD_ROUTING_R44_PANEL" \
    --output "$SCORE_DECOMPOSITION_R58_OUT"
}

audit_r55_score_decomposition_r58() {
  mapfile -t decomposition_args < <(score_decomposition_r58_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r55_score_decomposition_r58 \
    audit "${decomposition_args[@]}" --device cpu
}

replay_r55_score_decomposition_r58() {
  mapfile -t decomposition_args < <(score_decomposition_r58_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r55_score_decomposition_r58 \
    replay "${decomposition_args[@]}" --device cuda
}

continuation_source_r59_args() {
  printf '%s\n' \
    --protocol "$CONTINUATION_SOURCE_R59_PROTOCOL" \
    --r58-protocol "$SCORE_DECOMPOSITION_R58_PROTOCOL" \
    --r58-report "$SCORE_DECOMPOSITION_R58_OUT/report.json" \
    --r58-artifact "$SCORE_DECOMPOSITION_R58_OUT/decision_decomposition.npz" \
    --r55-protocol "$TARGET_R55_PROTOCOL" \
    --r44-protocol "$HARD_ROUTING_R44_PROTOCOL" \
    --preparation "$ROUTING_ALIGNED_R47_OUT" \
    --preparation-protocol "$ROUTING_ALIGNED_R47_PROTOCOL" \
    --preparation-seed 0 \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --panel "$HARD_ROUTING_R44_PANEL" \
    --output "$CONTINUATION_SOURCE_R59_OUT"
}

audit_r55_continuation_source_r59() {
  mapfile -t continuation_args < <(continuation_source_r59_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r55_continuation_source_r59 \
    audit "${continuation_args[@]}" --device cpu
}

replay_r55_continuation_source_r59() {
  mapfile -t continuation_args < <(continuation_source_r59_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r55_continuation_source_r59 \
    replay "${continuation_args[@]}" --device cuda
}

bridge_lineage_r60_args() {
  printf '%s\n' \
    --protocol "$BRIDGE_LINEAGE_R60_PROTOCOL" \
    --preparation "$ROUTING_ALIGNED_R47_OUT" \
    --preparation-protocol "$ROUTING_ALIGNED_R47_PROTOCOL" \
    --output "$BRIDGE_LINEAGE_R60_OUT"
}

audit_r55_bridge_lineage_r60() {
  mapfile -t lineage_args < <(bridge_lineage_r60_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r55_bridge_lineage_r60 \
    audit "${lineage_args[@]}" --device cpu
}

diagnose_r55_bridge_lineage_r60() {
  mapfile -t lineage_args < <(bridge_lineage_r60_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r55_bridge_lineage_r60 \
    run "${lineage_args[@]}" --device cuda
}

audit_dead_outcome_head_r61() {
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.dead_outcome_head_r61 \
    preflight --protocol "$DEAD_HEAD_R61_PROTOCOL" \
    --output "$DEAD_HEAD_R61_OUT" --device cpu
}

train_dead_outcome_head_r61() {
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.dead_outcome_head_r61 \
    train-and-gate --protocol "$DEAD_HEAD_R61_PROTOCOL" \
    --output "$DEAD_HEAD_R61_OUT" --device cuda
}

audit_incident_dead_outcome_head_r62() {
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.incident_dead_outcome_head_r62 \
    preflight --protocol "$INCIDENT_DEAD_HEAD_R62_PROTOCOL" \
    --output "$INCIDENT_DEAD_HEAD_R62_OUT" --device cpu
}

train_incident_dead_outcome_head_r62() {
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.incident_dead_outcome_head_r62 \
    train-and-gate --protocol "$INCIDENT_DEAD_HEAD_R62_PROTOCOL" \
    --output "$INCIDENT_DEAD_HEAD_R62_OUT" --device cuda
}

audit_r53_heldout_calibration_r63() {
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r53_heldout_calibration_r63 \
    preflight --protocol "$HELDOUT_CALIBRATION_R63_PROTOCOL" \
    --output "$HELDOUT_CALIBRATION_R63_OUT" --device cpu
}

evaluate_r53_heldout_calibration_r63() {
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r53_heldout_calibration_r63 \
    evaluate --protocol "$HELDOUT_CALIBRATION_R63_PROTOCOL" \
    --output "$HELDOUT_CALIBRATION_R63_OUT" --device cuda
}

log_odds_calibration_r64_args() {
  printf '%s\n' \
    --protocol "$LOG_ODDS_CALIBRATION_R64_PROTOCOL" \
    --r58-protocol "$SCORE_DECOMPOSITION_R58_PROTOCOL" \
    --r58-report "$SCORE_DECOMPOSITION_R58_OUT/report.json" \
    --r58-artifact "$SCORE_DECOMPOSITION_R58_OUT/decision_decomposition.npz" \
    --r55-protocol "$TARGET_R55_PROTOCOL" \
    --r44-protocol "$HARD_ROUTING_R44_PROTOCOL" \
    --preparation "$ROUTING_ALIGNED_R47_OUT" \
    --preparation-protocol "$ROUTING_ALIGNED_R47_PROTOCOL" \
    --preparation-seed 0 \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --panel "$HARD_ROUTING_R44_PANEL" \
    --output "$LOG_ODDS_CALIBRATION_R64_OUT"
}

audit_r53_log_odds_calibration_r64() {
  mapfile -t calibration_args < <(log_odds_calibration_r64_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r53_log_odds_calibration_r64 \
    audit "${calibration_args[@]}" --device cpu
}

run_r53_log_odds_calibration_r64() {
  mapfile -t calibration_args < <(log_odds_calibration_r64_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r53_log_odds_calibration_r64 \
    run "${calibration_args[@]}" --device cuda
}

bridge_value_r65_args() {
  printf '%s\n' \
    --protocol "$BRIDGE_VALUE_R65_PROTOCOL" \
    --preparation "$ROUTING_ALIGNED_R47_OUT" \
    --preparation-protocol "$ROUTING_ALIGNED_R47_PROTOCOL" \
    --output "$BRIDGE_VALUE_R65_OUT"
}

audit_r55_bridge_value_r65() {
  mapfile -t bridge_value_args < <(bridge_value_r65_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r55_bridge_value_decomposition_r65 \
    preflight "${bridge_value_args[@]}" --device cpu
}

diagnose_r55_bridge_value_r65() {
  mapfile -t bridge_value_args < <(bridge_value_r65_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r55_bridge_value_decomposition_r65 \
    run "${bridge_value_args[@]}" --device cuda
}

member_reweight_r66_args() {
  printf '%s\n' \
    --protocol "$MEMBER_REWEIGHT_R66_PROTOCOL" \
    --r58-protocol "$SCORE_DECOMPOSITION_R58_PROTOCOL" \
    --r58-report "$SCORE_DECOMPOSITION_R58_OUT/report.json" \
    --r58-artifact "$SCORE_DECOMPOSITION_R58_OUT/decision_decomposition.npz" \
    --r55-protocol "$TARGET_R55_PROTOCOL" \
    --r44-protocol "$HARD_ROUTING_R44_PROTOCOL" \
    --preparation "$ROUTING_ALIGNED_R47_OUT" \
    --preparation-protocol "$ROUTING_ALIGNED_R47_PROTOCOL" \
    --preparation-seed 0 \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --panel "$HARD_ROUTING_R44_PANEL" \
    --output "$MEMBER_REWEIGHT_R66_OUT"
}

audit_r55_member_reweight_r66() {
  mapfile -t member_args < <(member_reweight_r66_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r55_member_reweighting_r66 \
    audit "${member_args[@]}" --device cpu
}

diagnose_r55_member_reweight_r66() {
  mapfile -t member_args < <(member_reweight_r66_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r55_member_reweighting_r66 \
    run "${member_args[@]}" --device cuda
}

double_estimation_r67_args() {
  printf '%s\n' \
    --protocol "$DOUBLE_ESTIMATION_R67_PROTOCOL" \
    --preparation "$ROUTING_ALIGNED_R47_OUT" \
    --preparation-protocol "$ROUTING_ALIGNED_R47_PROTOCOL" \
    --output "$DOUBLE_ESTIMATION_R67_OUT"
}

audit_r55_double_estimation_r67() {
  mapfile -t double_args < <(double_estimation_r67_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r55_double_estimation_target_r67 \
    preflight "${double_args[@]}" --device cpu
}

diagnose_r55_double_estimation_r67() {
  mapfile -t double_args < <(double_estimation_r67_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r55_double_estimation_target_r67 \
    run "${double_args[@]}" --device cuda
}

all_bridge_r68_args() {
  printf '%s\n' \
    --protocol "$ALL_BRIDGE_R68_PROTOCOL" \
    --preparation "$ROUTING_ALIGNED_R47_OUT" \
    --preparation-protocol "$ROUTING_ALIGNED_R47_PROTOCOL" \
    --output "$ALL_BRIDGE_R68_OUT"
}

audit_r55_all_bridge_r68() {
  mapfile -t bridge_args < <(all_bridge_r68_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r55_all_bridge_reselection_r68 \
    preflight "${bridge_args[@]}" --device cpu
}

diagnose_r55_all_bridge_r68() {
  mapfile -t bridge_args < <(all_bridge_r68_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r55_all_bridge_reselection_r68 \
    run "${bridge_args[@]}" --device cuda
}

corrected_router_r69_args() {
  printf '%s\n' \
    --protocol "$CORRECTED_ROUTER_R69_PROTOCOL" \
    --r55-protocol "$TARGET_R55_PROTOCOL" \
    --r44-protocol "$HARD_ROUTING_R44_PROTOCOL" \
    --preparation "$ROUTING_ALIGNED_R47_OUT" \
    --preparation-protocol "$ROUTING_ALIGNED_R47_PROTOCOL" \
    --preparation-seed 0 \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --output "$CORRECTED_ROUTER_R69_OUT"
}

audit_corrected_router_r69() {
  mapfile -t corrected_args < <(corrected_router_r69_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r68_corrected_router_upper_bound_r69 \
    preflight "${corrected_args[@]}" --device cpu
}

precompute_corrected_router_r69() {
  mapfile -t corrected_args < <(corrected_router_r69_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r68_corrected_router_upper_bound_r69 \
    precompute "${corrected_args[@]}" --device cuda
}

evaluate_corrected_router_r69() {
  mapfile -t corrected_args < <(corrected_router_r69_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r68_corrected_router_upper_bound_r69 \
    evaluate "${corrected_args[@]}" --device cuda
}

crossfit_bridge_r70_args() {
  printf '%s\n' \
    --protocol "$CROSSFIT_BRIDGE_R70_PROTOCOL" \
    --r55-protocol "$TARGET_R55_PROTOCOL" \
    --r44-protocol "$HARD_ROUTING_R44_PROTOCOL" \
    --preparation "$ROUTING_ALIGNED_R47_OUT" \
    --preparation-protocol "$ROUTING_ALIGNED_R47_PROTOCOL" \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --output "$CROSSFIT_BRIDGE_R70_OUT"
}

audit_crossfit_bridge_r70() {
  mapfile -t crossfit_args < <(crossfit_bridge_r70_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.crossfit_bridge_router_r70 \
    "${crossfit_args[@]}" --device cpu audit
}

train_crossfit_bridge_r70() {
  mapfile -t crossfit_args < <(crossfit_bridge_r70_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.crossfit_bridge_router_r70 \
    "${crossfit_args[@]}" --device cuda train
}

prepare_crossfit_bridge_transitions_r70() {
  mapfile -t crossfit_args < <(crossfit_bridge_r70_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.crossfit_bridge_router_r70 \
    "${crossfit_args[@]}" --device cuda prepare-transitions
}

precompute_crossfit_bridge_r70() {
  mapfile -t crossfit_args < <(crossfit_bridge_r70_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.crossfit_bridge_router_r70 \
    "${crossfit_args[@]}" --device cuda precompute
}

evaluate_crossfit_bridge_r70() {
  mapfile -t crossfit_args < <(crossfit_bridge_r70_args)
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.crossfit_bridge_router_r70 \
    "${crossfit_args[@]}" --device cuda evaluate
}

diagnose_r40_failures_r45() {
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.router_failure_diagnosis_r45 \
    --protocol "$FAILURE_R45_PROTOCOL" \
    --output "$FAILURE_R45_OUT"
}

replay_r40_crossing_inversions_r46() {
  "$PYTHON_BIN" -m \
    projects.tfsn_consequence_value_iteration.ogbench_antmaze_large.r40_crossing_inversion_replay_r46 \
    --protocol "$CROSSING_R46_PROTOCOL" \
    --r40-protocol "$STOCHASTIC_R40_PROTOCOL" \
    --preparation "$PREPARATION_OUT" \
    --preparation-protocol "$PREPARATION_PROTOCOL" \
    --preparation-seed 0 \
    --executor-freeze "$EXECUTOR_FREEZE" \
    --train-dataset "$TRAIN_DATASET" \
    --validation-dataset "$VALIDATION_DATASET" \
    --adoption "$STOCHASTIC_R40_ADOPTION" \
    --device "${R46_DEVICE:-cuda}" \
    --output "$CROSSING_R46_OUT/report.json" \
    --states "$CROSSING_R46_OUT/full_states.npz"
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
  audit-hidden-r40-development-r43)
    verify; runtime; dataset
    audit_hidden_r40_development_r43
    ;;
  evaluate-hidden-r40-development-r43)
    verify; runtime; gpu; dataset
    evaluate_hidden_r40_development_r43
    ;;
  freeze-hard-topological-routing-r44)
    verify; runtime; dataset
    freeze_hard_topological_routing_r44
    ;;
  audit-hard-topological-routing-r44)
    verify; runtime; dataset
    audit_hard_topological_routing_r44
    ;;
  evaluate-hard-topological-routing-r44)
    verify; runtime; gpu; dataset
    audit_hard_topological_routing_r44
    evaluate_hard_topological_routing_r44
    ;;
  audit-routing-aligned-r47-hard-r48)
    verify; runtime; dataset
    audit_routing_aligned_r47_hard_r48
    ;;
  evaluate-routing-aligned-r47-hard-r48)
    verify; runtime; gpu; dataset
    audit_routing_aligned_r47_hard_r48
    evaluate_routing_aligned_r47_hard_r48
    ;;
  audit-native-r47-multiseed-r49)
    verify; runtime; dataset
    audit_native_r47_multiseed_r49
    ;;
  evaluate-native-r47-multiseed-r49)
    verify; runtime; gpu; dataset
    audit_native_r47_multiseed_r49
    evaluate_native_r47_multiseed_r49
    ;;
  evaluate-native-r47-seed0-r49)
    verify; runtime; gpu; dataset
    evaluate_native_r47_seed0_r49
    ;;
  audit-native-r47-failures-r50)
    verify; runtime
    audit_native_r47_failures_r50
    ;;
  replay-r47-first-flip-candidates-r51)
    verify; runtime; gpu; dataset
    replay_r47_first_flip_candidates_r51
    ;;
  audit-native-r47-flip-discrimination-r52)
    verify; runtime; gpu; dataset
    audit_native_r47_flip_discrimination_r52
    ;;
  audit-posture-density-flip-readout-r53)
    verify; runtime
    audit_posture_density_flip_readout_r53
    ;;
  prepare-posture-density-router-r54)
    verify; runtime; gpu; dataset
    prepare_posture_density_router_r54
    ;;
  audit-posture-density-router-r54)
    verify; runtime; dataset
    audit_posture_density_router_r54
    ;;
  evaluate-posture-density-router-r54)
    verify; runtime; gpu; dataset
    audit_posture_density_router_r54
    evaluate_posture_density_router_r54
    ;;
  audit-target-candidate-router-r55)
    verify; runtime; dataset
    audit_target_candidate_router_r55
    ;;
  evaluate-target-candidate-router-r55)
    verify; runtime; gpu; dataset
    audit_target_candidate_router_r55
    evaluate_target_candidate_router_r55
    ;;
  audit-extended-budget-r56)
    verify; runtime; dataset
    audit_extended_budget_r56
    ;;
  evaluate-extended-budget-r56)
    verify; runtime; gpu; dataset
    audit_extended_budget_r56
    evaluate_extended_budget_r56
    ;;
  audit-direct-target-model-r57)
    verify; runtime; dataset
    audit_direct_target_model_r57
    ;;
  evaluate-direct-target-model-r57)
    verify; runtime; gpu; dataset
    audit_direct_target_model_r57
    evaluate_direct_target_model_r57
    ;;
  audit-r55-score-decomposition-r58)
    verify; runtime; dataset
    audit_r55_score_decomposition_r58
    ;;
  replay-r55-score-decomposition-r58)
    verify; runtime; gpu; dataset
    audit_r55_score_decomposition_r58
    replay_r55_score_decomposition_r58
    ;;
  audit-r55-continuation-source-r59)
    verify; runtime; dataset
    audit_r55_continuation_source_r59
    ;;
  replay-r55-continuation-source-r59)
    verify; runtime; gpu; dataset
    replay_r55_continuation_source_r59
    ;;
  audit-r55-bridge-lineage-r60)
    verify; runtime; dataset
    audit_r55_bridge_lineage_r60
    ;;
  diagnose-r55-bridge-lineage-r60)
    verify; runtime; gpu; dataset
    audit_r55_bridge_lineage_r60
    diagnose_r55_bridge_lineage_r60
    ;;
  audit-dead-outcome-head-r61)
    verify; runtime
    audit_dead_outcome_head_r61
    ;;
  train-dead-outcome-head-r61)
    verify; runtime; gpu
    audit_dead_outcome_head_r61
    train_dead_outcome_head_r61
    ;;
  audit-incident-dead-outcome-head-r62)
    verify; runtime
    audit_incident_dead_outcome_head_r62
    ;;
  train-incident-dead-outcome-head-r62)
    verify; runtime; gpu
    audit_incident_dead_outcome_head_r62
    train_incident_dead_outcome_head_r62
    ;;
  audit-r53-heldout-calibration-r63)
    verify; runtime
    audit_r53_heldout_calibration_r63
    ;;
  evaluate-r53-heldout-calibration-r63)
    verify; runtime; gpu
    audit_r53_heldout_calibration_r63
    evaluate_r53_heldout_calibration_r63
    ;;
  audit-r53-log-odds-calibration-r64)
    verify; runtime
    audit_r53_log_odds_calibration_r64
    ;;
  run-r53-log-odds-calibration-r64)
    verify; runtime; gpu; dataset
    audit_r53_log_odds_calibration_r64
    run_r53_log_odds_calibration_r64
    ;;
  audit-r55-bridge-value-r65)
    verify; runtime
    audit_r55_bridge_value_r65
    ;;
  diagnose-r55-bridge-value-r65)
    verify; runtime; gpu; dataset
    audit_r55_bridge_value_r65
    diagnose_r55_bridge_value_r65
    ;;
  audit-r55-member-reweight-r66)
    verify; runtime
    audit_r55_member_reweight_r66
    ;;
  diagnose-r55-member-reweight-r66)
    verify; runtime; gpu; dataset
    audit_r55_member_reweight_r66
    diagnose_r55_member_reweight_r66
    ;;
  audit-r55-double-estimation-r67)
    verify; runtime
    audit_r55_double_estimation_r67
    ;;
  diagnose-r55-double-estimation-r67)
    verify; runtime; gpu; dataset
    audit_r55_double_estimation_r67
    diagnose_r55_double_estimation_r67
    ;;
  audit-r55-all-bridge-r68)
    verify; runtime
    audit_r55_all_bridge_r68
    ;;
  diagnose-r55-all-bridge-r68)
    verify; runtime; gpu; dataset
    audit_r55_all_bridge_r68
    diagnose_r55_all_bridge_r68
    ;;
  audit-r68-corrected-router-r69)
    verify; runtime; dataset
    audit_corrected_router_r69
    ;;
  precompute-r68-corrected-router-r69)
    verify; runtime; gpu; dataset
    audit_corrected_router_r69
    precompute_corrected_router_r69
    ;;
  evaluate-r68-corrected-router-r69)
    verify; runtime; gpu; dataset
    audit_corrected_router_r69
    evaluate_corrected_router_r69
    ;;
  audit-crossfit-bridges-r70)
    verify; runtime; dataset
    audit_crossfit_bridge_r70
    ;;
  prepare-crossfit-bridges-r70)
    verify; runtime; gpu; dataset
    audit_crossfit_bridge_r70
    train_crossfit_bridge_r70
    prepare_crossfit_bridge_transitions_r70
    ;;
  precompute-crossfit-hard-r70)
    verify; runtime; gpu; dataset
    audit_crossfit_bridge_r70
    precompute_crossfit_bridge_r70
    ;;
  evaluate-crossfit-hard-r70)
    verify; runtime; gpu; dataset
    audit_crossfit_bridge_r70
    evaluate_crossfit_bridge_r70
    ;;
  diagnose-r40-failures-r45)
    diagnose_r40_failures_r45
    ;;
  replay-r40-crossing-inversions-r46)
    replay_r40_crossing_inversions_r46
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
  prepare-routing-aligned-r47-seed0)
    verify; runtime; gpu; dataset
    prepare_tfsn_routing_aligned_r47 0
    ;;
  prepare-routing-aligned-r47-seed1)
    verify; runtime; gpu; dataset
    prepare_tfsn_routing_aligned_r47 1
    ;;
  prepare-routing-aligned-r47-seed2)
    verify; runtime; gpu; dataset
    prepare_tfsn_routing_aligned_r47 2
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
    echo "Usage: $0 {verify|runtime|gpu|download|preflight|train-executor-seed0|record-executor-seed0|freeze-executor-audit-seed0|audit-executor-seed0|audit-executor-adaptive-reach-seed0|audit-preparation-protocol|collect-preparation-bootstrap-seed0|prepare-bootstrap-runtime-seed0|collect-preparation-alignment-seed0|prepare-final-runtime-seed0|audit-final-bridges-seed0|audit-final-preparation-seed0|prepare-tfsn-seed0|prepare-routing-aligned-r47-seed0|prepare-routing-aligned-r47-seed1|prepare-routing-aligned-r47-seed2|freeze-supplied-goal-development-r29|audit-supplied-goal-development-r29|evaluate-supplied-goal-development-r29|diagnose-router-start-values-r33|diagnose-router-efficiency-r34|audit-independent-episode-r35|evaluate-independent-episode-r35|audit-first-arrival-router-r36|evaluate-first-arrival-router-r36|freeze-long-route-panel-r37|audit-long-route-paired-r37|evaluate-long-route-paired-r37|evaluate-direct-xy-command-r38|prepare-stochastic-transitions-r39|audit-stochastic-landing-router-r39|evaluate-stochastic-landing-router-r39|adopt-stochastic-transitions-r40|audit-stochastic-landing-router-r40|evaluate-stochastic-landing-router-r40|freeze-paired-routing-panel-r41|audit-paired-routing-panel-r41|evaluate-paired-routing-panel-r41|audit-native-r40-seed0-r42|evaluate-native-r40-seed0-r42|audit-hidden-r40-development-r43|evaluate-hidden-r40-development-r43|freeze-hard-topological-routing-r44|audit-hard-topological-routing-r44|evaluate-hard-topological-routing-r44|audit-routing-aligned-r47-hard-r48|evaluate-routing-aligned-r47-hard-r48|audit-native-r47-multiseed-r49|evaluate-native-r47-seed0-r49|evaluate-native-r47-multiseed-r49|audit-native-r47-failures-r50|replay-r47-first-flip-candidates-r51|audit-native-r47-flip-discrimination-r52|audit-posture-density-flip-readout-r53|prepare-posture-density-router-r54|audit-posture-density-router-r54|evaluate-posture-density-router-r54|audit-target-candidate-router-r55|evaluate-target-candidate-router-r55|audit-extended-budget-r56|evaluate-extended-budget-r56|audit-direct-target-model-r57|evaluate-direct-target-model-r57|audit-r55-score-decomposition-r58|replay-r55-score-decomposition-r58|audit-r55-continuation-source-r59|replay-r55-continuation-source-r59|audit-r55-bridge-lineage-r60|diagnose-r55-bridge-lineage-r60|audit-dead-outcome-head-r61|train-dead-outcome-head-r61|audit-incident-dead-outcome-head-r62|train-incident-dead-outcome-head-r62|audit-r53-heldout-calibration-r63|evaluate-r53-heldout-calibration-r63|audit-r53-log-odds-calibration-r64|run-r53-log-odds-calibration-r64|audit-r55-bridge-value-r65|diagnose-r55-bridge-value-r65|audit-r55-member-reweight-r66|diagnose-r55-member-reweight-r66|audit-r55-double-estimation-r67|diagnose-r55-double-estimation-r67|audit-r55-all-bridge-r68|diagnose-r55-all-bridge-r68|audit-r68-corrected-router-r69|precompute-r68-corrected-router-r69|evaluate-r68-corrected-router-r69|audit-crossfit-bridges-r70|prepare-crossfit-bridges-r70|precompute-crossfit-hard-r70|evaluate-crossfit-hard-r70|diagnose-r40-failures-r45|replay-r40-crossing-inversions-r46|finetune-executor-500k|audit-finetuned-executor-500k|finetune-executor-1m|audit-finetuned-executor-1m|finetune-mixed-executor-500k|audit-mixed-finetuned-executor-500k|finetune-mixed-executor-1m|audit-mixed-finetuned-executor-1m}" >&2
    exit 2
    ;;
esac
