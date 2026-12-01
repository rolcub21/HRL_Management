#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/../../.." && pwd)"
PYTHON="${PYTHON:-/home/ai_diagnosis/SG/.venv/bin/python}"
FETCH_VENDOR="/home/ai_diagnosis/SG/sn/third_party/gymnasium-robotics-fetch-v4"
export PYTHONPATH="${FETCH_VENDOR}:/home/ai_diagnosis/SG/sn:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-tfsn-fetchpush}"

case "${1:-}" in
  smoke)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.point1_transfer smoke --device cpu
    ;;
  prepare-full)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.point1_transfer prepare --profile full --device "${DEVICE:-cuda}"
    ;;
  evaluate-development)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.point1_transfer evaluate --profile full --device "${DEVICE:-cuda}"
    ;;
  summarize-development)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.point1_transfer summarize-existing --profile full --device cpu
    ;;
  evaluate-supplied-goal4)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.point1_transfer evaluate-supplied-goal4 --profile full --device "${DEVICE:-cuda}"
    ;;
  audit-learned-executor)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.learned_executor audit
    ;;
  freeze-learned-screen-bank)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.learned_executor freeze-screen-bank
    ;;
  learned-executor-status)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.learned_executor status
    ;;
  train-learned-executor)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.learned_executor train --device "${DEVICE:-cuda}"
    ;;
  screen-learned-executor)
    "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.learned_executor_inference screen
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.learned_executor gate
    ;;
  gate-learned-executor)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.learned_executor gate
    ;;
  audit-rl-zoo-executor)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor audit
    ;;
  freeze-rl-zoo-screen-bank)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor freeze-screen-bank
    ;;
  screen-rl-zoo-positive-control)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor screen-positive-control
    ;;
  gate-rl-zoo-positive-control)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor gate-positive-control
    ;;
  prepare-rl-zoo-executor)
    "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor audit
    "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor freeze-screen-bank
    "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor screen-positive-control
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor gate-positive-control
    ;;
  rl-zoo-executor-status)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor status
    ;;
  train-rl-zoo-executor)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor train --device "${DEVICE:-cuda}"
    ;;
  screen-rl-zoo-executor)
    "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor screen-candidate
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor gate-candidate
    ;;
  gate-rl-zoo-executor)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor gate-candidate
    ;;
  smoke-rl-zoo-transfer)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_transfer smoke --device cpu
    ;;
  prepare-rl-zoo-full)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_transfer prepare --profile full --device "${DEVICE:-cuda}"
    ;;
  evaluate-rl-zoo-development)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_transfer evaluate --profile full --device "${DEVICE:-cuda}"
    ;;
  audit-rl-zoo-r28-executor)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r28 audit
    ;;
  freeze-rl-zoo-r28-screen-bank)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r28 freeze-screen-bank
    ;;
  screen-rl-zoo-r28-positive-control)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r28 screen-positive-control
    ;;
  gate-rl-zoo-r28-positive-control)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r28 gate-positive-control
    ;;
  prepare-rl-zoo-r28-executor)
    "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r28 audit
    "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r28 freeze-screen-bank
    "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r28 screen-positive-control
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r28 gate-positive-control
    ;;
  rl-zoo-r28-executor-status)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r28 status
    ;;
  train-rl-zoo-r28-executor)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r28 train --device "${DEVICE:-cuda}"
    ;;
  screen-rl-zoo-r28-executor)
    "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r28 screen-candidate
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r28 gate-candidate
    ;;
  gate-rl-zoo-r28-executor)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r28 gate-candidate
    ;;
  audit-rl-zoo-r30-executor)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r30 audit
    ;;
  freeze-rl-zoo-r30-screen-bank)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r30 freeze-screen-bank
    ;;
  screen-rl-zoo-r30-positive-control)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r30 screen-positive-control
    ;;
  gate-rl-zoo-r30-positive-control)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r30 gate-positive-control
    ;;
  prepare-rl-zoo-r30-executor)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r30 prepare
    ;;
  rl-zoo-r30-executor-status)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r30 status
    ;;
  train-rl-zoo-r30-executor)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r30 train --device "${DEVICE:-cuda}"
    ;;
  screen-rl-zoo-r30-executor)
    "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r30 screen-candidate
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r30 gate-candidate
    ;;
  gate-rl-zoo-r30-executor)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r30 gate-candidate
    ;;
  audit-rl-zoo-r31-executor)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r31 audit
    ;;
  adopt-rl-zoo-r31-reference)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r31 adopt-r30-reference
    ;;
  prepare-rl-zoo-r31-executor)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r31 prepare
    ;;
  rl-zoo-r31-executor-status)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r31 status
    ;;
  train-rl-zoo-r31-executor)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r31 train --device "${DEVICE:-cuda}"
    ;;
  screen-rl-zoo-r31-executor)
    "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r31 screen-candidate
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r31 gate-candidate
    ;;
  gate-rl-zoo-r31-executor)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r31 gate-candidate
    ;;
  audit-rl-zoo-r32-rescreen)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r32 audit
    ;;
  freeze-rl-zoo-r32-screen-bank)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r32 freeze-screen-bank
    ;;
  prepare-rl-zoo-r32-rescreen)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r32 prepare
    ;;
  rl-zoo-r32-rescreen-status)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r32 status
    ;;
  screen-rl-zoo-r32-executor)
    "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r32 screen-candidate
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r32 gate-candidate
    ;;
  gate-rl-zoo-r32-executor)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_executor_r32 gate-candidate
    ;;
  audit-rl-zoo-r33-transfer)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_transfer_r33 audit --profile full --device cpu
    ;;
  rl-zoo-r33-transfer-status)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_transfer_r33 status
    ;;
  prepare-rl-zoo-r33-full)
    "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_transfer_r33 audit --profile full --device cpu
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_transfer_r33 prepare --profile full --device "${DEVICE:-cuda}"
    ;;
  audit-rl-zoo-r33-parallel)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_transfer_r33_parallel audit
    ;;
  preflight-rl-zoo-r33-parallel)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_transfer_r33_parallel preflight --bootstrap-workers "${BOOTSTRAP_WORKERS:-16}"
    ;;
  prepare-rl-zoo-r33-parallel)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_transfer_r33_parallel prepare --bootstrap-workers "${BOOTSTRAP_WORKERS:-16}" --alignment-workers "${ALIGNMENT_WORKERS:-4}" --device "${DEVICE:-cuda}"
    ;;
  evaluate-rl-zoo-r33-development)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_transfer_r33 evaluate --profile full --device "${DEVICE:-cuda}"
    ;;
  audit-rl-zoo-r37-seed1)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_transfer_multiseed_r37_parallel audit --preparation-seed 1
    ;;
  audit-rl-zoo-r37-seed2)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_transfer_multiseed_r37_parallel audit --preparation-seed 2
    ;;
  rl-zoo-r37-seed1-status)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_transfer_multiseed_r37_parallel status --preparation-seed 1
    ;;
  rl-zoo-r37-seed2-status)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_transfer_multiseed_r37_parallel status --preparation-seed 2
    ;;
  prepare-rl-zoo-r37-seed1)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_transfer_multiseed_r37_parallel prepare --preparation-seed 1 --bootstrap-workers "${BOOTSTRAP_WORKERS:-16}" --alignment-workers "${ALIGNMENT_WORKERS:-4}" --device "${DEVICE:-cuda}"
    ;;
  prepare-rl-zoo-r37-seed2)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_transfer_multiseed_r37_parallel prepare --preparation-seed 2 --bootstrap-workers "${BOOTSTRAP_WORKERS:-16}" --alignment-workers "${ALIGNMENT_WORKERS:-4}" --device "${DEVICE:-cuda}"
    ;;
  audit-mega-r39)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.mega_fetchpush_r39 audit
    ;;
  freeze-mega-r39-panel)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.mega_fetchpush_r39 freeze-panel
    ;;
  smoke-mega-r39)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.mega_fetchpush_r39 smoke
    ;;
  mega-r39-status)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.mega_fetchpush_r39 status
    ;;
  train-mega-r39-seed111)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.mega_fetchpush_r39 train --training-seed 111 --device "${DEVICE:-cuda}"
    ;;
  train-mega-r39-seed222)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.mega_fetchpush_r39 train --training-seed 222 --device "${DEVICE:-cuda}"
    ;;
  train-mega-r39-seed333)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.mega_fetchpush_r39 train --training-seed 333 --device "${DEVICE:-cuda}"
    ;;
  evaluate-mega-r39-seed111)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.mega_fetchpush_r39 evaluate-mega --training-seed 111 --device "${DEVICE:-cuda}"
    ;;
  evaluate-mega-r39-seed222)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.mega_fetchpush_r39 evaluate-mega --training-seed 222 --device "${DEVICE:-cuda}"
    ;;
  evaluate-mega-r39-seed333)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.mega_fetchpush_r39 evaluate-mega --training-seed 333 --device "${DEVICE:-cuda}"
    ;;
  evaluate-tfsn-r39-seed0)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.mega_fetchpush_r39 evaluate-tfsn --preparation-seed 0 --device "${DEVICE:-cuda}"
    ;;
  evaluate-tfsn-r39-seed1)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.mega_fetchpush_r39 evaluate-tfsn --preparation-seed 1 --device "${DEVICE:-cuda}"
    ;;
  evaluate-tfsn-r39-seed2)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.mega_fetchpush_r39 evaluate-tfsn --preparation-seed 2 --device "${DEVICE:-cuda}"
    ;;
  summarize-mega-r39)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.mega_fetchpush_r39 aggregate
    ;;
  audit-rl-zoo-r38-confirmation)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_multiseed_confirmation_r38 audit --device cpu
    ;;
  freeze-rl-zoo-r38-panel)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_multiseed_confirmation_r38 freeze-panel --device cpu
    ;;
  evaluate-rl-zoo-r38-seed0)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_multiseed_confirmation_r38 evaluate-seed --preparation-seed 0 --device "${DEVICE:-cuda}"
    ;;
  evaluate-rl-zoo-r38-seed1)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_multiseed_confirmation_r38 evaluate-seed --preparation-seed 1 --device "${DEVICE:-cuda}"
    ;;
  evaluate-rl-zoo-r38-seed2)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_multiseed_confirmation_r38 evaluate-seed --preparation-seed 2 --device "${DEVICE:-cuda}"
    ;;
  summarize-rl-zoo-r38-confirmation)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_multiseed_confirmation_r38 aggregate --device cpu
    ;;
  audit-rl-zoo-r38-reporting-freeze)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.audit_r38_reporting_freeze
    ;;
  audit-rl-zoo-r34-confirmation)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_confirmation_r34 audit --device cpu
    ;;
  evaluate-rl-zoo-r34-supplied-goal3)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_confirmation_r34 supplied-goal3 --device "${DEVICE:-cuda}"
    ;;
  evaluate-rl-zoo-r34-confirmation)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_confirmation_r34 evaluate-confirmation --device "${DEVICE:-cuda}"
    ;;
  audit-rl-zoo-r35-miss-extension)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_miss_extension_r35 audit --device cpu
    ;;
  evaluate-rl-zoo-r35-miss-extension)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_miss_extension_r35 evaluate --device "${DEVICE:-cuda}"
    ;;
  audit-rl-zoo-r36-miss-extension)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_miss_extension_r36 audit --device cpu
    ;;
  evaluate-rl-zoo-r36-miss-extension)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_miss_extension_r36 evaluate --device "${DEVICE:-cuda}"
    ;;
  smoke-rl-zoo-r29-transfer)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_transfer_r29 smoke --device cpu
    ;;
  prepare-rl-zoo-r29-full)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_transfer_r29 prepare --profile full --device "${DEVICE:-cuda}"
    ;;
  evaluate-rl-zoo-r29-development)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.rl_zoo_tqc_transfer_r29 evaluate --profile full --device "${DEVICE:-cuda}"
    ;;
  smoke-learned)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.learned_transfer smoke --device cpu
    ;;
  prepare-learned-full)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.learned_transfer prepare --profile full --device "${DEVICE:-cuda}"
    ;;
  evaluate-learned-development)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.learned_transfer evaluate --profile full --device "${DEVICE:-cuda}"
    ;;
  freeze-development-goals)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.point1_transfer freeze-goals --profile full
    ;;
  audit)
    exec "${PYTHON}" -m projects.tfsn_consequence_value_iteration.fetchpush.point1_transfer audit
    ;;
  *)
    echo "usage: $0 {audit|smoke|freeze-development-goals|prepare-full|evaluate-development|summarize-development|evaluate-supplied-goal4|audit-learned-executor|freeze-learned-screen-bank|learned-executor-status|train-learned-executor|screen-learned-executor|gate-learned-executor|audit-rl-zoo-executor|prepare-rl-zoo-executor|freeze-rl-zoo-screen-bank|screen-rl-zoo-positive-control|gate-rl-zoo-positive-control|rl-zoo-executor-status|train-rl-zoo-executor|screen-rl-zoo-executor|gate-rl-zoo-executor|smoke-rl-zoo-transfer|prepare-rl-zoo-full|evaluate-rl-zoo-development|audit-rl-zoo-r28-executor|prepare-rl-zoo-r28-executor|freeze-rl-zoo-r28-screen-bank|screen-rl-zoo-r28-positive-control|gate-rl-zoo-r28-positive-control|rl-zoo-r28-executor-status|train-rl-zoo-r28-executor|screen-rl-zoo-r28-executor|gate-rl-zoo-r28-executor|audit-rl-zoo-r30-executor|prepare-rl-zoo-r30-executor|freeze-rl-zoo-r30-screen-bank|screen-rl-zoo-r30-positive-control|gate-rl-zoo-r30-positive-control|rl-zoo-r30-executor-status|train-rl-zoo-r30-executor|screen-rl-zoo-r30-executor|gate-rl-zoo-r30-executor|audit-rl-zoo-r31-executor|adopt-rl-zoo-r31-reference|prepare-rl-zoo-r31-executor|rl-zoo-r31-executor-status|train-rl-zoo-r31-executor|screen-rl-zoo-r31-executor|gate-rl-zoo-r31-executor|audit-rl-zoo-r32-rescreen|prepare-rl-zoo-r32-rescreen|freeze-rl-zoo-r32-screen-bank|rl-zoo-r32-rescreen-status|screen-rl-zoo-r32-executor|gate-rl-zoo-r32-executor|audit-rl-zoo-r33-transfer|rl-zoo-r33-transfer-status|prepare-rl-zoo-r33-full|audit-rl-zoo-r33-parallel|preflight-rl-zoo-r33-parallel|prepare-rl-zoo-r33-parallel|evaluate-rl-zoo-r33-development|audit-rl-zoo-r37-seed1|audit-rl-zoo-r37-seed2|rl-zoo-r37-seed1-status|rl-zoo-r37-seed2-status|prepare-rl-zoo-r37-seed1|prepare-rl-zoo-r37-seed2|audit-mega-r39|freeze-mega-r39-panel|smoke-mega-r39|mega-r39-status|train-mega-r39-seed111|train-mega-r39-seed222|train-mega-r39-seed333|evaluate-mega-r39-seed111|evaluate-mega-r39-seed222|evaluate-mega-r39-seed333|evaluate-tfsn-r39-seed0|evaluate-tfsn-r39-seed1|evaluate-tfsn-r39-seed2|summarize-mega-r39|audit-rl-zoo-r38-confirmation|freeze-rl-zoo-r38-panel|evaluate-rl-zoo-r38-seed0|evaluate-rl-zoo-r38-seed1|evaluate-rl-zoo-r38-seed2|summarize-rl-zoo-r38-confirmation|audit-rl-zoo-r38-reporting-freeze|audit-rl-zoo-r34-confirmation|evaluate-rl-zoo-r34-supplied-goal3|evaluate-rl-zoo-r34-confirmation|audit-rl-zoo-r35-miss-extension|evaluate-rl-zoo-r35-miss-extension|audit-rl-zoo-r36-miss-extension|evaluate-rl-zoo-r36-miss-extension|smoke-rl-zoo-r29-transfer|prepare-rl-zoo-r29-full|evaluate-rl-zoo-r29-development|smoke-learned|prepare-learned-full|evaluate-learned-development}" >&2
    exit 2
    ;;
esac
