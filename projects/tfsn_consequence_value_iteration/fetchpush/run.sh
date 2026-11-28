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
    echo "usage: $0 {audit|smoke|freeze-development-goals|prepare-full|evaluate-development|summarize-development|evaluate-supplied-goal4|audit-learned-executor|freeze-learned-screen-bank|learned-executor-status|train-learned-executor|screen-learned-executor|gate-learned-executor|audit-rl-zoo-executor|prepare-rl-zoo-executor|freeze-rl-zoo-screen-bank|screen-rl-zoo-positive-control|gate-rl-zoo-positive-control|rl-zoo-executor-status|train-rl-zoo-executor|screen-rl-zoo-executor|gate-rl-zoo-executor|smoke-rl-zoo-transfer|prepare-rl-zoo-full|evaluate-rl-zoo-development|audit-rl-zoo-r28-executor|prepare-rl-zoo-r28-executor|freeze-rl-zoo-r28-screen-bank|screen-rl-zoo-r28-positive-control|gate-rl-zoo-r28-positive-control|rl-zoo-r28-executor-status|train-rl-zoo-r28-executor|screen-rl-zoo-r28-executor|gate-rl-zoo-r28-executor|smoke-rl-zoo-r29-transfer|prepare-rl-zoo-r29-full|evaluate-rl-zoo-r29-development|smoke-learned|prepare-learned-full|evaluate-learned-development}" >&2
    exit 2
    ;;
esac
