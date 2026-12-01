#!/usr/bin/env python3
"""Frozen FetchPush TF-SN preparation-seed extension for seeds 1 and 2."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from . import point1_transfer as transfer
from . import rl_zoo_tqc_executor_r31 as r31
from . import rl_zoo_tqc_transfer_r33 as r33


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROTOCOL_PATH = HERE / "RL_ZOO_TQC_MULTISEED_PROTOCOL_R37.json"

# Capture the immutable R33 implementations before installing a seed view.
_BASE_TASK_SEED = transfer._task_seed
_BASE_GROUPED_SPLIT = transfer.grouped_split
_BASE_TRAIN_HEAD = transfer.train_head
_BASE_TRAIN_MOBILITY = transfer.train_mobility
_BASE_PLANNER = transfer.PointMazeRoadmapPlanner
_BASE_COMMON_REPORT = transfer.common_report


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (ROOT / path).resolve()


def protocol() -> dict:
    value = json.loads(PROTOCOL_PATH.read_text())
    implementation = value["implementation"]
    checks = {
        "status_frozen": value["status"]
        == "frozen_before_preparation_seeds_1_and_2",
        "seeds": value["preparation_seeds"] == [1, 2],
        "seed_rule": value["seed_derivation"]
        == "every_existing_R33_seed_plus_preparation_seed_preserving_seed0_exactly",
        "base_protocol": r33.sha256(resolve(value["inherits"]))
        == value["inherits_sha256"],
        "method_reference": r33.sha256(resolve(value["method_reference"]))
        == value["method_reference_sha256"],
        "seed_runner": r33.sha256(resolve(implementation["seed_runner"]))
        == implementation["seed_runner_sha256"],
        "parallel_adapter": r33.sha256(resolve(implementation["parallel_adapter"]))
        == implementation["parallel_adapter_sha256"],
        "R33_runner": r33.sha256(resolve(implementation["R33_seed0_runner"]))
        == implementation["R33_seed0_runner_sha256"],
        "shared_runner": r33.sha256(resolve(implementation["shared_transfer_runner"]))
        == implementation["shared_transfer_runner_sha256"],
        "R33_parallel": r33.sha256(resolve(implementation["R33_parallel_runner"]))
        == implementation["R33_parallel_runner_sha256"],
        "same_checkpoint": value["executor_checkpoint_sha256"]
        == r33.transfer_protocol()["bound_executor"]["checkpoint_sha256"],
        "executor_not_retrained": value["executor_retrained_for_R37"] is False,
        "fixed_schedule": value["bootstrap_tasks"] * value["commands_per_task"]
        + 2 * value["alignment_tasks_per_phase"] * value["commands_per_task"]
        == value["preparation_commands_per_seed"]
        == 36_000,
        "fixed_steps": value["preparation_commands_per_seed"]
        * value["fixed_command_duration"]
        == value["preparation_environment_steps_per_seed"]
        == 3_600_000,
        "both_seed_steps": value["new_preparation_environment_steps_both_seeds"]
        == 7_200_000,
        "budget": value["comparison_primary_environment_steps_per_seed"]
        == 4_600_000,
        "zero_task_updates": value["task_gradient_updates"] == 0,
        "no_hidden_goals": value["hidden_goals_accessed"] is False,
        "no_task_reward": value["task_reward_used"] is False,
        "no_environment_reward": value["environment_reward_consumed"] is False,
        "no_success_radius": value["success_radius_read"] is False,
        "no_confirmation": value["confirmation_panel_accessed"] is False,
        "preparation_only": value["evaluation_authorized"] is False,
        "no_oracles": value["oracle_inputs"] == [],
        "serial_anchor_is_primary": value["parallel_execution"][
            "serial_anchor_commands_primary_preparation"
        ]
        == 75,
        "replay_validation_separate": value["parallel_execution"][
            "exact_replay_validation_environment_steps_development_only"
        ]
        == 800,
        "cpu_unbatched_executor": value["parallel_execution"][
            "executor_inference_device"
        ]
        == "cpu"
        and value["parallel_execution"]["executor_inference_batching"] is False,
    }
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R37 multiseed protocol changed: {failed}")
    return value


def seed_contract(preparation_seed: int) -> dict:
    value = protocol()
    seed = int(preparation_seed)
    if seed not in value["preparation_seeds"]:
        raise ValueError(f"R37 preparation seed must be 1 or 2, not {seed}")
    return {
        "preparation_seed": seed,
        "result_variant": value["result_variant_template"].format(
            preparation_seed=seed
        ),
        "collection_seed_offset": seed,
        "grouped_split_seed": 17_031 + seed,
        "spatial_consequence_seed": 17_041 + seed,
        "physical_consequence_seed": 17_042 + seed,
        "mobility_seed": 17_051 + seed,
        "planner_seed": 17_061 + seed,
    }


def _seeded_protocol(seed: int) -> dict:
    extension = protocol()
    contract = seed_contract(seed)
    value = copy.deepcopy(r33.transfer_protocol())
    value.update({
        "protocol_id": f"{extension['protocol_id']}_seed{seed}",
        "method_reference": extension["method_reference"],
        "method_reference_sha256": extension["method_reference_sha256"],
        "method_revision": extension["method_revision"],
        "claim_level": extension["claim_level"],
        "declared_deviations": copy.deepcopy(extension["declared_deviations"]),
        "oracle_inputs": [],
        "preparation_seed": int(seed),
        "preparation_seeds": copy.deepcopy(extension["preparation_seeds"]),
        "seed_derivation": extension["seed_derivation"],
        "seed_streams": copy.deepcopy(extension["seed_streams"]),
        "result_variant": contract["result_variant"],
        "confirmation_panel_accessed": False,
        "evaluation_authorized": False,
    })
    return value


def _install_seed_streams(preparation_seed: int) -> None:
    seed = int(preparation_seed)
    contract = seed_contract(seed)

    def task_seed(phase, task, episode):
        return int(_BASE_TASK_SEED(phase, task, episode)) + seed

    def grouped_split(dataset, seed=731, validation_fraction=0.10):
        return _BASE_GROUPED_SPLIT(
            dataset,
            seed=int(seed) + preparation_seed,
            validation_fraction=validation_fraction,
        )

    def train_head(
        inputs,
        targets,
        training_index,
        validation_index,
        seed,
        device,
        **kwargs,
    ):
        return _BASE_TRAIN_HEAD(
            inputs,
            targets,
            training_index,
            validation_index,
            int(seed) + preparation_seed,
            device,
            **kwargs,
        )

    def train_mobility(
        graph,
        labels,
        output,
        device,
        schedule,
        method_revision=transfer.METHOD_REVISION,
        seed=947,
        artifact_type="pointmaze_endpoint_mobility",
    ):
        return _BASE_TRAIN_MOBILITY(
            graph,
            labels,
            output,
            device,
            schedule,
            method_revision=method_revision,
            seed=int(seed) + preparation_seed,
            artifact_type=artifact_type,
        )

    def planner(*args, **kwargs):
        args = list(args)
        if "seed" in kwargs:
            kwargs["seed"] = int(kwargs["seed"]) + preparation_seed
        else:
            # PointMazeRoadmapPlanner's seed is positional argument 10.
            if len(args) <= 10:
                raise RuntimeError("R37 could not locate the planner seed")
            args[10] = int(args[10]) + preparation_seed
        return _BASE_PLANNER(*args, **kwargs)

    def common_report(profile, phase):
        report = _BASE_COMMON_REPORT(profile, phase)
        report.update({
            "preparation_seed": preparation_seed,
            "preparation_seeds_frozen": [1, 2],
            "seed_derivation": (
                "every_existing_R33_seed_plus_preparation_seed_"
                "preserving_seed0_exactly"
            ),
            "seed_streams_resolved": copy.deepcopy(contract),
            "R33_seed0_artifacts_reused": False,
        })
        return report

    transfer._task_seed = task_seed
    transfer.grouped_split = grouped_split
    transfer.train_head = train_head
    transfer.train_mobility = train_mobility
    transfer.PointMazeRoadmapPlanner = planner
    transfer.common_report = common_report


def restore_seed0_stream_implementations() -> None:
    """Restore immutable R33 callables after an in-process R37 check."""

    transfer._task_seed = _BASE_TASK_SEED
    transfer.grouped_split = _BASE_GROUPED_SPLIT
    transfer.train_head = _BASE_TRAIN_HEAD
    transfer.train_mobility = _BASE_TRAIN_MOBILITY
    transfer.PointMazeRoadmapPlanner = _BASE_PLANNER
    transfer.common_report = _BASE_COMMON_REPORT


def configure(preparation_seed: int) -> dict:
    seed = int(preparation_seed)
    value = _seeded_protocol(seed)
    binding, record = r33.executor_binding()
    contract = seed_contract(seed)
    binding = copy.deepcopy(binding)
    binding.update({
        "preparation_seed": seed,
        "preparation_seed_contract": copy.deepcopy(contract),
        "executor_retrained_for_this_preparation_seed": False,
        "multiseed_protocol": str(PROTOCOL_PATH.resolve()),
        "multiseed_protocol_sha256": r33.sha256(PROTOCOL_PATH),
    })

    def factory(_task):
        return r31.TQCPushExecutor(record, device="cpu")

    transfer.configure_external_transfer(
        protocol_value=value,
        method_reference=resolve(value["method_reference"]),
        method_revision=value["method_revision"],
        result_variant=value["result_variant"],
        executor_factory=factory,
        executor_binding=binding,
    )
    transfer.executor_budget_report = r33._r33_executor_budget_report
    _install_seed_streams(seed)
    return binding


def _phase_status(directory: Path, expected_tasks: int, commands: int) -> dict:
    complete = 0
    invalid: list[str] = []
    for task in range(expected_tasks):
        path = directory / f"task_{task:04d}.npz"
        if not path.is_file():
            continue
        try:
            with np.load(path, allow_pickle=False) as stored:
                rows = int(stored["command"].shape[0])
                primitive_shape = tuple(stored["primitive"].shape[:2])
            if rows != commands or primitive_shape != (commands, 100):
                invalid.append(path.name)
                continue
        except Exception:
            invalid.append(path.name)
            continue
        complete += 1
    return {
        "expected_tasks": expected_tasks,
        "complete_tasks": complete,
        "invalid_tasks": invalid,
        "commands_per_task": commands,
        "completed_commands": complete * commands,
    }


def status(preparation_seed: int, *, emit: bool = True) -> dict:
    seed = int(preparation_seed)
    binding = configure(seed)
    value = protocol()
    roots = transfer.paths("full")
    commands = int(value["commands_per_task"])
    bootstrap = _phase_status(
        roots["bootstrap"], int(value["bootstrap_tasks"]), commands
    )
    acquisition = _phase_status(
        roots["acquisition"], int(value["alignment_tasks_per_phase"]), commands
    )
    returned = _phase_status(
        roots["return"], int(value["alignment_tasks_per_phase"]), commands
    )
    phases = (bootstrap, acquisition, returned)
    completed = sum(item["completed_commands"] for item in phases)
    summary_path = roots["root"] / "preparation_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else None
    ready = bool(
        summary is not None
        and summary.get("rows") == 36_000
        and summary.get("ready_for_evaluation") is True
        and summary.get("preparation_seed") == seed
        and summary.get("executor_binding", {}).get("executor_checkpoint_sha256")
        == binding["executor_checkpoint_sha256"]
        and completed == 36_000
        and not any(item["invalid_tasks"] for item in phases)
    )
    report = {
        "protocol_id": f"{value['protocol_id']}_seed{seed}",
        "preparation_seed": seed,
        "result_root": str(roots["root"].resolve()),
        "executor_checkpoint_sha256": binding["executor_checkpoint_sha256"],
        "executor_retrained_for_this_seed": False,
        "bootstrap": bootstrap,
        "alignment_acquisition": acquisition,
        "alignment_return": returned,
        "completed_preparation_commands": completed,
        "target_preparation_commands": 36_000,
        "completed_preparation_environment_steps": completed * 100,
        "target_preparation_environment_steps": 3_600_000,
        "preparation_summary_exists": summary is not None,
        "ready_for_future_evaluation_protocol": ready,
        "evaluation_authorized_by_R37": False,
    }
    if emit:
        print(json.dumps(report, indent=2, sort_keys=True))
    return report


def audit(preparation_seed: int) -> dict:
    seed = int(preparation_seed)
    contract = seed_contract(seed)
    binding = configure(seed)
    roots = transfer.paths("full")
    report = {
        "passed": True,
        "protocol_id": f"{protocol()['protocol_id']}_seed{seed}",
        "preparation_seed": seed,
        "seed_contract": contract,
        "result_root": str(roots["root"].resolve()),
        "result_root_is_seed_isolated": f"/seed{seed}/full" in str(roots["root"]),
        "executor_checkpoint_sha256": binding["executor_checkpoint_sha256"],
        "executor_retrained_for_this_seed": False,
        "preparation_environment_steps": 3_600_000,
        "task_time_updates": 0,
        "hidden_goals_accessed": False,
        "task_reward_used": False,
        "environment_reward_consumed": False,
        "evaluation_authorized": False,
        "next_action": f"prepare_seed{seed}_once",
    }
    if not report["result_root_is_seed_isolated"]:
        raise RuntimeError("R37 seed output is not isolated")
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("audit", "status"))
    parser.add_argument("--preparation-seed", type=int, choices=(1, 2), required=True)
    args = parser.parse_args()
    if args.command == "audit":
        audit(args.preparation_seed)
    else:
        status(args.preparation_seed)


if __name__ == "__main__":
    main()
