#!/usr/bin/env python3
"""Audit the immutable R38 result inputs and post-result reporting labels."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FREEZE_PATH = HERE / "FETCHPUSH_R38_REPORTING_FREEZE.json"


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (ROOT / path).resolve()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def close(left: float, right: float) -> bool:
    return bool(np.isclose(float(left), float(right), rtol=0.0, atol=1e-12))


def audit() -> dict:
    freeze = json.loads(FREEZE_PATH.read_text())
    inputs = freeze["frozen_inputs"]
    checks: dict[str, bool] = {
        "status": freeze["status"]
        == "post_result_semantic_clarification_frozen_without_changing_R38_estimands",
        "post_result_disclosed": freeze["chronology"][
            "this_reporting_interpretation_was_frozen_after_R38_outcomes"
        ]
        is True,
        "no_new_estimand": freeze["chronology"][
            "new_confirmatory_estimand_created"
        ]
        is False,
    }
    for name in ("protocol", "panel", "aggregate"):
        path = resolve(inputs[name])
        checks[f"{name}_exists"] = path.is_file()
        checks[f"{name}_hash"] = sha256(path) == inputs[f"{name}_sha256"]

    aggregate = json.loads(resolve(inputs["aggregate"]).read_text())
    summaries = []
    for declared in inputs["seed_summaries"]:
        path = resolve(declared["path"])
        seed = int(declared["preparation_seed"])
        checks[f"seed{seed}_summary_exists"] = path.is_file()
        checks[f"seed{seed}_summary_hash"] = sha256(path) == declared["sha256"]
        summary = json.loads(path.read_text())
        checks[f"seed{seed}_identity"] = summary["preparation_seed"] == seed
        summaries.append(summary)

    headline = freeze["confirmatory_reporting"]["headline"]
    final_values = [
        float(summary["estimands"]["final_acquisition_rate"])
        for summary in summaries
    ]
    checks["headline_seed_values"] = all(
        close(left, right) for left, right in zip(final_values, headline["seed_values"])
    )
    checks["headline_mean"] = close(np.mean(final_values), headline["mean"])
    checks["headline_sd"] = close(
        np.std(final_values, ddof=1), headline["sample_standard_deviation"]
    )
    checks["aggregate_headline"] = close(
        aggregate["headline"]["mean"], headline["mean"]
    )

    anytime = freeze["confirmatory_reporting"]["acquisition_window_success"]
    anytime_values = [
        float(summary["estimands"]["mean_end_to_end_success"])
        for summary in summaries
    ]
    checks["anytime_seed_values"] = all(
        close(left, right) for left, right in zip(anytime_values, anytime["seed_values"])
    )
    checks["anytime_mean"] = close(np.mean(anytime_values), anytime["mean"])
    checks["anytime_not_capacity"] = anytime["permitted_capacity_label"] is False

    conditional = freeze["confirmatory_reporting"]["conditional_return"]
    conditional_values = [
        float(summary["estimands"]["task_mean_conditional_return"])
        for summary in summaries
    ]
    contributing = [
        int(summary["estimands"]["conditional_return_contributing_goals"])
        for summary in summaries
    ]
    acquired = [
        int(summary["estimands"]["final_acquired_goals"])
        for summary in summaries
    ]
    checks["conditional_seed_values"] = all(
        close(left, right)
        for left, right in zip(conditional_values, conditional["seed_values"])
    )
    checks["conditional_mean"] = close(
        np.mean(conditional_values), conditional["mean"]
    )
    checks["conditional_denominators"] = (
        contributing == conditional["eligible_goal_seed_cells_by_seed"]
        and sum(contributing) == conditional["eligible_goal_seed_cells_total"]
        and sum(acquired) == conditional["acquired_goal_seed_cells_total"]
        and sum(acquired) - sum(contributing)
        == conditional["excluded_final_episode_acquisitions_without_later_return_trial"]
    )

    terminal = freeze["confirmatory_reporting"]["terminal_episode_success_descriptive"]
    terminal_values = [
        float(summary["estimands"]["end_to_end_by_episode"][-1]["success_rate"])
        for summary in summaries
    ]
    checks["terminal_seed_values"] = all(
        close(left, right) for left, right in zip(terminal_values, terminal["seed_values"])
    )
    checks["terminal_descriptive"] = terminal["status"].startswith("descriptive_view")
    checks["replication_unit"] = (
        freeze["statistical_scope"]["replication_unit"]
        == "TF_SN_preparation_seed"
    )
    checks["no_inference"] = freeze["statistical_scope"][
        "confidence_interval_or_hypothesis_test_permitted"
    ] is False

    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(f"R38 reporting freeze audit failed: {failed}")
    report = {
        "schema_version": 1,
        "passed": True,
        "freeze_id": freeze["freeze_id"],
        "freeze_sha256": sha256(FREEZE_PATH),
        "checks": checks,
        "frozen_headline_mean": headline["mean"],
        "conditional_return_mean": conditional["mean"],
        "acquisition_window_success_mean": anytime["mean"],
        "acquisition_window_success_is_capacity": False,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


if __name__ == "__main__":
    audit()
