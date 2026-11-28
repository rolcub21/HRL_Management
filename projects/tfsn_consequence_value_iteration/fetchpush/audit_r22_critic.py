#!/usr/bin/env python3
"""Zero-step actor/critic diagnostic for the failed R22 FetchPush executor."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from scripts.fetch.hidden_goal.runtime import PushExecutor, get_task, make_env, sanitize_observation

from . import learned_executor as base
from .learned_executor_inference import executor_from_record


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARTIFACT_ROOT = ROOT / "projects/tfsn_consequence_value_iteration/results/fetchpush/learned_executor_r22"
OUTPUT = ARTIFACT_ROOT / "audit/critic_audit.json"
SEED_START = 20024001
SEED_COUNT = 64
EXPECTED_CHECKPOINT = "f7e5bdfaa9ef27453a7b423777331c36c2b29c0f6d90c9ee76418fc036f723c3"


def stats(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
        "p10": float(np.quantile(array, 0.1)),
        "p90": float(np.quantile(array, 0.9)),
    }


def q_values(model, observation: dict, action: np.ndarray) -> tuple[float, float]:
    observation_tensor, _vectorized = model.policy.obs_to_tensor(observation)
    action_tensor = torch.as_tensor(
        np.asarray(action, dtype=np.float32).reshape(1, 4),
        device=model.device,
    )
    with torch.no_grad():
        q1, q2 = model.policy.critic(observation_tensor, action_tensor)
    return float(q1.item()), float(q2.item())


def actor_logits(model, observation: dict) -> np.ndarray:
    observation_tensor, _vectorized = model.policy.obs_to_tensor(observation)
    with torch.no_grad():
        features = model.policy.actor.extract_features(
            observation_tensor, model.policy.actor.features_extractor
        )
        flattened = features
        layers = list(model.policy.actor.mu.children())
        for layer in layers[:-1]:
            flattened = layer(flattened)
        return flattened.detach().cpu().numpy().reshape(4)


def main() -> None:
    record = base.load_executor_record()
    if record["checkpoint_sha256"] != EXPECTED_CHECKPOINT:
        raise RuntimeError("R22 checkpoint changed before critic audit")
    executor = executor_from_record(record)
    model = executor.model
    scripted = PushExecutor()
    env = make_env(get_task("push"), 100)
    actor_q1 = []
    actor_q2 = []
    scripted_q1 = []
    scripted_q2 = []
    zero_q1 = []
    zero_q2 = []
    actor_minus_scripted_q1 = []
    actor_minus_zero_q1 = []
    logits = []
    actor_actions = []
    goal_action_delta = []
    try:
        for offset in range(SEED_COUNT):
            observation, _info = env.reset(seed=SEED_START + offset)
            goal = np.asarray(observation["desired_goal"], dtype=np.float64)
            center = np.asarray([1.3419, 0.7491, goal[2]], dtype=np.float64)
            reflected = dict(observation)
            reflected["desired_goal"] = (2.0 * center - goal).astype(np.float32)
            actor_action, _state = model.predict(observation, deterministic=True)
            reflected_action, _state = model.predict(reflected, deterministic=True)
            scripted.set_target(sanitize_observation(observation), goal)
            scripted_action = scripted.act(sanitize_observation(observation))
            aq1, aq2 = q_values(model, observation, actor_action)
            sq1, sq2 = q_values(model, observation, scripted_action)
            zq1, zq2 = q_values(model, observation, np.zeros(4, dtype=np.float32))
            actor_q1.append(aq1)
            actor_q2.append(aq2)
            scripted_q1.append(sq1)
            scripted_q2.append(sq2)
            zero_q1.append(zq1)
            zero_q2.append(zq2)
            actor_minus_scripted_q1.append(aq1 - sq1)
            actor_minus_zero_q1.append(aq1 - zq1)
            logits.append(actor_logits(model, observation))
            actor_actions.append(np.asarray(actor_action, dtype=np.float64))
            goal_action_delta.append(
                float(np.linalg.norm(actor_action - reflected_action))
            )
    finally:
        env.close()
    logits_array = np.asarray(logits)
    actions_array = np.asarray(actor_actions)
    report = {
        "schema_version": 1,
        "audit_id": "fetchpush_r22_zero_step_critic_postmortem_v1",
        "scope": "diagnosis_only_no_environment_steps_or_updates",
        "source": str(Path(__file__).resolve()),
        "source_sha256": base.sha256(Path(__file__).resolve()),
        "checkpoint_sha256": record["checkpoint_sha256"],
        "seed_range_inclusive": [SEED_START, SEED_START + SEED_COUNT - 1],
        "environment_resets": SEED_COUNT,
        "environment_steps": 0,
        "gradient_updates": 0,
        "hidden_task_reward_used": False,
        "evaluation_goal_bank_accessed": False,
        "actor_action_mean": actions_array.mean(axis=0).tolist(),
        "actor_action_minimum": actions_array.min(axis=0).tolist(),
        "actor_action_maximum": actions_array.max(axis=0).tolist(),
        "actor_pre_tanh_logit_mean": logits_array.mean(axis=0).tolist(),
        "actor_pre_tanh_logit_minimum": logits_array.min(axis=0).tolist(),
        "actor_pre_tanh_logit_maximum": logits_array.max(axis=0).tolist(),
        "actor_action_change_under_reflected_native_goal": stats(goal_action_delta),
        "critic": {
            "actor_q1": stats(actor_q1),
            "actor_q2": stats(actor_q2),
            "scripted_first_action_q1": stats(scripted_q1),
            "scripted_first_action_q2": stats(scripted_q2),
            "zero_action_q1": stats(zero_q1),
            "zero_action_q2": stats(zero_q2),
            "actor_minus_scripted_q1": stats(actor_minus_scripted_q1),
            "actor_minus_zero_q1": stats(actor_minus_zero_q1),
            "fraction_actor_q1_above_scripted_q1": float(
                np.mean(np.asarray(actor_minus_scripted_q1) > 0.0)
            ),
            "fraction_actor_q1_above_zero_q1": float(
                np.mean(np.asarray(actor_minus_zero_q1) > 0.0)
            ),
        },
    }
    base.atomic_json(OUTPUT, report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
