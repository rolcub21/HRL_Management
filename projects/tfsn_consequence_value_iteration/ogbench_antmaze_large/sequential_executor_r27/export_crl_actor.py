#!/usr/bin/env python3
"""Export and numerically witness the frozen JAX CRL actor for R27."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import flax.serialization
import jax
import numpy as np

from ..audit_executor import create_agent, sha256
from ..outcome_executor_r24.core import atomic_npz


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--executor-record", type=Path, required=True)
    parser.add_argument("--train-dataset", type=Path, required=True)
    parser.add_argument("--r21-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    protocol = json.loads(args.protocol.read_text())
    record = json.loads(args.executor_record.read_text())
    source = protocol["source_executor"]
    if sha256(args.executor_record) != source["record_sha256"]:
        raise RuntimeError("R27 source executor record changed")
    checkpoint = Path(record["checkpoint"])
    if sha256(checkpoint) != source["checkpoint_sha256"]:
        raise RuntimeError("R27 source CRL checkpoint changed")
    flags = json.loads(Path(record["flags"]).read_text())
    agent = create_agent(flags, args.train_dataset)
    with checkpoint.open("rb") as stream:
        agent = flax.serialization.from_state_dict(agent, pickle.load(stream)["agent"])
    actor = agent.network.params["modules_actor"]
    dense = [actor["actor_net"][f"Dense_{index}"] for index in range(3)]
    dense.append(actor["mean_net"])

    with np.load(args.r21_bank, allow_pickle=False) as stored:
        observations = np.asarray(stored["source_observation"][:128], np.float32)
        targets = np.asarray(stored["target_xy"][:128], np.float32)
    goals = observations.copy()
    goals[:, :2] = targets
    action_fn = jax.jit(
        lambda observation, goal: agent.sample_actions(
            observation, goal, seed=jax.random.PRNGKey(0), temperature=0.0
        )
    )
    actions = np.asarray(action_fn(observations, goals), np.float32)
    values = {
        **{f"kernel_{index}": np.asarray(layer["kernel"], np.float32) for index, layer in enumerate(dense)},
        **{f"bias_{index}": np.asarray(layer["bias"], np.float32) for index, layer in enumerate(dense)},
        "reference_observation": observations,
        "reference_goal": goals,
        "reference_action": actions,
        "source_checkpoint_sha256": np.asarray(source["checkpoint_sha256"]),
    }
    atomic_npz(args.output, **values)
    print(json.dumps({
        "artifact": str(args.output.resolve()),
        "artifact_sha256": sha256(args.output),
        "source_checkpoint_sha256": source["checkpoint_sha256"],
        "reference_rows": len(observations),
        "passed": True,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
