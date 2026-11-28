"""Resolve the seed-0 R23 contract or its frozen multi-seed extension."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_preparation_contract(path: Path, preparation_seed: int) -> dict:
    """Load one exact preparation-seed view without changing its file hash."""
    path = Path(path)
    seed = int(preparation_seed)
    declared = json.loads(path.read_text())
    if "inherits" not in declared:
        if int(declared.get("preparation_seed", -1)) != seed:
            raise RuntimeError("preparation protocol is pinned to another seed")
        return declared
    base_path = resolve(declared["inherits"])
    if sha256(base_path) != declared["inherits_sha256"]:
        raise RuntimeError("multi-seed preparation base protocol changed")
    allowed = [int(value) for value in declared["preparation_seeds"]]
    if seed not in allowed:
        raise RuntimeError(f"preparation seed {seed} is not frozen: {allowed}")
    base = copy.deepcopy(json.loads(base_path.read_text()))
    for key in (
        "status", "method_reference", "method_reference_sha256",
        "method_revision", "claim_level", "native_evaluation_panel_accessed",
        "confirmation_panel_accessed", "task_reward_used",
        "environment_reward_consumed", "oracle_inputs",
    ):
        base[key] = copy.deepcopy(declared[key])
    base["protocol_id"] = f"{declared['protocol_id']}_seed{seed}"
    base["preparation_seed"] = seed
    base["preparation_seeds"] = allowed
    base["seed_derivation"] = declared["seed_derivation"]
    base["aligned_collection_controller"] = declared[
        "aligned_collection_controller"
    ]
    base["inherited_protocol"] = str(base_path.resolve())
    base["inherited_protocol_sha256"] = declared["inherits_sha256"]
    return base


def stream_seed(seed0_value: int, preparation_seed: int) -> int:
    """Preserve seed 0 exactly and assign an adjacent deterministic stream."""
    return int(seed0_value) + int(preparation_seed)
