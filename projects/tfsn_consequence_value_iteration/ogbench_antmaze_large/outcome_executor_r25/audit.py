#!/usr/bin/env python3
"""Audit R25 on the unchanged frozen R21 executor bank and gate."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..outcome_executor_r24 import audit as r24


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--development-protocol", type=Path, required=True)
    parser.add_argument("--sigma-freeze", type=Path, required=True)
    parser.add_argument("--training-summary", type=Path, required=True)
    parser.add_argument("--training-bank", type=Path, required=True)
    parser.add_argument("--r21-bank", type=Path, required=True)
    parser.add_argument("--r21-bank-meta", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    r24.evaluate(
        parser.parse_args(),
        revision_label="R25",
        scope="R25_executor_only_on_frozen_R21_bank_no_TF_SN_or_native_task_verdict",
    )


if __name__ == "__main__":
    main()
