"""Shared fixtures and model-runner helpers for LabelDose M5 tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
import torch

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
RESULTS_DIR = REPO_ROOT / "results"


def load_domain_edge_cases() -> list[dict[str, Any]]:
    path = FIXTURES_DIR / "domain_edge_cases.jsonl"
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def load_paired_behavior_cases() -> list[dict[str, Any]]:
    path = FIXTURES_DIR / "paired_behavior_cases.jsonl"
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


@pytest.fixture(scope="session")
def domain_edge_cases() -> list[dict[str, Any]]:
    return load_domain_edge_cases()


@pytest.fixture(scope="session")
def paired_behavior_cases() -> list[dict[str, Any]]:
    return load_paired_behavior_cases()


@pytest.fixture(scope="session")
def base_model_runner() -> Any:
    """Session-cached real Qwen/Qwen3.5-2B base runner for representative edge checks."""
    if os.environ.get("LABELDOSE_SKIP_LIVE_MODEL") == "1":
        pytest.skip("LABELDOSE_SKIP_LIVE_MODEL=1 set")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable; skipping live Qwen3.5-2B inference in unit run")

    from labeldose.inference import LabelDoseModelRunner

    try:
        runner = LabelDoseModelRunner(adapter_dir=None)
    except Exception as exc:
        pytest.skip(f"Base Qwen/Qwen3.5-2B unavailable locally: {exc}")
    return runner
