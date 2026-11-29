from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts/evaluate_proposal_support_selector.py"
SPEC = importlib.util.spec_from_file_location("proposal_support_selector", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def _policy(**overrides):
    values = {
        "minimum_provider_support": 1,
        "minimum_family_support": 1,
        "minimum_provider_margin": 0,
        "change_mode": "both",
        "require_supporter": None,
    }
    values.update(overrides)
    return MODULE.Policy(**values)


def test_selects_supported_nonnumeric_proposal() -> None:
    selected = MODULE._select_proposal(
        "köhnə",
        "yeni",
        [("soniox", "soniox")],
        [],
        _policy(),
    )

    assert selected == "yeni"


def test_protects_numeric_anchor_even_with_support() -> None:
    selected = MODULE._select_proposal(
        "num:55",
        None,
        [("soniox", "soniox"), ("scribe", "elevenlabs")],
        [],
        _policy(minimum_provider_support=2, minimum_family_support=2),
    )

    assert selected == "num:55"


def test_honors_family_margin_mode_and_required_supporter() -> None:
    policy = _policy(
        minimum_provider_support=2,
        minimum_family_support=2,
        minimum_provider_margin=1,
        change_mode="deletions",
        require_supporter="production",
    )
    assert (
        MODULE._select_proposal(
            "artıq",
            None,
            [("production", "ensemble"), ("scribe", "elevenlabs")],
            [("soniox", "soniox")],
            policy,
        )
        is None
    )
    assert (
        MODULE._select_proposal(
            "artıq",
            "başqa",
            [("production", "ensemble"), ("scribe", "elevenlabs")],
            [],
            policy,
        )
        == "artıq"
    )
