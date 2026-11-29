from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from azcall.rover import RoverToken


SCRIPT = Path(__file__).parents[1] / "scripts/run_audio_variant_selector.py"
SPEC = importlib.util.spec_from_file_location("audio_variant_selector", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def _token(value: str) -> RoverToken:
    return RoverToken(value, value)


def test_builds_separate_gap_and_slot_regions() -> None:
    anchor = [_token("salam"), _token("xanım")]
    candidates = [
        (
            "other",
            "independent",
            [_token("salam"), _token("müəllim")],
            {1: [_token("hörmətli")]},
        )
    ]

    regions = MODULE.build_atomic_regions(anchor, candidates)

    assert [row["region_id"] for row in regions] == ["G0001", "S0001"]
    assert regions[0]["variants"][0]["tokens"] == []
    assert regions[0]["variants"][1]["tokens"] == ["hörmətli"]
    assert regions[1]["variants"][1]["tokens"] == ["müəllim"]


def test_apply_decisions_respects_confidence_and_numeric_guard() -> None:
    anchor = [_token("salam"), _token("num:5")]
    candidates = [
        (
            "other",
            "independent",
            [_token("sağol"), _token("num:6")],
            {},
        )
    ]
    regions = MODULE.build_atomic_regions(anchor, candidates)
    for row in regions:
        row["contains_numeric"] = any(
            token.startswith("num:")
            for variant in row["variants"]
            for token in variant["tokens"]
        )
    decisions = {
        "S0000": {"variant_index": 1, "confidence": "medium"},
        "S0001": {"variant_index": 1, "confidence": "medium"},
    }

    words, changes = MODULE.apply_decisions(
        anchor, regions, decisions, mode="numeric_high"
    )

    assert words == ["sağol", "num:5"]
    assert changes == 1


def test_parse_decisions_drops_unknown_duplicate_and_out_of_range_rows() -> None:
    regions = [
        {
            "region_id": "S0000",
            "variants": [{"index": 0}, {"index": 1}],
        }
    ]
    raw = json_text = (
        '{"decisions":['
        '{"region_id":"S0000","variant_index":1,"confidence":"high"},'
        '{"region_id":"S0000","variant_index":0,"confidence":"low"},'
        '{"region_id":"missing","variant_index":0,"confidence":"high"}'
        "]}"
    )

    assert MODULE._parse_decisions(raw, regions) == {
        "S0000": {"variant_index": 1, "confidence": "high"}
    }


def test_gpt_audio_uses_supported_json_mode(tmp_path: Path) -> None:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"RIFF")
    regions = [
        {
            "region_id": "S0000",
            "start_sec": 0.0,
            "end_sec": 0.1,
            "context_before": "",
            "context_after": "",
            "variants": [
                {
                    "index": 0,
                    "text": "salam",
                    "support_families": ["anchor"],
                }
            ],
        }
    ]

    payload = MODULE.build_payload(
        audio=audio, model="openai/gpt-audio", regions=regions
    )

    assert "response_format" not in payload


def test_parse_decisions_accepts_region_keyed_object() -> None:
    regions = [
        {
            "region_id": "S0000",
            "variants": [{"index": 0}, {"index": 1}],
        }
    ]

    assert MODULE._parse_decisions(
        '{"S0000":{"variant_index":1,"confidence":"high"}}', regions
    ) == {"S0000": {"variant_index": 1, "confidence": "high"}}
