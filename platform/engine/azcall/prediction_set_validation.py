from __future__ import annotations

import json
from pathlib import Path


def read_source_verified_json(
    path: Path,
    *,
    expected_source_id: str,
    artifact: str,
) -> dict:
    """Read a cached result only when it belongs to the expected audio content."""
    if not expected_source_id:
        raise ValueError(f"Missing expected source_id for {artifact}: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    observed_source_id = str(payload.get("source_id") or "")
    if observed_source_id != expected_source_id:
        raise ValueError(
            f"{artifact} source_id mismatch for {path}: "
            f"expected {expected_source_id}, observed {observed_source_id or '<missing>'}"
        )
    return payload
