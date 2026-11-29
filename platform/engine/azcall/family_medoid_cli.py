from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .family_medoid import FamilyMedoidCandidate, select_family_medoid
from .hybrid_stt import fuse_results
from .transcript_adjudicator import result_text


def _candidate(value: str) -> tuple[str, str, Path]:
    label, separator, raw_path = value.partition("=")
    name, family_separator, family = label.partition(":")
    if (
        not separator
        or not family_separator
        or not name.strip()
        or not family.strip()
        or not raw_path.strip()
    ):
        raise argparse.ArgumentTypeError("Use NAME:FAMILY=/path/to/predictions")
    return name.strip(), family.strip(), Path(raw_path)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a Gold-free, family-balanced transcript medoid candidate"
    )
    parser.add_argument("packet", type=Path)
    parser.add_argument("--candidate", action="append", type=_candidate, required=True)
    parser.add_argument("--role-dir", type=Path, required=True)
    parser.add_argument("--call", action="append", default=[], metavar="CALL_ID")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    names = [name for name, _family, _path in args.candidate]
    if len(set(names)) != len(names):
        raise ValueError("Candidate names must be unique")
    packet = args.packet.resolve()
    role_root = args.role_dir.resolve()
    output_root = args.output_dir.resolve()
    calls = _read(packet / "tasks.json").get("calls", [])
    if args.call:
        requested = set(args.call)
        known = {str(call["call_id"]) for call in calls}
        unknown = sorted(requested - known)
        if unknown:
            raise ValueError(f"Unknown selected calls: {unknown}")
        calls = [call for call in calls if str(call["call_id"]) in requested]

    rows = []
    for call in calls:
        call_id = str(call["call_id"])
        source_id = str(call["source_id"])
        payloads: dict[str, dict] = {}
        medoid_candidates = []
        for name, family, directory in args.candidate:
            payload = _read(directory.resolve() / f"{call_id}.json")
            if str(payload.get("source_id") or "") != source_id:
                raise ValueError(f"Candidate source_id mismatch for {name}: {call_id}")
            payloads[name] = payload
            medoid_candidates.append(
                FamilyMedoidCandidate(name, family, result_text(payload))
            )
        selected, scores = select_family_medoid(medoid_candidates)
        role_result = _read(role_root / f"{call_id}.json")
        if str(role_result.get("source_id") or "") != source_id:
            raise ValueError(f"Role source_id mismatch: {call_id}")
        result = fuse_results(
            text_result=payloads[selected.name],
            role_result=role_result,
            allow_unmapped_timing=True,
        )
        result["schema_version"] = 1
        result["benchmark_type"] = "family_balanced_medoid_with_anchor_roles"
        result["provider"] = "local_family_medoid"
        result["model"] = "local/family-balanced-medoid-v1"
        result["family_medoid"] = {
            "selected_candidate": selected.name,
            "selected_family": selected.family,
            "scores": scores,
            "candidate_order": names,
            "role_source": str(role_result.get("model") or "anchor"),
            "gold_used": False,
            "promotion_allowed": False,
        }
        _write(output_root / f"{call_id}.json", result)
        rows.append(
            {
                "call_id": call_id,
                "selected_candidate": selected.name,
                "selected_family": selected.family,
                "scores": scores,
            }
        )
        print(f"{call_id}: {selected.name}", flush=True)
    _write(
        output_root / "summary.json",
        {
            "schema_version": 1,
            "method": "family_balanced_medoid_v1",
            "call_count": len(rows),
            "calls": rows,
            "promotion_allowed": False,
        },
    )


if __name__ == "__main__":
    main()
