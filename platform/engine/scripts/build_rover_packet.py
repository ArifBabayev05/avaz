from __future__ import annotations

import argparse
import json
from pathlib import Path

from azcall.hybrid_stt import (
    exclude_system_segments,
    fuse_results,
    map_provider_speaker_roles,
    merge_local_diarization,
)
from azcall.production_ensemble import _production_rover_candidate
from azcall.rover import align_token_confidences, fuse, fuse_confidence_weighted
from azcall.transcript_adjudicator import result_text


def _named_directory(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected NAME=DIRECTORY")
    return name.strip(), Path(raw_path.strip()).resolve()


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _token_confidences(result: dict) -> list[float | None]:
    word_confidences = []
    for segment in result.get("transcript", {}).get("segments", []):
        for word in segment.get("words", []):
            probability = word.get("probability")
            confidence = float(probability) if probability is not None else None
            word_confidences.append((str(word.get("text", "")), confidence))
    confidences, _exact = align_token_confidences(result_text(result), word_confidences)
    return confidences


def main() -> None:
    parser = argparse.ArgumentParser(description="Build anchored word-level ROVER outputs")
    parser.add_argument("--packet", required=True)
    parser.add_argument("--candidate-set", action="append", type=_named_directory, required=True)
    parser.add_argument("--weight", action="append", type=float)
    parser.add_argument("--primary-index", type=int, default=0)
    parser.add_argument("--confidence-aware", action="store_true")
    parser.add_argument("--production-selector", action="store_true")
    parser.add_argument("--default-confidence", type=float, default=0.75)
    parser.add_argument("--confidence-floor", type=float, default=0.3)
    parser.add_argument("--confidence-exponent", type=float, default=2.0)
    parser.add_argument("--null-confidence", type=float, default=1.0)
    parser.add_argument("--timing-dir")
    parser.add_argument("--role-aware-dir")
    parser.add_argument("--allow-unmapped-timing", action="store_true")
    parser.add_argument("--local-dir")
    parser.add_argument("--exclude-system", action="store_true")
    parser.add_argument("--call", action="append", default=[], metavar="CALL_ID")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if args.weight and len(args.weight) != len(args.candidate_set):
        raise SystemExit("Provide one --weight for each --candidate-set")

    packet = Path(args.packet).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    timing_root = Path(args.timing_dir).resolve() if args.timing_dir else None
    role_root = Path(args.role_aware_dir).resolve() if args.role_aware_dir else None
    local_root = Path(args.local_dir).resolve() if args.local_dir else None
    if (timing_root is None) != (role_root is None):
        raise SystemExit("--timing-dir and --role-aware-dir must be provided together")
    tasks = _read(packet / "tasks.json")
    names = [name for name, _directory in args.candidate_set]
    calls = tasks.get("calls", [])
    if args.call:
        requested = set(args.call)
        known = {str(call["call_id"]) for call in calls}
        unknown = sorted(requested - known)
        if unknown:
            raise ValueError(f"Unknown selected calls: {unknown}")
        calls = [call for call in calls if str(call["call_id"]) in requested]
    for call in calls:
        call_id = str(call["call_id"])
        candidates = [_read(directory / f"{call_id}.json") for _name, directory in args.candidate_set]
        texts = [result_text(candidate) for candidate in candidates]
        if args.production_selector:
            result = _production_rover_candidate(text_results=candidates)
            if result is None:
                raise RuntimeError(
                    f"{call_id} is missing a required production selector candidate"
                )
            tokens = []
            text = result_text(result)
        elif args.confidence_aware:
            tokens = fuse_confidence_weighted(
                texts,
                [_token_confidences(candidate) for candidate in candidates],
                weights=args.weight,
                primary_index=args.primary_index,
                default_confidence=args.default_confidence,
                confidence_floor=args.confidence_floor,
                confidence_exponent=args.confidence_exponent,
                null_confidence=args.null_confidence,
            )
        else:
            tokens = fuse(
                texts,
                weights=args.weight,
                primary_index=args.primary_index,
            )
        if not args.production_selector:
            text = " ".join(token.text for token in tokens)
            result = {
                "schema_version": 1,
                "benchmark_type": "anchored_word_level_rover",
                "source_id": str(call["source_id"]),
                "provider": "local_rover",
                "model": "local/anchored-word-rover-v1",
                "candidate_models": names,
                "configuration": {
                    "primary_index": args.primary_index,
                    "weights": args.weight or [1.0] * len(names),
                    "confidence_aware": args.confidence_aware,
                    "default_confidence": args.default_confidence,
                    "confidence_floor": args.confidence_floor,
                    "confidence_exponent": args.confidence_exponent,
                    "null_confidence": args.null_confidence,
                },
                "transcript": {"language": "aze", "text": text, "segments": []},
                "summary": {"status": "completed", "word_count": len(tokens)},
            }
        if timing_root is not None and role_root is not None:
            result = fuse_results(
                text_result=result,
                role_result=_read(timing_root / f"{call_id}.json"),
                allow_unmapped_timing=args.allow_unmapped_timing,
            )
            result = map_provider_speaker_roles(
                role_aware_result=_read(role_root / f"{call_id}.json"),
                provider_result=result,
                use_word_level_roles=True,
            )
            if local_root is not None:
                result = merge_local_diarization(
                    result, _read(local_root / f"{call_id}.json")
                )
            if args.exclude_system:
                result = exclude_system_segments(result)
            result["rover"] = {
                "candidate_models": names,
                "primary_index": args.primary_index,
                "weights": args.weight or [1.0] * len(names),
                "confidence_aware": args.confidence_aware,
            }
        (output / f"{call_id}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
