from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from .gemini_live_transcribe import (
    DEFAULT_LIVE_LANGUAGE_CODES,
    DEFAULT_LIVE_MODEL,
    enforce_text_only_evaluation_contract,
    transcribe,
    validate_cached_live_configuration,
)
from .gemini_transcribe import content_id
from .openrouter_stt import load_env_value


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Gemini 3.5 Transcribe Live over a private review packet"
    )
    parser.add_argument("packet")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--model", default=DEFAULT_LIVE_MODEL)
    parser.add_argument("--mode", choices=("verbatim", "smart"), default="verbatim")
    parser.add_argument("--language-code", action="append", default=[])
    parser.add_argument("--custom-vocabulary", action="append", default=[])
    parser.add_argument("--call", action="append", default=[])
    parser.add_argument("--chunk-ms", type=int, default=100)
    parser.add_argument("--receive-timeout-sec", type=float, default=15.0)
    parser.add_argument("--overall-timeout-sec", type=float)
    parser.add_argument(
        "--response-modality", choices=("text", "audio"), default="text"
    )
    parser.add_argument("--translation-target-language-code")
    parser.add_argument("--echo-target-language", action="store_true")
    parser.add_argument("--no-realtime-pacing", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    packet = Path(args.packet).resolve()
    output = Path(args.output_dir).resolve()
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    calls = list(manifest.get("calls", []))
    if not calls:
        parser.error("Packet has no calls")
    available = {str(call["call_id"]) for call in calls}
    requested = set(args.call)
    missing = sorted(requested - available)
    if missing:
        parser.error(f"Unknown packet call(s): {', '.join(missing)}")
    if requested:
        calls = [call for call in calls if str(call["call_id"]) in requested]

    api_key = (load_env_value("GEMINI_API_KEY", args.env_file) or "").strip()
    if not api_key:
        parser.error("GEMINI_API_KEY is missing")
    language_codes = tuple(args.language_code) or DEFAULT_LIVE_LANGUAGE_CODES
    vocabulary = tuple(dict.fromkeys(args.custom_vocabulary))
    completed: list[str] = []
    cached: list[str] = []
    failures: list[dict] = []

    for call in calls:
        call_id = str(call["call_id"])
        audio_path = (packet / str(call["audio_file"])).resolve()
        try:
            observed_source = content_id(audio_path)
            if observed_source != str(call["source_id"]):
                raise ValueError("Audio source_id mismatch")
            destination = output / f"{call_id}.json"
            if destination.is_file() and not args.force:
                payload = json.loads(destination.read_text(encoding="utf-8"))
                if (
                    payload.get("source_id") != observed_source
                    or payload.get("model") != args.model
                ):
                    raise ValueError("Cached result contract mismatch")
                changed = validate_cached_live_configuration(
                    payload,
                    mode=args.mode,
                    language_codes=language_codes,
                    custom_vocabulary=vocabulary,
                    chunk_ms=args.chunk_ms,
                    pace_audio=not args.no_realtime_pacing,
                    response_modality=args.response_modality,
                    translation_target_language_code=(
                        args.translation_target_language_code
                    ),
                    echo_target_language=args.echo_target_language,
                )
                if enforce_text_only_evaluation_contract(payload) or changed:
                    _write_json_atomic(destination, payload)
                cached.append(call_id)
                continue
            result = transcribe(
                audio_path=audio_path,
                api_key=api_key,
                model=args.model,
                language_codes=language_codes,
                custom_vocabulary=vocabulary,
                mode=args.mode,
                chunk_ms=args.chunk_ms,
                pace_audio=not args.no_realtime_pacing,
                receive_timeout_sec=args.receive_timeout_sec,
                overall_timeout_sec=args.overall_timeout_sec,
                response_modality=args.response_modality,
                translation_target_language_code=(
                    args.translation_target_language_code
                ),
                echo_target_language=args.echo_target_language,
            )
            _write_json_atomic(destination, result)
            completed.append(call_id)
            print(
                f"[{len(completed) + len(cached)}/{len(calls)}] {call_id}: "
                f"words={result['summary']['word_count']} "
                f"elapsed={result['summary']['elapsed_sec']}s",
                flush=True,
            )
        except Exception as error:
            failure = {
                "call_id": call_id,
                "error_type": type(error).__name__,
                "error_code": str(error)[:240],
            }
            failures.append(failure)
            print(
                f"[{len(completed) + len(cached) + len(failures)}/{len(calls)}] "
                f"{call_id}: failed {failure['error_type']} "
                f"{failure['error_code']}",
                flush=True,
            )

    summary = {
        "schema_version": 1,
        "provider": "google_gemini_live_api",
        "model": args.model,
        "mode": args.mode,
        "language_codes": list(language_codes),
        "custom_vocabulary_count": len(vocabulary),
        "response_modality": args.response_modality,
        "translation_target_language_code": args.translation_target_language_code,
        "echo_target_language": args.echo_target_language,
        "call_count": len(calls),
        "completed": sorted(completed),
        "cached": sorted(cached),
        "failures": sorted(failures, key=lambda row: row["call_id"]),
    }
    _write_json_atomic(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
