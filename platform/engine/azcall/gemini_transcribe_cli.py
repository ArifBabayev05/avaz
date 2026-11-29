from __future__ import annotations

import argparse
import json
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .gemini_transcribe import (
    DEFAULT_LANGUAGE_CODES,
    DEFAULT_MODEL,
    content_id,
    transcribe,
    validate_cached_transcribe_configuration,
)
from .openrouter_stt import load_env_value


def _is_fatal_quota_error(error: Exception) -> bool:
    rendered = str(error).lower()
    return (
        "exceeded your current quota" in rendered
        and ("billing" in rendered or "plan" in rendered)
    )


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(rendered)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Gemini 3.5 Transcribe over a private review packet"
    )
    parser.add_argument("packet")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--mode", choices=("verbatim", "smart"), default="verbatim")
    parser.add_argument(
        "--language-code", action="append", default=[], metavar="BCP47"
    )
    parser.add_argument(
        "--auto-language",
        action="store_true",
        help="Omit language constraints so Gemini can detect code-switching",
    )
    parser.add_argument(
        "--custom-vocabulary", action="append", default=[], metavar="PHRASE"
    )
    parser.add_argument("--diarize", action="store_true")
    parser.add_argument("--word-timestamps", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--call",
        action="append",
        default=[],
        metavar="CALL_ID",
        help="Run only the selected packet call; repeat to select multiple calls",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")
    if args.auto_language and args.language_code:
        parser.error("--auto-language cannot be combined with --language-code")

    packet = Path(args.packet).resolve()
    output_dir = Path(args.output_dir).resolve()
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    calls = manifest.get("calls")
    if not isinstance(calls, list) or not calls:
        parser.error("Packet has no calls")
    packet_call_ids = {str(call.get("call_id")) for call in calls}
    requested_call_ids = set(args.call)
    unknown_call_ids = sorted(requested_call_ids - packet_call_ids)
    if unknown_call_ids:
        parser.error(f"Unknown packet call(s): {', '.join(unknown_call_ids)}")
    if requested_call_ids:
        calls = [
            call for call in calls if str(call.get("call_id")) in requested_call_ids
        ]
    api_key = (load_env_value("GEMINI_API_KEY", args.env_file) or "").strip()
    if not api_key:
        parser.error("GEMINI_API_KEY is missing")
    language_codes = (
        ()
        if args.auto_language
        else (tuple(args.language_code) or DEFAULT_LANGUAGE_CODES)
    )
    vocabulary = tuple(dict.fromkeys(args.custom_vocabulary))

    completed: list[str] = []
    cached: list[str] = []
    skipped: list[str] = []
    failures: list[dict] = []
    fatal_provider_error = threading.Event()

    def process_call(call: dict) -> tuple[str, str]:
        call_id = str(call["call_id"])
        if fatal_provider_error.is_set():
            return call_id, "skipped_fatal_provider_error"
        audio_path = packet / str(call["audio_file"])
        if not audio_path.is_file():
            raise ValueError(f"Audio is missing for {call_id}")
        expected_source = str(call.get("source_id") or "")
        observed_source = content_id(audio_path)
        if expected_source and observed_source != expected_source:
            raise ValueError(f"Audio source_id mismatch for {call_id}")
        destination = output_dir / f"{call_id}.json"
        if destination.is_file() and not args.force:
            cached_payload = json.loads(destination.read_text(encoding="utf-8"))
            if cached_payload.get("source_id") != observed_source:
                raise ValueError(f"Cached source_id mismatch for {call_id}")
            changed = validate_cached_transcribe_configuration(
                cached_payload,
                model=args.model,
                mode=args.mode,
                language_codes=language_codes,
                custom_vocabulary=vocabulary,
                diarize=args.diarize,
                word_timestamps=args.word_timestamps,
            )
            if changed:
                _write_json_atomic(destination, cached_payload)
            return call_id, "cached"
        try:
            result = transcribe(
                audio_path=audio_path,
                api_key=api_key,
                model=args.model,
                mode=args.mode,
                language_codes=language_codes,
                custom_vocabulary=vocabulary,
                diarize=args.diarize,
                word_timestamps=args.word_timestamps,
            )
        except Exception as error:
            if _is_fatal_quota_error(error):
                fatal_provider_error.set()
            raise
        _write_json_atomic(destination, result)
        return call_id, "completed"

    with ThreadPoolExecutor(max_workers=min(args.workers, len(calls))) as pool:
        futures = {pool.submit(process_call, call): call for call in calls}
        for future in as_completed(futures):
            call = futures[future]
            call_id = str(call.get("call_id", "unknown"))
            try:
                resolved_call, status = future.result()
                if status == "cached":
                    cached.append(resolved_call)
                elif status == "completed":
                    completed.append(resolved_call)
                else:
                    skipped.append(resolved_call)
            except Exception as error:
                if _is_fatal_quota_error(error):
                    fatal_provider_error.set()
                failures.append(
                    {
                        "call_id": call_id,
                        "error_type": type(error).__name__,
                        "error_code": str(error)[:240],
                    }
                )

    summary = {
        "schema_version": 1,
        "provider": "google_gemini_api",
        "model": args.model,
        "mode": args.mode,
        "language_codes": list(language_codes),
        "language_auto_detection": not language_codes,
        "custom_vocabulary_count": len(vocabulary),
        "diarize": args.diarize,
        "word_timestamps": args.word_timestamps,
        "call_count": len(calls),
        "selected_calls": sorted(str(call["call_id"]) for call in calls),
        "completed": sorted(completed),
        "cached": sorted(cached),
        "skipped_fatal_provider_error": sorted(skipped),
        "fatal_provider_error": fatal_provider_error.is_set(),
        "failures": sorted(failures, key=lambda item: item["call_id"]),
    }
    _write_json_atomic(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
