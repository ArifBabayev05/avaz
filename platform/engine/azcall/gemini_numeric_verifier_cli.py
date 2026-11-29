from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .gemini_numeric_verifier import (
    DEFAULT_AUDIO_TRANSPORT,
    DEFAULT_MODEL,
    DEFAULT_PROMPT_VERSION,
    PROMPTS,
    candidate_metadata,
    verify,
)
from .gemini_transcribe import content_id
from .gemini_transcribe_cli import _write_json_atomic
from .openrouter_stt import load_env_value
from .transcript_adjudicator import result_text


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract source-verified numeric evidence from a private audio packet"
    )
    parser.add_argument("packet")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--first", help="Optional first untrusted prediction directory")
    parser.add_argument("--second", help="Optional second untrusted prediction directory")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--audio-transport",
        choices=("files", "inline"),
        default=DEFAULT_AUDIO_TRANSPORT,
    )
    parser.add_argument(
        "--prompt-version", choices=tuple(PROMPTS), default=DEFAULT_PROMPT_VERSION
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--retry-backoff-sec", type=float, default=3.0)
    parser.add_argument("--timeout-sec", type=float, default=120.0)
    parser.add_argument("--call", action="append", default=[], metavar="CALL_ID")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if (
        args.workers <= 0
        or args.retries < 0
        or args.retry_backoff_sec < 0
        or args.timeout_sec <= 0
    ):
        parser.error("Worker/retry values must be non-negative and workers positive")
    if bool(args.first) != bool(args.second):
        parser.error("Both --first and --second are required for candidate-aware mode")

    packet = Path(args.packet).resolve()
    output_dir = Path(args.output_dir).resolve()
    first_dir = Path(args.first).resolve() if args.first else None
    second_dir = Path(args.second).resolve() if args.second else None
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    calls = manifest.get("calls")
    if not isinstance(calls, list) or not calls:
        parser.error("Packet has no calls")
    requested = set(args.call)
    known = {str(call.get("call_id")) for call in calls}
    unknown = sorted(requested - known)
    if unknown:
        parser.error(f"Unknown packet call(s): {', '.join(unknown)}")
    if requested:
        calls = [call for call in calls if str(call.get("call_id")) in requested]

    api_key = (load_env_value("GEMINI_API_KEY", args.env_file) or "").strip()
    if not api_key:
        parser.error("GEMINI_API_KEY is missing")
    completed: list[str] = []
    cached: list[str] = []
    failures: list[dict] = []

    def process(call: dict) -> tuple[str, str]:
        call_id = str(call["call_id"])
        audio = packet / str(call["audio_file"])
        source_id = content_id(audio)
        if str(call.get("source_id") or source_id) != source_id:
            raise ValueError(f"Audio source_id mismatch for {call_id}")
        candidate_texts = None
        expected_candidate_fingerprint = None
        if first_dir is not None and second_dir is not None:
            candidates = []
            for directory in (first_dir, second_dir):
                candidate = json.loads(
                    (directory / f"{call_id}.json").read_text(encoding="utf-8")
                )
                if candidate.get("source_id") != source_id:
                    raise ValueError(f"Candidate source_id mismatch for {call_id}")
                text = result_text(candidate).strip()
                if not text:
                    raise ValueError(f"Candidate transcript is empty for {call_id}")
                candidates.append(text)
            candidate_texts = (candidates[0], candidates[1])
            expected_candidate_fingerprint = candidate_metadata(candidate_texts)[
                "fingerprint"
            ]
        destination = output_dir / f"{call_id}.json"
        if destination.is_file() and not args.force:
            existing = json.loads(destination.read_text(encoding="utf-8"))
            if (
                existing.get("source_id") != source_id
                or existing.get("model") != args.model
                or existing.get("prompt_version") != args.prompt_version
                or existing.get("audio_transport") != args.audio_transport
                or (
                    (existing.get("candidate_evidence") or {}).get("fingerprint")
                    != expected_candidate_fingerprint
                )
            ):
                raise ValueError(f"Cached verifier configuration mismatch for {call_id}")
            return call_id, "cached"
        for attempt in range(args.retries + 1):
            try:
                result = verify(
                    audio_path=audio,
                    api_key=api_key,
                    model=args.model,
                    prompt_version=args.prompt_version,
                    audio_transport=args.audio_transport,
                    timeout_sec=args.timeout_sec,
                    candidate_texts=candidate_texts,
                )
                _write_json_atomic(destination, result)
                return call_id, "completed"
            except Exception:
                if attempt >= args.retries:
                    raise
                time.sleep(args.retry_backoff_sec * (attempt + 1))
        raise AssertionError("unreachable")

    with ThreadPoolExecutor(max_workers=min(args.workers, len(calls))) as pool:
        futures = {pool.submit(process, call): call for call in calls}
        for future in as_completed(futures):
            call_id = str(futures[future].get("call_id", "unknown"))
            try:
                resolved, status = future.result()
                (cached if status == "cached" else completed).append(resolved)
                print(f"{resolved}: {status}", flush=True)
            except Exception as error:
                failures.append(
                    {
                        "call_id": call_id,
                        "error_type": type(error).__name__,
                        "error_code": str(error)[:240],
                    }
                )
                print(f"{call_id}: failed ({type(error).__name__})", flush=True)

    summary = {
        "schema_version": 1,
        "provider": "google_gemini_api",
        "model": args.model,
        "prompt_version": args.prompt_version,
        "audio_transport": args.audio_transport,
        "candidate_sets": (
            {"first": str(first_dir), "second": str(second_dir)}
            if first_dir is not None and second_dir is not None
            else None
        ),
        "call_count": len(calls),
        "selected_calls": sorted(str(call["call_id"]) for call in calls),
        "completed": sorted(completed),
        "cached": sorted(cached),
        "failures": sorted(failures, key=lambda item: item["call_id"]),
    }
    _write_json_atomic(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
