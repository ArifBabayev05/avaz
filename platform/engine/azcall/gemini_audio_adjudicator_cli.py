from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .gemini_audio_adjudicator import (
    DEFAULT_AUDIO_TRANSPORT,
    DEFAULT_MODEL,
    DEFAULT_PROMPT_VERSION,
    PROMPTS,
    adjudicate,
    domain_examples_digest,
    normalize_domain_examples,
)
from .gemini_transcribe import content_id
from .gemini_transcribe_cli import _write_json_atomic
from .openrouter_stt import load_env_value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Adjudicate two packet prediction sets with Gemini audio evidence"
    )
    parser.add_argument("packet")
    parser.add_argument("--first", required=True)
    parser.add_argument("--second", required=True)
    parser.add_argument(
        "--additional",
        action="append",
        default=[],
        help="Additional source-verified candidate directory (repeatable)",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--domain-examples",
        help="JSON file with independent candidate_text/verified_text examples",
    )
    parser.add_argument("--env-file", default=".env")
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
    parser.add_argument(
        "--thinking-level",
        choices=("minimal", "low", "medium", "high"),
    )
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

    packet = Path(args.packet).resolve()
    first_dir = Path(args.first).resolve()
    second_dir = Path(args.second).resolve()
    additional_dirs = [Path(value).resolve() for value in args.additional]
    output_dir = Path(args.output_dir).resolve()
    domain_examples: tuple[dict, ...] = ()
    domain_examples_path = None
    if args.domain_examples:
        domain_examples_path = Path(args.domain_examples).resolve()
        payload = json.loads(domain_examples_path.read_text(encoding="utf-8"))
        raw_examples = payload.get("examples") if isinstance(payload, dict) else None
        if not isinstance(raw_examples, list):
            parser.error("Domain examples JSON has no examples list")
        try:
            domain_examples = normalize_domain_examples(raw_examples)
        except ValueError as error:
            parser.error(str(error))
    examples_digest = domain_examples_digest(domain_examples)
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    calls = manifest.get("calls")
    if not isinstance(calls, list) or not calls:
        parser.error("Packet has no calls")
    known = {str(call.get("call_id")) for call in calls}
    requested = set(args.call)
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

    def process_call(call: dict) -> tuple[str, str]:
        call_id = str(call["call_id"])
        audio_path = packet / str(call["audio_file"])
        source_id = content_id(audio_path)
        expected_source = str(call.get("source_id") or "")
        if expected_source and expected_source != source_id:
            raise ValueError(f"Audio source_id mismatch for {call_id}")
        first_path = first_dir / f"{call_id}.json"
        second_path = second_dir / f"{call_id}.json"
        additional_paths = [directory / f"{call_id}.json" for directory in additional_dirs]
        if (
            not first_path.is_file()
            or not second_path.is_file()
            or any(not path.is_file() for path in additional_paths)
        ):
            raise ValueError(f"Candidate prediction is missing for {call_id}")
        first = json.loads(first_path.read_text(encoding="utf-8"))
        second = json.loads(second_path.read_text(encoding="utf-8"))
        additional = tuple(
            json.loads(path.read_text(encoding="utf-8"))
            for path in additional_paths
        )
        destination = output_dir / f"{call_id}.json"
        if destination.is_file() and not args.force:
            existing = json.loads(destination.read_text(encoding="utf-8"))
            capabilities = existing.get("capabilities", {})
            if (
                existing.get("source_id") != source_id
                or existing.get("model") != args.model
                or capabilities.get("prompt_version") != args.prompt_version
                or capabilities.get("audio_transport", "files")
                != args.audio_transport
                or capabilities.get("domain_examples_digest") != examples_digest
            ):
                raise ValueError(f"Cached adjudicator configuration mismatch for {call_id}")
            return call_id, "cached"

        for attempt in range(args.retries + 1):
            try:
                result = adjudicate(
                    audio_path=audio_path,
                    api_key=api_key,
                    first=first,
                    second=second,
                    model=args.model,
                    prompt_version=args.prompt_version,
                    audio_transport=args.audio_transport,
                    timeout_sec=args.timeout_sec,
                    thinking_level=args.thinking_level,
                    additional_candidates=additional,
                    domain_examples=domain_examples,
                )
                _write_json_atomic(destination, result)
                return call_id, "completed"
            except Exception:
                if attempt >= args.retries:
                    raise
                time.sleep(args.retry_backoff_sec * (attempt + 1))
        raise AssertionError("unreachable")

    with ThreadPoolExecutor(max_workers=min(args.workers, len(calls))) as pool:
        futures = {pool.submit(process_call, call): call for call in calls}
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
        "timeout_sec": args.timeout_sec,
        "thinking_level": args.thinking_level,
        "domain_examples": {
            "path": str(domain_examples_path) if domain_examples_path else None,
            "count": len(domain_examples),
            "digest": examples_digest,
        },
        "candidate_sets": {
            "first": str(first_dir),
            "second": str(second_dir),
            "additional": [str(directory) for directory in additional_dirs],
        },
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
