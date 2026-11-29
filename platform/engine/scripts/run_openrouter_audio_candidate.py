from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path

from azcall.openrouter_audio_chat import (
    DEFAULT_DOMAIN_TERMS,
    normalize_domain_terms,
    parse_role_aware_response,
    transcribe,
)
from azcall.openrouter_stt import load_env_value
from azcall.quality import normalized_words


MAX_TRANSCRIPT_WORDS_PER_AUDIO_SECOND = 6.0
MIN_TRANSCRIPT_WORD_LIMIT = 48
SENSITIVE_ERROR_FIELD = re.compile(
    r'("?(?:user_id|api_key|authorization)"?\s*:\s*)("[^"]*"|[^,}\s]+)',
    re.IGNORECASE,
)


def _source_id(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def _tasks(packet_dir: Path, call_ids: set[str] | None, limit: int | None) -> list[dict]:
    manifest = json.loads((packet_dir / "tasks.json").read_text(encoding="utf-8"))
    tasks: list[dict] = []
    for raw in manifest.get("calls", []):
        call_id = str(raw["call_id"])
        if call_ids and call_id not in call_ids:
            continue
        audio_path = (packet_dir / raw["audio_file"]).resolve()
        if not audio_path.is_file():
            raise FileNotFoundError(audio_path)
        actual_source_id = _source_id(audio_path)
        declared_source_id = str(raw.get("source_id") or actual_source_id)
        if declared_source_id != actual_source_id:
            raise ValueError(
                f"{call_id} source_id does not match the selected audio content"
            )
        preprocessing = raw.get("preprocessing_provenance")
        if preprocessing is not None and not isinstance(preprocessing, dict):
            raise ValueError(
                f"{call_id} preprocessing_provenance must be an object"
            )
        tasks.append(
            {
                "call_id": call_id,
                "source_id": declared_source_id,
                "audio_path": audio_path,
                "audio_duration_sec": float(raw.get("audio_duration_sec") or 0.0),
                "preprocessing_provenance": dict(preprocessing or {}),
            }
        )
    if call_ids:
        missing = sorted(call_ids - {task["call_id"] for task in tasks})
        if missing:
            raise ValueError(f"Unknown packet calls: {missing}")
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        tasks = tasks[:limit]
    if not tasks:
        raise ValueError("No packet tasks selected")
    return tasks


def _load_cached_result(
    path: Path,
    *,
    task: dict,
    model: str,
    role_aware: bool,
    domain_terms: list[str] | None = None,
) -> dict | None:
    if not path.is_file():
        return None
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (
        cached.get("source_id") != task["source_id"]
        or cached.get("call_id") != task["call_id"]
        or cached.get("model") != model
        or bool(cached.get("role_aware", False)) != role_aware
        or list(cached.get("domain_context_terms") or []) != list(domain_terms or [])
        or cached.get("status") != "completed"
        or not str(cached.get("text", "")).strip()
    ):
        return None
    gated = _apply_candidate_health_gate(cached)
    if gated.get("status") != "completed":
        _write_json(path, gated)
        return None
    if _enforce_text_only_evaluation_contract(gated):
        _write_json(path, gated)
    return gated


def _enforce_text_only_evaluation_contract(result: dict) -> bool:
    expected = {
        "source": "openrouter_audio_chat_text_only",
        "text": True,
        "segment_roles": bool(result.get("role_aware", False)),
        "time_alignment": False,
        "diarization": False,
    }
    if result.get("evaluation_capabilities") == expected:
        return False
    result["evaluation_capabilities"] = expected
    return True


def _apply_candidate_health_gate(result: dict) -> dict:
    if result.get("status") != "completed":
        return result
    duration = max(0.0, float(result.get("audio_duration_sec") or 0.0))
    observed = int(result.get("word_count") or 0)
    maximum = max(
        MIN_TRANSCRIPT_WORD_LIMIT,
        math.ceil(duration * MAX_TRANSCRIPT_WORDS_PER_AUDIO_SECOND),
    )
    if observed <= maximum:
        return result
    failed = dict(result)
    failed.update(
        {
            "status": "failed",
            "text": "",
            "word_count": 0,
            "observed_word_count": observed,
            "error_type": "CandidateHealthGateError",
            "error": (
                f"Transcript density exceeded the fail-closed limit: "
                f"{observed} words for {duration:.3f}s audio; maximum {maximum}"
            ),
            "health_gate": {
                "status": "failed",
                "reason": "excessive_transcript_density",
                "observed_word_count": observed,
                "max_word_count": maximum,
            },
            "transcript": {
                "audio_duration_sec": duration,
                "segments": [],
            },
            "capabilities": {
                "word_timestamps_returned": False,
                "speaker_labels_returned": False,
                "overlap_labels_returned": False,
                "role_timestamps_synthetic": False,
            },
        }
    )
    _enforce_text_only_evaluation_contract(failed)
    return failed


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _sanitize_error_text(value: object) -> str:
    return SENSITIVE_ERROR_FIELD.sub(r'\1"[redacted]"', str(value))[:500]


def _sanitize_result_error(result: dict) -> bool:
    if "error" not in result:
        return False
    sanitized = _sanitize_error_text(result["error"])
    if sanitized == result["error"]:
        return False
    result["error"] = sanitized
    return True


def _transcribe_with_retry(*, attempts: int, backoff_sec: float, **kwargs):
    if attempts <= 0:
        raise ValueError("attempts must be positive")
    for attempt in range(1, attempts + 1):
        try:
            return transcribe(**kwargs)
        except (OSError, RuntimeError, ValueError) as error:
            message = str(error).lower()
            retryable = isinstance(error, OSError) or any(
                marker in message
                for marker in (
                    "response has no transcript text",
                    "http 408",
                    "http 429",
                    "http 500",
                    "http 502",
                    "http 503",
                    "http 504",
                )
            )
            if not retryable or attempt == attempts:
                raise
            time.sleep(backoff_sec * attempt)
    raise RuntimeError("Audio transcription retry loop terminated unexpectedly")


def _completed_result(
    *,
    task: dict,
    model: str,
    text: str,
    elapsed_sec: float,
    usage: dict,
    role_aware: bool,
    domain_terms: list[str] | None = None,
) -> dict:
    duration = float(task["audio_duration_sec"])
    segments = (
        parse_role_aware_response(text, duration_sec=duration)
        if role_aware
        else [
            {
                "start": 0.0,
                "end": duration,
                "text": text.strip(),
                "words": [],
                "role": "unknown",
                "overlap": False,
            }
        ]
    )
    word_count = sum(len(normalized_words(segment["text"])) for segment in segments)
    result = {
        "schema_version": 1,
        "benchmark_type": "openrouter_audio_chat_text_only",
        "call_id": task["call_id"],
        "source_id": task["source_id"],
        "provider": "openrouter",
        "model": model,
        "role_aware": role_aware,
        "domain_context_terms": list(domain_terms or []),
        "status": "completed",
        "audio_duration_sec": duration,
        "elapsed_sec": round(elapsed_sec, 3),
        "real_time_factor": round(elapsed_sec / max(duration, 1e-9), 4),
        "text": text.strip(),
        "word_count": word_count,
        "reported_cost": usage.get("cost"),
        "transcript": {
            "audio_duration_sec": duration,
            "segments": segments,
        },
        "diarization": {"turns": []},
        "capabilities": {
            "word_timestamps_returned": False,
            "speaker_labels_returned": role_aware,
            "overlap_labels_returned": role_aware,
            "role_timestamps_synthetic": role_aware,
        },
        "evaluation_capabilities": {
            "source": "openrouter_audio_chat_text_only",
            "text": True,
            "segment_roles": role_aware,
            "time_alignment": False,
            "diarization": False,
        },
        "accuracy_status": "awaiting_adjudicated_gold",
    }
    if task.get("preprocessing_provenance"):
        result["preprocessing_provenance"] = dict(
            task["preprocessing_provenance"]
        )
    _enforce_text_only_evaluation_contract(result)
    return _apply_candidate_health_gate(result)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run one OpenRouter audio model over a private review packet"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--packet", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--calls", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--timeout-sec", type=float, default=240.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--retry-backoff-sec", type=float, default=1.0)
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help="Validate and migrate selected cached rows without calling OpenRouter",
    )
    parser.add_argument("--role-aware", action="store_true")
    parser.add_argument(
        "--default-domain-context",
        action="store_true",
        help="Supply the fixed AzCall retail/banking glossary to the model",
    )
    parser.add_argument(
        "--domain-term",
        action="append",
        default=[],
        help="Add a bounded non-Gold term to the model context (repeatable)",
    )
    args = parser.parse_args()

    packet_dir = Path(args.packet).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tasks = _tasks(packet_dir, set(args.calls) if args.calls else None, args.limit)
    default_terms = DEFAULT_DOMAIN_TERMS if args.default_domain_context else ()
    domain_terms = normalize_domain_terms(
        (*default_terms, *args.domain_term)
    )
    api_key = None
    if not args.cache_only:
        api_key = load_env_value("OPENROUTER_API_KEY", args.env_file)
        if not api_key:
            raise SystemExit(
                "OPENROUTER_API_KEY is missing. Put it in the local .env file; "
                "do not pass secrets on the command line."
            )

    rows: list[dict] = []
    cache_hits = 0
    for index, task in enumerate(tasks, start=1):
        result_path = output_dir / f"{task['call_id']}.json"
        cached = _load_cached_result(
            result_path,
            task=task,
            model=args.model,
            role_aware=args.role_aware,
            domain_terms=domain_terms,
        )
        if cached is not None:
            cache_hits += 1
            rows.append(cached)
            print(
                f"[{index}/{len(tasks)}] {task['call_id']}: cached "
                f"words={cached['word_count']} rtf={cached['real_time_factor']}",
                flush=True,
            )
            continue
        if args.cache_only:
            if not result_path.is_file():
                raise SystemExit(f"Cache-only row is missing: {result_path}")
            row = json.loads(result_path.read_text(encoding="utf-8"))
            if (
                row.get("source_id") != task["source_id"]
                or row.get("call_id") != task["call_id"]
                or row.get("model") != args.model
                or bool(row.get("role_aware", False)) != args.role_aware
                or list(row.get("domain_context_terms") or []) != domain_terms
            ):
                raise SystemExit(
                    f"Cache-only row identity does not match: {result_path}"
                )
            if _sanitize_result_error(row):
                _write_json(result_path, row)
            rows.append(row)
            print(
                f"[{index}/{len(tasks)}] {task['call_id']}: cache-validated "
                f"status={row['status']} words={row['word_count']}",
                flush=True,
            )
            continue

        started = time.time()
        try:
            assert api_key is not None
            response, text, elapsed = _transcribe_with_retry(
                attempts=args.max_attempts,
                backoff_sec=args.retry_backoff_sec,
                audio_path=task["audio_path"],
                model=args.model,
                api_key=api_key,
                timeout_sec=args.timeout_sec,
                max_tokens=args.max_tokens,
                role_aware=args.role_aware,
                domain_terms=domain_terms,
            )
            row = _completed_result(
                task=task,
                model=args.model,
                text=text,
                elapsed_sec=elapsed,
                usage=response.get("usage", {}),
                role_aware=args.role_aware,
                domain_terms=domain_terms,
            )
        except Exception as error:
            row = {
                "schema_version": 1,
                "benchmark_type": "openrouter_audio_chat_text_only",
                "call_id": task["call_id"],
                "source_id": task["source_id"],
                "provider": "openrouter",
                "model": args.model,
                "role_aware": args.role_aware,
                "status": "failed",
                "audio_duration_sec": task["audio_duration_sec"],
                "elapsed_sec": round(time.time() - started, 3),
                "real_time_factor": None,
                "text": "",
                "word_count": 0,
                "reported_cost": None,
                "error_type": type(error).__name__,
                "error": _sanitize_error_text(error),
                "accuracy_status": "awaiting_adjudicated_gold",
            }
            if task.get("preprocessing_provenance"):
                row["preprocessing_provenance"] = dict(
                    task["preprocessing_provenance"]
                )
        _write_json(result_path, row)
        rows.append(row)
        print(
            f"[{index}/{len(tasks)}] {task['call_id']}: {row['status']} "
            f"words={row['word_count']} rtf={row['real_time_factor']}",
            flush=True,
        )

    completed = [row for row in rows if row["status"] == "completed"]
    summary = {
        "schema_version": 1,
        "provider": "openrouter",
        "model": args.model,
        "domain_context_terms": domain_terms,
        "clip_count": len(rows),
        "completed_clip_count": len(completed),
        "failed_clip_count": len(rows) - len(completed),
        "cache_hit_count": cache_hits,
        "audio_duration_sec": round(
            sum(float(row["audio_duration_sec"]) for row in rows), 3
        ),
        "elapsed_sec": round(sum(float(row["elapsed_sec"]) for row in rows), 3),
        "word_count": sum(int(row["word_count"]) for row in rows),
        "total_reported_cost": round(
            sum(float(row.get("reported_cost") or 0.0) for row in rows), 8
        ),
        "accuracy_status": "awaiting_adjudicated_gold",
    }
    _write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
