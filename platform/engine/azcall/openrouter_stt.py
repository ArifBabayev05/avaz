from __future__ import annotations

import base64
import json
import os
import re
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from difflib import SequenceMatcher
from pathlib import Path
from statistics import median

import certifi
import requests

from .audio import AudioInspector
from .quality import normalized_words
from .stt_benchmark import file_source_id


OPENROUTER_MODELS_URL = (
    "https://openrouter.ai/api/v1/models?output_modalities=transcription"
)
OPENROUTER_TRANSCRIPTIONS_URL = (
    "https://openrouter.ai/api/v1/audio/transcriptions"
)
OPENROUTER_TLS_CONTEXT = ssl.create_default_context(cafile=certifi.where())
_CACHE_VALUE_UNSET = object()


def load_env_value(name: str, env_file: str | Path | None = None) -> str | None:
    value = os.environ.get(name)
    if value:
        return value
    if env_file is None:
        return None
    path = Path(env_file)
    if not path.is_file():
        return None
    selected: str | None = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        if key.strip() != name:
            continue
        candidate = raw_value.strip().strip('"').strip("'")
        if candidate:
            selected = candidate
    return selected


def load_completed_result(
    path: str | Path,
    *,
    source_id: str | None = None,
    model: str | None = None,
    language_hint: str | None | object = _CACHE_VALUE_UNSET,
) -> dict | None:
    candidate = Path(path)
    if not candidate.is_file():
        return None
    stored = json.loads(candidate.read_text(encoding="utf-8"))
    if stored.get("summary", {}).get("status") != "completed":
        return None
    if source_id is not None and stored.get("source_id") != source_id:
        return None
    if model is not None and stored.get("model") != model:
        return None
    if (
        language_hint is not _CACHE_VALUE_UNSET
        and stored.get("language_hint") != language_hint
    ):
        return None
    return stored


def discover_models(timeout_sec: float = 30.0) -> list[dict]:
    request = urllib.request.Request(
        OPENROUTER_MODELS_URL,
        headers={"Accept": "application/json", "User-Agent": "AzCall/0.5"},
    )
    with urllib.request.urlopen(
        request,
        timeout=timeout_sec,
        context=OPENROUTER_TLS_CONTEXT,
    ) as response:
        payload = json.loads(response.read().decode("utf-8"))
    models: list[dict] = []
    for raw in payload.get("data", []):
        architecture = raw.get("architecture", {})
        models.append(
            {
                "id": str(raw["id"]),
                "name": str(raw.get("name", raw["id"])),
                "pricing": raw.get("pricing", {}),
                "input_modalities": architecture.get("input_modalities", []),
                "output_modalities": architecture.get("output_modalities", []),
            }
        )
    return sorted(models, key=lambda item: item["id"])


def _safe_model_dir(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", model).strip("_")


def transcribe(
    *,
    audio_path: str | Path,
    model: str,
    api_key: str,
    language: str | None = "az",
    timeout_sec: float = 90.0,
    response_format: str | None = None,
    timestamp_granularities: list[str] | None = None,
    provider_options: dict[str, dict] | None = None,
) -> tuple[dict, float]:
    audio = Path(audio_path)
    payload = {
        "model": model,
        "input_audio": {
            "data": base64.b64encode(audio.read_bytes()).decode("ascii"),
            "format": audio.suffix.lower().lstrip(".") or "wav",
        },
        "temperature": 0,
    }
    if language and language.lower() != "auto":
        payload["language"] = language
    if response_format:
        payload["response_format"] = response_format
    if timestamp_granularities:
        payload["timestamp_granularities"] = timestamp_granularities
    if provider_options:
        payload["provider"] = {"options": provider_options}
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "AzCall/0.5",
    }
    started = time.time()
    try:
        response = requests.post(
            OPENROUTER_TRANSCRIPTIONS_URL,
            json=payload,
            headers=headers,
            timeout=(30.0, timeout_sec),
            verify=certifi.where(),
        )
    except requests.RequestException:
        raise
    if not response.ok:
        raise RuntimeError(
            f"OpenRouter HTTP {response.status_code}: {response.text[:2000]}"
        )
    result = response.json()
    elapsed = time.time() - started
    if not isinstance(result.get("text"), str):
        raise ValueError("OpenRouter response has no transcript text")
    return result, elapsed


def run_models(
    *,
    audio_path: str | Path,
    models: list[str],
    output_dir: str | Path,
    api_key: str,
    language: str | None = "az",
    timeout_sec: float = 90.0,
) -> dict:
    if not models:
        raise ValueError("At least one OpenRouter model is required")
    audio = Path(audio_path).resolve()
    profile = AudioInspector().inspect(audio)
    source_id = file_source_id(audio)
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for index, model in enumerate(models, start=1):
        destination = root / f"{_safe_model_dir(model)}.json"
        stored = load_completed_result(
            destination,
            source_id=source_id,
            model=model,
            language_hint=language,
        )
        if stored is not None:
            rows.append(stored["summary"])
            continue
        try:
            response, elapsed = transcribe(
                audio_path=audio,
                model=model,
                api_key=api_key,
                language=language,
                timeout_sec=timeout_sec,
            )
            text = response["text"].strip()
            usage = response.get("usage", {})
            result = {
                "schema_version": 1,
                "benchmark_type": "openrouter_stt_text_only",
                "source_id": source_id,
                "provider": "openrouter",
                "model": model,
                "language_hint": language,
                "audio": asdict(profile),
                "transcript": {
                    "audio_duration_sec": profile.duration_sec,
                    "elapsed_sec": round(elapsed, 3),
                    "real_time_factor": round(
                        elapsed / max(profile.duration_sec, 1e-9), 4
                    ),
                    "segments": [
                        {
                            "start": 0.0,
                            "end": profile.duration_sec,
                            "text": text,
                            "words": [],
                            "role": "unknown",
                        }
                    ],
                },
                "usage": usage,
                "capabilities": {
                    "word_timestamps_returned": False,
                    "speaker_labels_returned": False,
                },
                "summary": {
                    "model": model,
                    "status": "completed",
                    "elapsed_sec": round(elapsed, 3),
                    "real_time_factor": round(
                        elapsed / max(profile.duration_sec, 1e-9), 4
                    ),
                    "character_count": len(text),
                    "cost": usage.get("cost"),
                },
            }
            destination.write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            rows.append(result["summary"])
            print(
                f"[{index}/{len(models)}] {model}: completed "
                f"rtf={result['summary']['real_time_factor']}",
                flush=True,
            )
        except Exception as error:
            failure = {
                "model": model,
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
            }
            destination.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "benchmark_type": "openrouter_stt_text_only",
                        "source_id": source_id,
                        "provider": "openrouter",
                        "model": model,
                        "summary": failure,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            rows.append(failure)
            print(
                f"[{index}/{len(models)}] {model}: failed ({type(error).__name__})",
                flush=True,
            )
    summary = {
        "schema_version": 1,
        "provider": "openrouter",
        "source_id": source_id,
        "audio_duration_sec": profile.duration_sec,
        "requested_models": len(models),
        "completed_models": sum(row["status"] == "completed" for row in rows),
        "failed_models": sum(row["status"] == "failed" for row in rows),
        "total_reported_cost": round(
            sum(float(row.get("cost") or 0.0) for row in rows), 8
        ),
        "models": rows,
        "accuracy_status": "awaiting_human_reference",
    }
    (root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def add_results_to_review_packet(
    *,
    results_dir: str | Path,
    packet_dir: str | Path,
    call_id: str,
    label_prefix: str = "OpenRouter / ",
) -> dict:
    results_root = Path(results_dir).resolve()
    packet_root = Path(packet_dir).resolve()
    manifest_path = packet_root / "tasks.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    call = next(
        (item for item in manifest.get("calls", []) if item.get("call_id") == call_id),
        None,
    )
    if call is None:
        raise ValueError(f"Unknown review call: {call_id}")

    candidates = dict(call.get("candidates", {}))
    for name in list(candidates):
        if name.startswith("OpenRouter "):
            del candidates[name]

    added: list[str] = []
    expected_source_id = str(call.get("source_id", ""))
    for result_path in sorted(results_root.glob("*.json")):
        if result_path.name == "summary.json":
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("summary", {}).get("status") != "completed":
            continue
        if str(result.get("source_id", "")) != expected_source_id:
            raise ValueError(
                f"Source mismatch for {result.get('model', result_path.stem)}"
            )
        model = str(result["model"])
        label = f"{label_prefix}{model}"
        segments = result.get("transcript", {}).get("segments", [])
        candidates[label] = [
            {
                "start": round(float(segment.get("start", 0.0)), 3),
                "end": round(
                    float(segment.get("end", call["audio_duration_sec"])), 3
                ),
                "role": "unknown",
                "text": str(segment.get("text", "")).strip(),
            }
            for segment in segments
            if str(segment.get("text", "")).strip()
        ]
        added.append(label)

    if not added:
        raise ValueError("No completed OpenRouter results were found")
    call["candidates"] = candidates
    model_names = [
        str(name)
        for name in manifest.get("model_names", [])
        if not str(name).startswith("OpenRouter ")
    ]
    manifest["model_names"] = model_names + added
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(manifest_path)
    return {
        "call_id": call_id,
        "source_id": expected_source_id,
        "added_models": added,
        "model_count": len(added),
        "private": True,
    }


def _token_agreement(left: list[str], right: list[str]) -> float:
    return SequenceMatcher(None, left, right, autojunk=False).ratio()


def _ngram_repeat_ratio(tokens: list[str], size: int = 4) -> float:
    if len(tokens) < size:
        return 0.0
    ngrams = [tuple(tokens[index : index + size]) for index in range(len(tokens) - size + 1)]
    return 1.0 - len(set(ngrams)) / len(ngrams)


def analyze_results(
    *,
    results_dir: str | Path,
    packet_dir: str | Path,
    call_id: str,
    output_path: str | Path | None = None,
) -> dict:
    results_root = Path(results_dir).resolve()
    manifest = json.loads(
        (Path(packet_dir).resolve() / "tasks.json").read_text(encoding="utf-8")
    )
    call = next(
        (item for item in manifest.get("calls", []) if item.get("call_id") == call_id),
        None,
    )
    if call is None:
        raise ValueError(f"Unknown review call: {call_id}")

    local_candidates = {
        name: normalized_words(
            " ".join(str(segment.get("text", "")) for segment in segments)
        )
        for name, segments in call.get("candidates", {}).items()
        if not name.startswith("OpenRouter ")
    }
    providers: list[dict] = []
    for result_path in sorted(results_root.glob("*.json")):
        if result_path.name == "summary.json":
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("summary", {}).get("status") != "completed":
            continue
        text = " ".join(
            str(segment.get("text", ""))
            for segment in result.get("transcript", {}).get("segments", [])
        )
        tokens = normalized_words(text)
        providers.append(
            {
                "model": str(result["model"]),
                "tokens": tokens,
                "word_count": len(tokens),
                "character_count": len(text.strip()),
                "fourgram_repeat_ratio": _ngram_repeat_ratio(tokens),
                "cost": result.get("summary", {}).get("cost"),
                "real_time_factor": result.get("summary", {}).get("real_time_factor"),
            }
        )
    if not providers:
        raise ValueError("No completed OpenRouter results were found")

    typical_word_count = float(median(row["word_count"] for row in providers))
    report_rows: list[dict] = []
    for row in providers:
        peer_scores = [
            _token_agreement(row["tokens"], other["tokens"])
            for other in providers
            if other["model"] != row["model"]
        ]
        local_scores = [
            _token_agreement(row["tokens"], tokens)
            for tokens in local_candidates.values()
            if tokens
        ]
        findings: list[str] = []
        coverage = row["word_count"] / max(typical_word_count, 1.0)
        if coverage < 0.45:
            findings.append("TRANSCRIPT_UNDERRUN")
        if coverage > 1.8:
            findings.append("TRANSCRIPT_OVERRUN")
        if row["fourgram_repeat_ratio"] > 0.2:
            findings.append("REPETITION_RISK")
        peer_agreement = median(peer_scores) if peer_scores else 0.0
        local_agreement = median(local_scores) if local_scores else 0.0
        proxy_score = 0.35 * peer_agreement + 0.65 * local_agreement
        report_rows.append(
            {
                "model": row["model"],
                "word_count": row["word_count"],
                "coverage_vs_provider_median": round(coverage, 4),
                "fourgram_repeat_ratio": round(row["fourgram_repeat_ratio"], 4),
                "median_peer_agreement": round(peer_agreement, 4),
                "median_local_agreement": round(local_agreement, 4),
                "consensus_proxy_score": round(proxy_score, 4),
                "findings": findings,
                "eligible_for_listening": not findings,
                "cost": row["cost"],
                "real_time_factor": row["real_time_factor"],
            }
        )

    report_rows.sort(
        key=lambda row: (
            not row["eligible_for_listening"],
            -row["consensus_proxy_score"],
        )
    )
    report = {
        "schema_version": 1,
        "call_id": call_id,
        "source_id": call.get("source_id"),
        "provider_model_count": len(report_rows),
        "local_candidate_names": sorted(local_candidates),
        "provider_median_word_count": typical_word_count,
        "models": report_rows,
        "accuracy_status": "consensus_proxy_only_requires_human_gold",
        "ranking_note": (
            "The score measures agreement with peers and existing local outputs; "
            "it is not WER or proof of correctness."
        ),
    }
    if output_path is not None:
        destination = Path(output_path).resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return report
