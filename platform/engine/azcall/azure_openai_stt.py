from __future__ import annotations

import json
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path

import certifi

from .audio import AudioInspector
from .elevenlabs_stt import encode_multipart
from .stt_benchmark import file_source_id, packet_audio


# Azure AI Foundry (Azure OpenAI) transcription. Usage is billed to the Azure
# subscription, so it draws down Azure credits instead of a per-provider card.
AZURE_OPENAI_API_VERSION = "2025-04-01-preview"
AZURE_TLS_CONTEXT = ssl.create_default_context(cafile=certifi.where())
RETRYABLE_HTTP_STATUS_CODES = {429, 500, 502, 503, 504}
DIARIZE_MODELS = {"gpt-4o-transcribe-diarize"}


def transcribe(
    *,
    audio_path: str | Path,
    endpoint: str,
    api_key: str,
    deployment: str = "gpt-4o-transcribe",
    language: str = "az",
    prompt: str | None = None,
    timeout_sec: float = 300.0,
    max_attempts: int = 4,
    retry_delay_sec: float = 2.0,
) -> tuple[dict, float]:
    if timeout_sec <= 0 or max_attempts <= 0 or retry_delay_sec < 0:
        raise ValueError("Azure OpenAI request settings are invalid")
    diarize = deployment in DIARIZE_MODELS
    fields: dict[str, str | list[str]] = {
        "model": deployment,
        "language": language,
        "response_format": "diarized_json" if diarize else "json",
        "temperature": "0",
    }
    if diarize:
        fields["chunking_strategy"] = "auto"
    elif prompt:
        # The diarizing model does not accept a prompt.
        fields["prompt"] = prompt
    body, content_type = encode_multipart(fields=fields, audio_path=audio_path)
    url = (
        f"{endpoint.rstrip('/')}/openai/deployments/{deployment}"
        f"/audio/transcriptions?api-version={AZURE_OPENAI_API_VERSION}"
    )
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "api-key": api_key,
            "Content-Type": content_type,
            "Accept": "application/json",
            "User-Agent": "AzCall/0.6",
        },
        method="POST",
    )
    started = time.monotonic()
    result = None
    for attempt in range(1, max_attempts + 1):
        try:
            with urllib.request.urlopen(
                request, timeout=timeout_sec, context=AZURE_TLS_CONTEXT
            ) as response:
                result = json.loads(response.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:2000]
            if error.code in RETRYABLE_HTTP_STATUS_CODES and attempt < max_attempts:
                if retry_delay_sec:
                    time.sleep(retry_delay_sec * attempt)
                continue
            safe_detail = detail.replace(api_key, "[redacted]")
            raise RuntimeError(f"Azure OpenAI HTTP {error.code}: {safe_detail}") from error
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt < max_attempts:
                if retry_delay_sec:
                    time.sleep(retry_delay_sec * attempt)
                continue
            reason = getattr(error, "reason", error)
            raise RuntimeError(f"Azure OpenAI request failed: {reason}") from error
    if result is None:
        raise RuntimeError("Azure OpenAI request exhausted without a response")
    elapsed = time.monotonic() - started
    if not isinstance(result.get("text"), str):
        raise ValueError("Azure OpenAI response has no transcript text")
    return result, elapsed


def normalize_response(
    *,
    response: dict,
    audio_path: str | Path,
    elapsed_sec: float,
    deployment: str = "gpt-4o-transcribe",
) -> dict:
    audio = Path(audio_path).resolve()
    profile = AudioInspector().inspect(audio)
    duration = float(profile.duration_sec)
    raw_segments = response.get("segments")
    diarized = isinstance(raw_segments, list) and bool(raw_segments)

    segments: list[dict] = []
    if diarized:
        for raw in raw_segments:
            text = str(raw.get("text") or "").strip()
            if not text or raw.get("start") is None or raw.get("end") is None:
                continue
            start = round(float(raw["start"]), 3)
            end = round(max(float(raw["end"]), start + 0.01), 3)
            segments.append(
                {
                    "start": start,
                    "end": end,
                    "text": text,
                    "speaker": str(raw.get("speaker") or "unknown"),
                    # Speaker letters are not business roles; role assignment
                    # stays with AzCall's own role pipeline.
                    "role": "unknown",
                    "words": [],
                }
            )
    else:
        text = str(response.get("text") or "").strip()
        if text:
            segments.append(
                {
                    "start": 0.0,
                    "end": round(max(duration, 0.01), 3),
                    "text": text,
                    "speaker": "unknown",
                    "role": "unknown",
                    "words": [],
                }
            )

    usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
    return {
        "schema_version": 1,
        "benchmark_type": "speaker_aware_stt" if diarized else "text_stt",
        "source_id": file_source_id(audio),
        "provider": "azure-openai",
        "model": deployment,
        "model_family": "azure-openai-gpt-4o-transcribe",
        "audio": asdict(profile),
        "transcript": {
            "name": f"azure-openai-{deployment}",
            "model": deployment,
            "language": "az",
            "audio_duration_sec": duration,
            "speech_duration_sec": profile.vad_speech_sec,
            "elapsed_sec": round(float(elapsed_sec), 3),
            "real_time_factor": round(float(elapsed_sec) / max(duration, 1e-9), 4),
            "text": response.get("text", ""),
            "segments": segments,
        },
        "role_identity": {
            "source": "unverified",
            "verified": False,
            "provider_native_labels_returned": False,
        },
        "capabilities": {
            "word_timestamps_returned": False,
            "segment_timestamps_returned": diarized,
            "speaker_labels_returned": diarized,
            "native_roles_returned": False,
        },
        "usage": usage,
        "summary": {
            "status": "completed",
            "segment_count": len(segments),
            "word_count": sum(len(segment["text"].split()) for segment in segments),
            "speaker_ids": sorted({segment["speaker"] for segment in segments}),
            "elapsed_sec": round(float(elapsed_sec), 3),
            "real_time_factor": round(float(elapsed_sec) / max(duration, 1e-9), 4),
            "audio_tokens": (usage.get("input_token_details") or {}).get("audio_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "accuracy_status": "awaiting_human_reference",
        },
    }


def run(
    *,
    audio_path: str | Path,
    output_path: str | Path,
    endpoint: str,
    api_key: str,
    deployment: str = "gpt-4o-transcribe",
    language: str = "az",
    prompt: str | None = None,
    timeout_sec: float = 300.0,
) -> dict:
    response, elapsed = transcribe(
        audio_path=audio_path,
        endpoint=endpoint,
        api_key=api_key,
        deployment=deployment,
        language=language,
        prompt=prompt,
        timeout_sec=timeout_sec,
    )
    result = normalize_response(
        response=response,
        audio_path=audio_path,
        elapsed_sec=elapsed,
        deployment=deployment,
    )
    result["configuration"] = {"language": language, "prompt": prompt}
    destination = Path(output_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def run_packet(
    *,
    packet_dir: str | Path,
    output_dir: str | Path,
    endpoint: str,
    api_key: str,
    deployment: str = "gpt-4o-transcribe",
    language: str = "az",
    prompt: str | None = None,
    timeout_sec: float = 300.0,
    call_ids: set[str] | None = None,
) -> dict:
    tasks = packet_audio(packet_dir)
    if call_ids:
        tasks = [task for task in tasks if task["call_id"] in call_ids]
        missing = sorted(call_ids - {task["call_id"] for task in tasks})
        if missing:
            raise ValueError(f"Unknown packet call ids: {missing}")
    if not tasks:
        raise ValueError("No Azure OpenAI packet tasks were selected")

    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for index, task in enumerate(tasks, start=1):
        result_path = destination / f"{task['call_id']}.json"
        if result_path.is_file():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if (
                result.get("source_id") != task["source_id"]
                or result.get("model") != deployment
                or result.get("configuration", {}).get("prompt") != prompt
            ):
                raise ValueError(f"Cached result mismatch for {task['call_id']}")
        else:
            result = run(
                audio_path=task["audio_path"],
                output_path=result_path,
                endpoint=endpoint,
                api_key=api_key,
                deployment=deployment,
                language=language,
                prompt=prompt,
                timeout_sec=timeout_sec,
            )
        rows.append({"call_id": task["call_id"], **result["summary"]})
        print(
            f"[{index}/{len(tasks)}] Azure {deployment} {task['call_id']}: "
            f"segments={rows[-1]['segment_count']} rtf={rows[-1]['real_time_factor']}",
            flush=True,
        )

    summary = {
        "schema_version": 1,
        "provider": "azure-openai",
        "model": deployment,
        "configuration": {"language": language, "prompt": prompt},
        "call_count": len(rows),
        "word_count": sum(int(row["word_count"]) for row in rows),
        "audio_tokens": sum(int(row.get("audio_tokens") or 0) for row in rows),
        "output_tokens": sum(int(row.get("output_tokens") or 0) for row in rows),
        "calls": rows,
        "accuracy_status": "awaiting_human_reference",
    }
    (destination / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
