from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import os
import urllib.error
import urllib.request
import wave
from pathlib import Path

import numpy as np

from azcall.audio import load_pcm16_mono, resample_swr


TARGET_SAMPLE_RATE = 8000
SILENCE_SEC = 0.35
PARTIAL_OVERLAP_SEC = 1.75


def _text_rows(tsv: Path) -> list[dict]:
    rows: list[dict] = []
    used: set[str] = set()
    with tsv.open("r", encoding="utf-8", newline="") as stream:
        for raw in csv.reader(stream, delimiter="\t"):
            if len(raw) < 7:
                continue
            text = raw[2].strip()
            normalized = raw[3].strip()
            if not 45 <= len(text) <= 115 or normalized in used:
                continue
            used.add(normalized)
            rows.append({"text": text, "normalized": normalized, "source": raw[1]})
    rows.sort(
        key=lambda row: hashlib.sha256(
            f"azcall-elevenlabs-packet-v1:{row['source']}".encode()
        ).hexdigest()
    )
    return rows


def _request_speech(
    *, api_key: str, voice_id: str, text: str, model_id: str, seed: int
) -> dict:
    url = (
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/with-timestamps"
        "?output_format=mp3_22050_32"
    )
    body = json.dumps(
        {
            "text": text,
            "model_id": model_id,
            "language_code": "az",
            "seed": seed,
            "apply_text_normalization": "auto",
        },
        ensure_ascii=False,
    ).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(
            f"ElevenLabs TTS failed with HTTP {error.code}: {detail}"
        ) from error


def _word_alignment(alignment: dict) -> list[dict]:
    characters = alignment.get("characters", [])
    starts = alignment.get("character_start_times_seconds", [])
    ends = alignment.get("character_end_times_seconds", [])
    if not characters or not (len(characters) == len(starts) == len(ends)):
        raise ValueError("ElevenLabs response has no usable character alignment")
    words: list[dict] = []
    current: list[str] = []
    current_start = 0.0
    current_end = 0.0
    for character, start, end in zip(characters, starts, ends):
        if str(character).isspace():
            if current:
                words.append(
                    {
                        "text": "".join(current),
                        "start": float(current_start),
                        "end": float(current_end),
                    }
                )
                current = []
            continue
        if not current:
            current_start = float(start)
        current.append(str(character))
        current_end = float(end)
    if current:
        words.append(
            {
                "text": "".join(current),
                "start": float(current_start),
                "end": float(current_end),
            }
        )
    return words


def _load_or_generate(
    *,
    cache_dir: Path,
    api_key: str,
    voice_id: str,
    text: str,
    model_id: str,
) -> tuple[np.ndarray, list[dict], dict]:
    digest = hashlib.sha256(
        f"v1\0{voice_id}\0{model_id}\0{text}".encode("utf-8")
    ).hexdigest()
    audio_path = cache_dir / f"{digest}.mp3"
    metadata_path = cache_dir / f"{digest}.json"
    if audio_path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        seed = int(digest[:8], 16)
        response = _request_speech(
            api_key=api_key,
            voice_id=voice_id,
            text=text,
            model_id=model_id,
            seed=seed,
        )
        alignment = response.get("alignment") or response.get("normalized_alignment")
        metadata = {
            "schema_version": 1,
            "voice_id": voice_id,
            "model_id": model_id,
            "text": text,
            "seed": seed,
            "alignment": alignment,
        }
        cache_dir.mkdir(parents=True, exist_ok=True)
        audio_path.write_bytes(base64.b64decode(response["audio_base64"]))
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    pcm16, sample_rate = load_pcm16_mono(audio_path)
    samples = resample_swr(
        pcm16.astype(np.float32), sample_rate, TARGET_SAMPLE_RATE
    )
    return samples, _word_alignment(metadata["alignment"]), metadata


def _normalize(samples: np.ndarray, target_rms: float = 3200.0) -> np.ndarray:
    rms = float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0
    return samples if rms <= 1e-6 else samples * (target_rms / rms)


def _write_wav(path: Path, samples: np.ndarray) -> float:
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak > 32760:
        samples = samples * (32760 / peak)
    pcm16 = np.clip(np.rint(samples), -32768, 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(TARGET_SAMPLE_RATE)
        output.writeframes(pcm16.tobytes())
    return pcm16.size / TARGET_SAMPLE_RATE


def _source_id(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def _render(turns: list[dict]) -> tuple[np.ndarray, list[dict]]:
    starts = [0.0]
    first_end = turns[0]["samples"].size / TARGET_SAMPLE_RATE
    starts.append(max(0.0, first_end - PARTIAL_OVERLAP_SEC))
    second_end = starts[1] + turns[1]["samples"].size / TARGET_SAMPLE_RATE
    starts.append(second_end + SILENCE_SEC)
    third_end = starts[2] + turns[2]["samples"].size / TARGET_SAMPLE_RATE
    starts.append(max(starts[2], third_end - PARTIAL_OVERLAP_SEC))
    duration = max(
        start + turn["samples"].size / TARGET_SAMPLE_RATE
        for start, turn in zip(starts, turns)
    )
    mixed = np.zeros(round(duration * TARGET_SAMPLE_RATE), dtype=np.float32)
    words: list[dict] = []
    for turn_index, (start, turn) in enumerate(zip(starts, turns)):
        samples = _normalize(turn["samples"])
        left = round(start * TARGET_SAMPLE_RATE)
        mixed[left : left + samples.size] += samples * 0.62
        for word in turn["words"]:
            words.append(
                {
                    "start": round(start + float(word["start"]), 3),
                    "end": round(start + float(word["end"]), 3),
                    "role": turn["role"],
                    "text": word["text"],
                    "turn_index": turn_index,
                    "overlap": False,
                    "unintelligible": False,
                }
            )
    for word_index, word in enumerate(words):
        word["overlap"] = any(
            other_index != word_index
            and other["role"] != word["role"]
            and min(float(word["end"]), float(other["end"]))
            > max(float(word["start"]), float(other["start"]))
            for other_index, other in enumerate(words)
        )
    words.sort(key=lambda word: (float(word["start"]), str(word["role"])))
    return mixed, words


def build(
    *,
    tsv: Path,
    output: Path,
    call_count: int,
    start_index: int,
    operator_voice: str,
    customer_voice: str,
    model_id: str,
    api_key: str,
) -> dict:
    rows = _text_rows(tsv)
    offset = start_index * 4
    selected = rows[offset : offset + call_count * 4]
    if len(selected) != call_count * 4:
        raise ValueError("Not enough unique Azerbaijani source texts")
    cache_dir = output / "sources"
    calls: list[dict] = []
    for call_index in range(call_count):
        call_rows = selected[call_index * 4 : call_index * 4 + 4]
        turns: list[dict] = []
        for turn_index, row in enumerate(call_rows):
            role = "operator" if turn_index % 2 == 0 else "customer"
            voice_id = operator_voice if role == "operator" else customer_voice
            samples, words, _ = _load_or_generate(
                cache_dir=cache_dir,
                api_key=api_key,
                voice_id=voice_id,
                text=row["text"],
                model_id=model_id,
            )
            turns.append(
                {
                    "role": role,
                    "voice_id": voice_id,
                    "samples": samples,
                    "words": words,
                    "source": row["source"],
                }
            )
        mixed, segments = _render(turns)
        call_id = f"conversation_{call_index + 1:02d}"
        audio_relative = Path("audio") / f"{call_id}.wav"
        duration = _write_wav(output / audio_relative, mixed)
        source_id = _source_id(output / audio_relative)
        gold_relative = Path("gold") / f"{call_id}.json"
        gold_path = output / gold_relative
        gold_path.parent.mkdir(parents=True, exist_ok=True)
        gold_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "source_id": source_id,
                    "annotator": "deterministic-elevenlabs-character-alignment",
                    "segments": segments,
                    "source": {
                        "text_dataset": "google/fleurs",
                        "configuration": "az_az",
                        "text_license": "CC-BY-4.0",
                        "audio_generator": "ElevenLabs",
                        "model_id": model_id,
                        "synthetic_condition": "partial_overlap_interruptions",
                        "original_text_files": [row["source"] for row in call_rows],
                    },
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        calls.append(
            {
                "call_id": call_id,
                "source_id": source_id,
                "audio_file": audio_relative.as_posix(),
                "audio_duration_sec": round(duration, 3),
                "gold_file": gold_relative.as_posix(),
                "condition": "partial_overlap_interruptions",
            }
        )
        print(json.dumps(calls[-1], ensure_ascii=False), flush=True)
    manifest = {
        "schema_version": 1,
        "benchmark_type": "synthetic_two_speaker_azerbaijani_tts",
        "private": True,
        "text_dataset": "google/fleurs",
        "configuration": "az_az",
        "split": "test_text_only",
        "layout": "partial_overlap",
        "start_index": start_index,
        "audio_transform": "eleven_v3_to_8khz_mono_pcm16",
        "call_count": len(calls),
        "calls": calls,
    }
    (output / "tasks.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tsv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--call-count", type=int, default=4)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--operator-voice", required=True)
    parser.add_argument("--customer-voice", required=True)
    parser.add_argument("--model-id", default="eleven_v3")
    args = parser.parse_args()
    api_key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ELEVENLABS_API_KEY is required")
    manifest = build(
        tsv=args.tsv.resolve(),
        output=args.output.resolve(),
        call_count=args.call_count,
        start_index=args.start_index,
        operator_voice=args.operator_voice,
        customer_voice=args.customer_voice,
        model_id=args.model_id,
        api_key=api_key,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
