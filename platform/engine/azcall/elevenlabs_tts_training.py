from __future__ import annotations

import base64
import hashlib
import json
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Sequence

import numpy as np

from .audio import load_pcm16_mono, resample_swr


TARGET_SAMPLE_RATE = 16000
ROLE_NAMES = {"operator", "customer", "system"}


def _clean_text(value: object) -> str:
    return " ".join(str(value or "").strip().split())


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_authored_dialogues(payload: object) -> list[dict]:
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Authored dialogue file must use schema_version=1")
    raw_dialogues = payload.get("dialogues")
    if not isinstance(raw_dialogues, list) or len(raw_dialogues) < 2:
        raise ValueError("At least two authored dialogues are required")
    dialogues: list[dict] = []
    ids: set[str] = set()
    splits: set[str] = set()
    for index, raw in enumerate(raw_dialogues):
        if not isinstance(raw, dict):
            raise ValueError(f"Dialogue {index + 1} must be an object")
        dialogue_id = _clean_text(raw.get("dialogue_id"))
        split = _clean_text(raw.get("split")).casefold()
        turns = raw.get("turns")
        if not dialogue_id or dialogue_id in ids:
            raise ValueError(f"Dialogue {index + 1} has an invalid or duplicate id")
        if split not in {"train", "validation"}:
            raise ValueError(f"Dialogue {dialogue_id} has an invalid split")
        if not isinstance(turns, list) or not 2 <= len(turns) <= 8:
            raise ValueError(f"Dialogue {dialogue_id} requires 2-8 turns")
        normalized_turns: list[dict] = []
        for turn_index, turn in enumerate(turns):
            if not isinstance(turn, dict):
                raise ValueError(f"Dialogue {dialogue_id} turn {turn_index + 1} is invalid")
            role = _clean_text(turn.get("role")).casefold()
            text = _clean_text(turn.get("text"))
            if role not in ROLE_NAMES or not text:
                raise ValueError(f"Dialogue {dialogue_id} turn {turn_index + 1} is incomplete")
            if len(text) > 280:
                raise ValueError(f"Dialogue {dialogue_id} turn {turn_index + 1} is too long")
            normalized_turns.append({"role": role, "text": text})
        ids.add(dialogue_id)
        splits.add(split)
        dialogues.append(
            {"dialogue_id": dialogue_id, "split": split, "turns": normalized_turns}
        )
    if splits != {"train", "validation"}:
        raise ValueError("Authored dialogues must contain train and validation splits")
    return dialogues


def _request_speech(
    *, api_key: str, voice_id: str, text: str, model_id: str, seed: int
) -> dict:
    url = (
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/with-timestamps"
        "?output_format=mp3_22050_32"
    )
    request = urllib.request.Request(
        url,
        data=json.dumps(
            {
                "text": text,
                "model_id": model_id,
                "language_code": "az",
                "seed": seed,
                "apply_text_normalization": "auto",
            },
            ensure_ascii=False,
        ).encode("utf-8"),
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


def _write_wav(path: Path, samples: np.ndarray) -> None:
    signal = np.asarray(samples, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(signal), initial=0.0))
    if peak > 32760:
        signal *= 32760 / peak
    pcm16 = np.clip(np.rint(signal), -32768, 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(TARGET_SAMPLE_RATE)
        output.writeframes(pcm16.tobytes())


def _load_or_generate(
    *,
    cache_dir: Path,
    api_key: str,
    voice_id: str,
    text: str,
    model_id: str,
) -> tuple[np.ndarray, dict]:
    digest = hashlib.sha256(
        f"azcall-elevenlabs-domain-v1\0{voice_id}\0{model_id}\0{text}".encode("utf-8")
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
        alignment = response.get("normalized_alignment") or response.get("alignment")
        if not isinstance(alignment, dict):
            raise RuntimeError("ElevenLabs returned no alignment")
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
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    pcm16, sample_rate = load_pcm16_mono(audio_path)
    rendered = resample_swr(pcm16.astype(np.float32), sample_rate, TARGET_SAMPLE_RATE)
    return np.asarray(rendered, dtype=np.float32), metadata


def mix_dialogue(
    turns: Sequence[dict],
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    overlap_every: int = 3,
) -> tuple[np.ndarray, list[dict]]:
    if not turns:
        raise ValueError("Dialogue turns cannot be empty")
    starts: list[float] = []
    cursor = 0.18
    for index, turn in enumerate(turns):
        if index and overlap_every > 0 and index % overlap_every == 0:
            cursor = max(starts[-1] + 0.2, cursor - 0.42)
        starts.append(cursor)
        duration = np.asarray(turn["samples"]).size / sample_rate
        cursor += duration + (0.30 if index % 2 == 0 else 0.42)
    size = max(
        round((start + np.asarray(turn["samples"]).size / sample_rate) * sample_rate)
        for start, turn in zip(starts, turns)
    )
    mixed = np.zeros(size, dtype=np.float32)
    timeline: list[dict] = []
    gains = {"operator": 0.78, "customer": 0.68, "system": 0.72}
    for index, (start, turn) in enumerate(zip(starts, turns)):
        signal = np.asarray(turn["samples"], dtype=np.float32)
        left = round(start * sample_rate)
        mixed[left : left + signal.size] += signal * gains[str(turn["role"])]
        timeline.append(
            {
                "turn_index": index,
                "start": round(start, 3),
                "end": round(start + signal.size / sample_rate, 3),
                "role": turn["role"],
                "text": turn["text"],
                "voice_id": turn["voice_id"],
            }
        )
    peak = float(np.max(np.abs(mixed), initial=0.0))
    if peak > 31000:
        mixed *= 31000 / peak
    return mixed, timeline


def build_tts_source_manifest(
    *,
    dialogues_path: str | Path,
    output_dir: str | Path,
    api_key: str,
    operator_voices: Sequence[str],
    customer_voices: Sequence[str],
    model_id: str = "eleven_v3",
) -> dict:
    if not api_key.strip():
        raise ValueError("ElevenLabs API key is required")
    if not operator_voices or not customer_voices:
        raise ValueError("Operator and customer voices are required")
    dialogues_file = Path(dialogues_path).resolve()
    dialogues_payload = json.loads(dialogues_file.read_text(encoding="utf-8"))
    dialogues = validate_authored_dialogues(dialogues_payload)
    output = Path(output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "api-cache"
    source_audio = output / "source-audio"
    rows: list[dict] = []
    provenance_dialogues: list[dict] = []
    total_characters = 0
    for dialogue_index, dialogue in enumerate(dialogues):
        pair = (
            operator_voices[dialogue_index % len(operator_voices)],
            customer_voices[dialogue_index % len(customer_voices)],
        )
        rendered_turns: list[dict] = []
        for turn_index, turn in enumerate(dialogue["turns"]):
            voice_id = pair[0] if turn["role"] == "operator" else pair[1]
            samples, metadata = _load_or_generate(
                cache_dir=cache,
                api_key=api_key,
                voice_id=voice_id,
                text=turn["text"],
                model_id=model_id,
            )
            total_characters += len(turn["text"])
            example_id = f"{dialogue['dialogue_id']}-turn-{turn_index + 1:02d}"
            relative = Path("source-audio") / f"{example_id}.wav"
            _write_wav(output / relative, samples)
            rows.append(
                {
                    "schema_version": 1,
                    "example_id": example_id,
                    "source_group_id": dialogue["dialogue_id"],
                    "audio_path": relative.as_posix(),
                    "audio_sha256": _sha256_file(output / relative),
                    "text": turn["text"],
                    "label_origin": "authored_synthetic_elevenlabs_tts",
                    "split": dialogue["split"],
                    "gold_used": False,
                }
            )
            rendered_turns.append(
                {
                    **turn,
                    "samples": samples,
                    "voice_id": voice_id,
                    "alignment": metadata["alignment"],
                }
            )
        conversation, timeline = mix_dialogue(rendered_turns)
        conversation_id = f"{dialogue['dialogue_id']}-conversation"
        conversation_relative = Path("source-audio") / f"{conversation_id}.wav"
        _write_wav(output / conversation_relative, conversation)
        rows.append(
            {
                "schema_version": 1,
                "example_id": conversation_id,
                "source_group_id": dialogue["dialogue_id"],
                "audio_path": conversation_relative.as_posix(),
                "audio_sha256": _sha256_file(output / conversation_relative),
                "text": " ".join(turn["text"] for turn in rendered_turns),
                "label_origin": "authored_synthetic_elevenlabs_tts_conversation",
                "split": dialogue["split"],
                "gold_used": False,
            }
        )
        provenance_dialogues.append(
            {
                "dialogue_id": dialogue["dialogue_id"],
                "split": dialogue["split"],
                "operator_voice_id": pair[0],
                "customer_voice_id": pair[1],
                "timeline": timeline,
            }
        )
        print(
            json.dumps(
                {
                    "dialogue_id": dialogue["dialogue_id"],
                    "rendered_turn_count": len(rendered_turns),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    source_manifest = output / "source-manifest.jsonl"
    source_manifest.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    provenance = {
        "schema_version": 1,
        "strategy": "authored_azerbaijani_call_center_elevenlabs_tts_v1",
        "dialogues_file": str(dialogues_file),
        "model_id": model_id,
        "dialogue_count": len(dialogues),
        "source_record_count": len(rows),
        "generated_character_count": total_characters,
        "voice_ids": sorted(set(operator_voices) | set(customer_voices)),
        "dialogues": provenance_dialogues,
        "gold_used": False,
        "production_eligible": False,
        "license_status": "ElevenLabs account tier could not be verified; research-only pilot",
        "accuracy_claim": None,
    }
    (output / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return provenance
