from __future__ import annotations

import hashlib
import http.client
import json
import random
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Sequence
from xml.sax.saxutils import escape

import certifi
import numpy as np

from .audio import load_pcm16_mono, resample_swr
from .elevenlabs_tts_training import (
    TARGET_SAMPLE_RATE,
    _sha256_file,
    _write_wav,
    mix_dialogue,
    validate_authored_dialogues,
)
from .role_audit import AZURE_OPENAI_API_VERSION


# Synthetic Azerbaijani call-center dialogues authored by an Azure OpenAI
# deployment and voiced by Azure Speech TTS. Both are billed to Azure credits.
NATIVE_AZ_VOICES = ("az-AZ-BanuNeural", "az-AZ-BabekNeural")
DEFAULT_DOMAINS = (
    "mobile operator: tariff change, balance, internet package, roaming, SIM block",
    "bank: card block, loan payment date, transfer problem, account statement",
    "electronics retail: order status, installment plan, warranty repair, delivery address",
    "insurance: car policy renewal, claim status, payment amount",
    "utilities: gas or electricity bill, meter reading, debt amount, outage",
    "courier delivery: tracking number, delivery time, wrong address",
    "internet provider: slow connection, router restart, technician visit date",
    "clinic: appointment booking, doctor name, test results date",
    "ASAN service / e-government: ID card renewal, queue number, document list, FIN code",
    "taxi and ride hailing: pickup address, driver plate number, fare, lost item",
    "airline: ticket change, flight number, baggage allowance, refund amount",
    "hotel and tourism: booking dates, room count, guest names, Qəbələ or Şəki trip",
    "pharmacy: medicine availability, price, prescription number, delivery",
    "university and school: tuition payment, exam date, student ID, schedule",
    "real estate: apartment viewing, price in manat, metro station, floor number",
    "car service and insurance: plate number, VIN digits, repair cost, appointment",
    "online shopping marketplace: return request, tracking code, refund to card",
    "debt collection and loans: overdue amount, installment schedule, contract number",
    "emergency-style utility call: water leak, gas smell, address and entrance number",
    "mobile banking app support: OTP code not received, card limit, transfer to IBAN digits",
)
RETRYABLE_HTTP_STATUS_CODES = {429, 500, 502, 503, 504}
AZURE_TLS_CONTEXT = ssl.create_default_context(cafile=certifi.where())


def _post_json(
    url: str, *, headers: dict, body: bytes, timeout_sec: float, max_attempts: int = 5
) -> bytes:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    for attempt in range(1, max_attempts + 1):
        try:
            with urllib.request.urlopen(
                request, timeout=timeout_sec, context=AZURE_TLS_CONTEXT
            ) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:500]
            if error.code in RETRYABLE_HTTP_STATUS_CODES and attempt < max_attempts:
                time.sleep(2.0 * attempt)
                continue
            raise RuntimeError(f"Azure HTTP {error.code}: {detail}") from error
        except (urllib.error.URLError, TimeoutError, http.client.IncompleteRead, ConnectionError):
            if attempt < max_attempts:
                time.sleep(2.0 * attempt)
                continue
            raise
    raise RuntimeError("Azure request exhausted without a response")


def author_dialogues(
    *,
    endpoint: str,
    api_key: str,
    deployment: str,
    count: int,
    seed: int = 0,
    domains: Sequence[str] = DEFAULT_DOMAINS,
    validation_every: int = 10,
    batch_size: int = 5,
    timeout_sec: float = 180.0,
) -> dict:
    """Ask an Azure OpenAI deployment to write varied, number-heavy call dialogues."""
    if count < 2:
        raise ValueError("At least two dialogues are required")
    rng = random.Random(seed)
    turn_schema = {
        "type": "object",
        "properties": {
            "role": {"type": "string", "enum": ["operator", "customer"]},
            "text": {"type": "string"},
        },
        "required": ["role", "text"],
        "additionalProperties": False,
    }
    schema = {
        "type": "object",
        "properties": {
            "dialogues": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "turns": {"type": "array", "items": turn_schema},
                    },
                    "required": ["turns"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["dialogues"],
        "additionalProperties": False,
    }
    url = (
        f"{endpoint.rstrip('/')}/openai/deployments/{deployment}/chat/completions"
        f"?api-version={AZURE_OPENAI_API_VERSION}"
    )
    dialogues: list[dict] = []
    while len(dialogues) < count:
        domain = rng.choice(list(domains))
        wanted = min(batch_size, count - len(dialogues))
        style = rng.choice(
            [
                "polite and formal",
                "the customer is in a hurry and interrupts",
                "the customer is older and repeats numbers slowly",
                "casual Baku colloquial speech with Russian loanwords",
                "the customer mixes Russian words and phrases into Azerbaijani",
                "a regional speaker (Gəncə, Lənkəran, Naxçıvan, Şəki) with dialect words",
                "very short back-and-forth turns with many confirmations",
                "the operator spells a name letter by letter and confirms",
                "a young customer using informal slang and English tech words",
                "the line is bad and both sides ask each other to repeat",
                "the customer is annoyed about a repeated problem",
                "the operator dictates numbers and the customer repeats them back",
            ]
        )
        payload = {
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You write realistic spoken Azerbaijani (North Azerbaijani, Latin "
                        "script) call-center phone conversations for speech-recognition "
                        "training. Write exactly how people speak on the phone: fillers "
                        "(hə, yox, bəli, aha, alo, bir dəqiqə), short replies, repetitions, "
                        "self-corrections. Include many spoken numbers written as words the "
                        "way they are pronounced (phone numbers, card digits, amounts in "
                        "manat and qəpik, dates, times, order or contract numbers), plus "
                        "Azerbaijani personal names, streets and districts. Never use "
                        "digits; spell every number in Azerbaijani words. Each dialogue has "
                        "4 to 8 turns, alternating naturally, starting with the operator. "
                        "Each turn is at most 220 characters."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Write {wanted} different dialogues. Domain: {domain}. "
                        f"Style: {style}. Variation seed: {rng.randrange(10**9)}."
                    ),
                },
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "azcall_dialogues",
                    "strict": True,
                    "schema": schema,
                },
            },
        }
        raw = _post_json(
            url,
            headers={"api-key": api_key, "Content-Type": "application/json"},
            body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            timeout_sec=timeout_sec,
        )
        content = json.loads(raw)["choices"][0]["message"]["content"]
        for item in json.loads(content).get("dialogues", []):
            turns = [
                {"role": turn["role"], "text": " ".join(turn["text"].split())[:280]}
                for turn in item.get("turns", [])
                if turn.get("text", "").strip()
            ][:8]
            if len(turns) < 2 or len(dialogues) >= count:
                continue
            index = len(dialogues)
            dialogues.append(
                {
                    "dialogue_id": f"azsyn-{seed}-{index:05d}",
                    "split": "validation" if index % validation_every == 0 else "train",
                    "domain": domain,
                    "style": style,
                    "turns": turns,
                }
            )
        print(json.dumps({"authored": len(dialogues), "target": count}), flush=True)
    payload = {"schema_version": 1, "author_model": f"azure/{deployment}", "dialogues": dialogues}
    validate_authored_dialogues(payload)
    return payload


def list_azerbaijani_voices(*, region: str, api_key: str) -> list[str]:
    cache = Path.home() / ".cache" / "azcall" / f"azure-voices-{region}.json"
    if cache.is_file() and time.time() - cache.stat().st_mtime < 7 * 86400:
        voices = json.loads(cache.read_text(encoding="utf-8"))
    else:
        voices = None
        for attempt in range(1, 6):
            request = urllib.request.Request(
                f"https://{region}.tts.speech.microsoft.com/cognitiveservices/voices/list",
                headers={"Ocp-Apim-Subscription-Key": api_key},
            )
            try:
                with urllib.request.urlopen(request, timeout=60, context=AZURE_TLS_CONTEXT) as response:
                    voices = json.loads(response.read().decode("utf-8"))
                break
            except (urllib.error.URLError, TimeoutError, http.client.IncompleteRead, ConnectionError):
                if attempt == 5:
                    raise
                time.sleep(3.0 * attempt)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(voices), encoding="utf-8")
    native = [voice["ShortName"] for voice in voices if voice["Locale"] == "az-AZ"]
    multilingual = [
        voice["ShortName"]
        for voice in voices
        if "az-AZ" in (voice.get("SecondaryLocaleList") or [])
        # HD/Dragon voices are billed at a higher rate; standard neural voices suffice.
        and ":" not in voice["ShortName"]
    ]
    return sorted(set(native)) + sorted(set(multilingual) - set(native))


def _ssml(*, voice: str, text: str, rate: int, pitch: int) -> str:
    body = (
        f'<prosody rate="{rate:+d}%" pitch="{pitch:+d}%">{escape(text)}</prosody>'
    )
    if not voice.startswith("az-AZ-"):
        body = f'<lang xml:lang="az-AZ">{body}</lang>'
    return (
        '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" '
        'xml:lang="az-AZ">'
        f'<voice name="{escape(voice)}">{body}</voice></speak>'
    )


def _load_or_synthesize(
    *,
    cache_dir: Path,
    region: str,
    api_key: str,
    voice: str,
    text: str,
    rate: int,
    pitch: int,
) -> np.ndarray:
    digest = hashlib.sha256(
        f"azcall-azure-tts-v1\0{voice}\0{rate}\0{pitch}\0{text}".encode("utf-8")
    ).hexdigest()
    audio_path = cache_dir / f"{digest}.wav"
    if not audio_path.is_file():
        audio = _post_json(
            f"https://{region}.tts.speech.microsoft.com/cognitiveservices/v1",
            headers={
                "Ocp-Apim-Subscription-Key": api_key,
                "Content-Type": "application/ssml+xml",
                "X-Microsoft-OutputFormat": "riff-16khz-16bit-mono-pcm",
                "User-Agent": "AzCall/0.6",
            },
            body=_ssml(voice=voice, text=text, rate=rate, pitch=pitch).encode("utf-8"),
            timeout_sec=120,
        )
        if len(audio) < 2000:
            raise RuntimeError(f"Azure TTS returned no audio for voice {voice}")
        cache_dir.mkdir(parents=True, exist_ok=True)
        audio_path.write_bytes(audio)
    pcm16, sample_rate = load_pcm16_mono(audio_path)
    rendered = resample_swr(pcm16.astype(np.float32), sample_rate, TARGET_SAMPLE_RATE)
    return np.asarray(rendered, dtype=np.float32)


def build_azure_tts_source_manifest(
    *,
    dialogues_path: str | Path,
    output_dir: str | Path,
    region: str,
    api_key: str,
    voices: Sequence[str],
    seed: int = 0,
    native_share: float = 0.35,
) -> dict:
    if not api_key.strip():
        raise ValueError("Azure Speech key is required")
    native = [voice for voice in voices if voice.startswith("az-AZ-")]
    multilingual = [voice for voice in voices if not voice.startswith("az-AZ-")]
    if not native and not multilingual:
        raise ValueError("At least one Azerbaijani-capable voice is required")
    dialogues_file = Path(dialogues_path).resolve()
    dialogues = validate_authored_dialogues(
        json.loads(dialogues_file.read_text(encoding="utf-8"))
    )
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "api-cache"
    rng = random.Random(seed)

    def pick_voice(exclude: str | None = None) -> str:
        pool = native if native and (not multilingual or rng.random() < native_share) else multilingual
        choices = [voice for voice in pool if voice != exclude] or pool
        return rng.choice(choices)

    rows: list[dict] = []
    provenance_dialogues: list[dict] = []
    total_characters = 0
    for dialogue in dialogues:
        operator_voice = pick_voice()
        customer_voice = pick_voice(exclude=operator_voice)
        prosody = {
            "operator": (rng.randint(-8, 12), rng.randint(-6, 6)),
            "customer": (rng.randint(-15, 15), rng.randint(-10, 10)),
            "system": (0, 0),
        }
        rendered_turns: list[dict] = []
        for turn_index, turn in enumerate(dialogue["turns"]):
            voice = operator_voice if turn["role"] != "customer" else customer_voice
            rate, pitch = prosody[turn["role"]]
            samples = _load_or_synthesize(
                cache_dir=cache,
                region=region,
                api_key=api_key,
                voice=voice,
                text=turn["text"],
                rate=rate,
                pitch=pitch,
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
                    "label_origin": "authored_synthetic_azure_tts",
                    "voice": voice,
                    "split": dialogue["split"],
                    "gold_used": False,
                }
            )
            rendered_turns.append({**turn, "samples": samples, "voice_id": voice})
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
                "label_origin": "authored_synthetic_azure_tts_conversation",
                "split": dialogue["split"],
                "gold_used": False,
            }
        )
        provenance_dialogues.append(
            {
                "dialogue_id": dialogue["dialogue_id"],
                "split": dialogue["split"],
                "operator_voice": operator_voice,
                "customer_voice": customer_voice,
                "timeline": timeline,
            }
        )
        print(
            json.dumps({"dialogue_id": dialogue["dialogue_id"], "turns": len(rendered_turns)}),
            flush=True,
        )
    (output / "source-manifest.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    provenance = {
        "schema_version": 1,
        "strategy": "authored_azerbaijani_call_center_azure_tts_v1",
        "dialogues_file": str(dialogues_file),
        "dialogue_count": len(dialogues),
        "source_record_count": len(rows),
        "generated_character_count": total_characters,
        "voices": sorted({row["voice"] for row in rows if "voice" in row}),
        "dialogues": provenance_dialogues,
        "gold_used": False,
        "production_eligible": True,
        "license_status": "Azure Speech TTS output generated on the owner's subscription",
        "accuracy_claim": None,
    }
    (output / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return provenance
