from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher
from pathlib import Path

import requests

from azcall.audio import decode_audio
from azcall.chunked_stt import AudioChunk, write_audio_chunk
from azcall.evaluation import evaluation_words, prediction_tokens
from azcall.gold_quality import audit_saved_gold
from azcall.openrouter_audio_chat import (
    OPENROUTER_CHAT_URL,
    extract_response_text,
)
from azcall.openrouter_stt import load_env_value
from azcall.prediction_set_validation import read_source_verified_json
from azcall.rover import RoverToken, _align_to_anchor


PROMPT_VERSION = "atomic-audio-variant-selection-v1"
CONFIDENCE_LEVELS = ("low", "medium", "high")


def _tokens(result: dict) -> list[RoverToken]:
    return [RoverToken(word, word) for word in prediction_tokens(result)]


def _key(token: RoverToken | None) -> str | None:
    return None if token is None else token.normalized


def _surface_token(token: str) -> str:
    return token[4:] if token.startswith("num:") else token


def _candidate_family(name: str, directory: Path) -> str:
    value = f"{name} {directory.name}".lower()
    if "soniox" in value:
        return "soniox"
    if "scribe" in value or "elevenlabs" in value:
        return "elevenlabs"
    if "pichilti" in value:
        return "pichilti-local"
    if "production" in value:
        return "production-ensemble"
    if "gemini" in value or "audiojudge" in value:
        return "google-gemini"
    if "medoid" in value or "router" in value:
        return "deterministic-fusion"
    return name


def _variant_rows(
    values: list[tuple[tuple[str, ...], str, str]],
    *,
    primary: tuple[str, ...],
) -> list[dict]:
    support: dict[tuple[str, ...], list[tuple[str, str]]] = defaultdict(list)
    support[primary].append(("anchor", "google-gemini"))
    for value, name, family in values:
        support[value].append((name, family))
    ordered = [primary, *(value for value in support if value != primary)]
    return [
        {
            "index": index,
            "tokens": list(value),
            "text": " ".join(_surface_token(token) for token in value),
            "support_models": sorted({name for name, _family in support[value]}),
            "support_families": sorted(
                {family for _name, family in support[value]}
            ),
        }
        for index, value in enumerate(ordered)
    ]


def build_atomic_regions(
    anchor: list[RoverToken],
    candidates: list[tuple[str, str, list[RoverToken | None], dict[int, list[RoverToken]]]],
    *,
    context_words: int = 6,
) -> list[dict]:
    regions: list[dict] = []
    for position in range(len(anchor) + 1):
        gap_values = [
            (
                tuple(token.normalized for token in gaps.get(position, [])),
                name,
                family,
            )
            for name, family, _alignment, gaps in candidates
        ]
        gap_variants = _variant_rows(gap_values, primary=())
        if len(gap_variants) > 1:
            regions.append(
                {
                    "region_id": f"G{position:04d}",
                    "kind": "gap",
                    "position": position,
                    "reference_start": position,
                    "reference_end": position,
                    "context_before": " ".join(
                        token.normalized
                        for token in anchor[max(0, position - context_words) : position]
                    ),
                    "context_after": " ".join(
                        token.normalized
                        for token in anchor[position : position + context_words]
                    ),
                    "primary_variant_index": 0,
                    "variants": gap_variants,
                }
            )
        if position == len(anchor):
            continue
        slot_values = [
            (
                (() if alignment[position] is None else (alignment[position].normalized,)),
                name,
                family,
            )
            for name, family, alignment, _gaps in candidates
        ]
        primary = (anchor[position].normalized,)
        slot_variants = _variant_rows(slot_values, primary=primary)
        if len(slot_variants) > 1:
            regions.append(
                {
                    "region_id": f"S{position:04d}",
                    "kind": "slot",
                    "position": position,
                    "reference_start": position,
                    "reference_end": position + 1,
                    "context_before": " ".join(
                        token.normalized
                        for token in anchor[max(0, position - context_words) : position]
                    ),
                    "context_after": " ".join(
                        token.normalized
                        for token in anchor[
                            position + 1 : position + 1 + context_words
                        ]
                    ),
                    "primary_variant_index": 0,
                    "variants": slot_variants,
                }
            )
    return regions


def _timed_tokens(result: dict) -> list[dict]:
    rendered = []
    for segment in result.get("transcript", {}).get("segments", []) or []:
        words = [row for row in segment.get("words", []) or [] if isinstance(row, dict)]
        if words:
            for word in words:
                start = float(word.get("start", segment.get("start", 0.0)) or 0.0)
                end = float(word.get("end", segment.get("end", start)) or start)
                for token in evaluation_words(str(word.get("text", ""))):
                    rendered.append({"token": token, "start": start, "end": end})
            continue
        tokens = evaluation_words(str(segment.get("text", "")))
        if not tokens:
            continue
        start = float(segment.get("start", 0.0) or 0.0)
        end = float(segment.get("end", start) or start)
        width = max(0.001, end - start) / len(tokens)
        for index, token in enumerate(tokens):
            rendered.append(
                {
                    "token": token,
                    "start": start + index * width,
                    "end": start + (index + 1) * width,
                }
            )
    return rendered


def project_anchor_times(
    anchor: list[RoverToken], timing_result: dict, *, duration_sec: float
) -> list[tuple[float, float]]:
    timed = _timed_tokens(timing_result)
    if not timed:
        width = duration_sec / max(1, len(anchor))
        return [(index * width, (index + 1) * width) for index in range(len(anchor))]
    mapped: list[tuple[float, float] | None] = [None] * len(anchor)
    matcher = SequenceMatcher(
        None,
        [token.normalized for token in anchor],
        [row["token"] for row in timed],
        autojunk=False,
    )
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                row = timed[j1 + offset]
                mapped[i1 + offset] = (row["start"], row["end"])
        elif tag == "replace" and i2 > i1 and j2 > j1:
            start = timed[j1]["start"]
            end = timed[j2 - 1]["end"]
            width = max(0.001, end - start) / (i2 - i1)
            for offset in range(i2 - i1):
                mapped[i1 + offset] = (
                    start + offset * width,
                    start + (offset + 1) * width,
                )
    fallback_width = duration_sec / max(1, len(anchor))
    for index, value in enumerate(mapped):
        if value is not None:
            continue
        left = next((mapped[pos] for pos in range(index - 1, -1, -1) if mapped[pos]), None)
        right = next(
            (mapped[pos] for pos in range(index + 1, len(mapped)) if mapped[pos]),
            None,
        )
        if left and right:
            midpoint = (left[1] + right[0]) / 2
            mapped[index] = (max(0.0, midpoint - 0.08), min(duration_sec, midpoint + 0.08))
        elif left:
            mapped[index] = (left[1], min(duration_sec, left[1] + fallback_width))
        elif right:
            mapped[index] = (max(0.0, right[0] - fallback_width), right[0])
        else:
            mapped[index] = (index * fallback_width, (index + 1) * fallback_width)
    return [value for value in mapped if value is not None]


def add_region_times(
    regions: list[dict],
    anchor_times: list[tuple[float, float]],
    *,
    duration_sec: float,
) -> None:
    for region in regions:
        position = int(region["position"])
        if region["kind"] == "slot" and position < len(anchor_times):
            start, end = anchor_times[position]
        else:
            left = anchor_times[position - 1][1] if position > 0 else 0.0
            right = (
                anchor_times[position][0]
                if position < len(anchor_times)
                else duration_sec
            )
            boundary = (left + right) / 2
            start, end = boundary - 0.12, boundary + 0.12
        region["start_sec"] = round(max(0.0, start), 3)
        region["end_sec"] = round(min(duration_sec, max(start + 0.04, end)), 3)
        region["contains_numeric"] = any(
            token.startswith("num:")
            for variant in region["variants"]
            for token in variant["tokens"]
        )


def build_prompt(regions: list[dict]) -> str:
    rendered = [
        "Listen to the complete Azerbaijani call-centre audio. For every listed "
        "disagreement, select exactly one supplied variant index that matches the "
        "sound at the approximate time. Variant 0 is the current transcript but "
        "is not automatically correct. An empty variant means no word is spoken "
        "in that slot. Do not rewrite, combine, translate, normalize, or invent. "
        "Times are approximate; use the surrounding words and audio. Return one "
        "decision for every region in the requested JSON only."
    ]
    for region in regions:
        variants = []
        for variant in region["variants"]:
            text = variant["text"] or "[EMPTY / NO WORD]"
            families = ", ".join(variant["support_families"])
            variants.append(f"  {variant['index']}: {text} (support: {families})")
        rendered.append(
            f"{region['region_id']} at {region['start_sec']:.3f}-"
            f"{region['end_sec']:.3f}s\n"
            f"before: {region['context_before'] or '[start]'}\n"
            f"after: {region['context_after'] or '[end]'}\n"
            + "\n".join(variants)
        )
    return "\n\n".join(rendered)


def build_payload(*, audio: Path, model: str, regions: list[dict]) -> dict:
    maximum_variant = max(
        variant["index"] for region in regions for variant in region["variants"]
    )
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a conservative forensic acoustic selector. The audio "
                    "is the only authority. Select supplied variants; never create "
                    "new transcript text. Preserve colloquial Azerbaijani, names, "
                    "letters, repetitions, and exact digits."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": build_prompt(regions)},
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": base64.b64encode(audio.read_bytes()).decode("ascii"),
                            "format": audio.suffix.lower().lstrip(".") or "wav",
                        },
                    },
                ],
            },
        ],
        "temperature": 0,
        "top_p": 1,
        "max_tokens": 4096,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "azcall_audio_variant_decisions",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "decisions": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "region_id": {"type": "string"},
                                    "variant_index": {
                                        "type": "integer",
                                        "minimum": 0,
                                        "maximum": maximum_variant,
                                    },
                                    "confidence": {
                                        "type": "string",
                                        "enum": list(CONFIDENCE_LEVELS),
                                    },
                                },
                                "required": [
                                    "region_id",
                                    "variant_index",
                                    "confidence",
                                ],
                                "additionalProperties": False,
                            },
                        }
                    },
                    "required": ["decisions"],
                    "additionalProperties": False,
                },
            },
        },
        "plugins": [{"id": "response-healing"}],
    }
    if model.startswith("openai/gpt-audio"):
        # GPT Audio currently accepts neither strict Structured Outputs nor JSON
        # mode. The prompt still requires JSON and the parser validates it.
        payload.pop("response_format", None)
    return payload


def _parse_decisions(text: str, regions: list[dict]) -> dict[str, dict]:
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = candidate.strip("`")
        if candidate.lower().startswith("json"):
            candidate = candidate[4:].strip()
    payload = json.loads(candidate)
    rows = payload.get("decisions") if isinstance(payload, dict) else None
    if not isinstance(rows, list) and isinstance(payload, dict):
        mapped_rows = []
        for region_id, value in payload.items():
            if isinstance(value, dict):
                mapped_rows.append({"region_id": region_id, **value})
            elif isinstance(value, int):
                mapped_rows.append(
                    {
                        "region_id": region_id,
                        "variant_index": value,
                        "confidence": "medium",
                    }
                )
        rows = mapped_rows or None
    if not isinstance(rows, list):
        shape = sorted(payload) if isinstance(payload, dict) else type(payload).__name__
        raise ValueError(f"Audio selector response has no decisions; shape={shape}")
    known = {region["region_id"]: region for region in regions}
    decisions = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        region_id = str(row.get("region_id", ""))
        if region_id not in known or region_id in decisions:
            continue
        variant_index = int(row.get("variant_index", -1))
        if variant_index < 0 or variant_index >= len(known[region_id]["variants"]):
            continue
        confidence = str(row.get("confidence", "")).lower()
        if confidence not in CONFIDENCE_LEVELS:
            continue
        decisions[region_id] = {
            "variant_index": variant_index,
            "confidence": confidence,
        }
    return decisions


def apply_decisions(
    anchor: list[RoverToken],
    regions: list[dict],
    decisions: dict[str, dict],
    *,
    mode: str,
) -> tuple[list[str], int]:
    by_position: dict[int, dict[str, dict]] = defaultdict(dict)
    for region in regions:
        by_position[int(region["position"])][str(region["kind"])] = region
    output = []
    changes = 0
    for position in range(len(anchor) + 1):
        for kind in ("gap", "slot"):
            region = by_position.get(position, {}).get(kind)
            if region is None:
                if kind == "slot" and position < len(anchor):
                    output.append(anchor[position].normalized)
                continue
            decision = decisions.get(region["region_id"])
            accept = decision is not None
            if accept and mode == "high":
                accept = decision["confidence"] == "high"
            elif accept and mode in {"medium", "numeric_high"}:
                minimum = "high" if mode == "numeric_high" and region["contains_numeric"] else "medium"
                accept = CONFIDENCE_LEVELS.index(decision["confidence"]) >= CONFIDENCE_LEVELS.index(minimum)
            selected_index = decision["variant_index"] if accept else 0
            selected = region["variants"][selected_index]
            changes += int(selected_index != 0)
            output.extend(selected["tokens"])
    return output, changes


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Use full-call audio to choose among atomic STT candidate variants"
    )
    parser.add_argument("packet", type=Path)
    parser.add_argument("--audio-packet", type=Path)
    parser.add_argument("--oracle-report", type=Path, required=True)
    parser.add_argument("--timing-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="google/gemini-3.7-flash")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--granularity", choices=("full-call", "region"), default="full-call"
    )
    parser.add_argument("--region-workers", type=int, default=4)
    parser.add_argument("--region-padding-sec", type=float, default=0.8)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--timeout-sec", type=float, default=240.0)
    parser.add_argument("--call", action="append", default=[])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if (
        args.workers <= 0
        or args.region_workers <= 0
        or args.region_padding_sec < 0
        or args.retries < 0
        or args.timeout_sec <= 0
    ):
        parser.error("workers/timeout must be positive and retries non-negative")

    packet = args.packet.resolve()
    audio_packet = (args.audio_packet or args.packet).resolve()
    output = args.output_dir.resolve()
    timing_root = args.timing_dir.resolve()
    oracle = json.loads(args.oracle_report.resolve().read_text(encoding="utf-8"))
    anchor_root = Path(oracle["anchor_directory"]).resolve()
    candidate_directories = []
    seen_directories = {anchor_root}
    for item in oracle["candidates"]:
        directory = Path(item["directory"]).resolve()
        if directory in seen_directories:
            continue
        seen_directories.add(directory)
        candidate_directories.append(
            (str(item["name"]), _candidate_family(str(item["name"]), directory), directory)
        )

    calls = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))["calls"]
    audio_calls = {
        str(call["call_id"]): call
        for call in json.loads((audio_packet / "tasks.json").read_text(encoding="utf-8"))["calls"]
    }
    eligible = set(
        audit_saved_gold(packet, annotator="owner")[
            "ready_for_blind_evaluation_review_call_ids"
        ]
    )
    calls = [call for call in calls if str(call["call_id"]) in eligible]
    requested = set(args.call)
    known = {str(call["call_id"]) for call in calls}
    if requested - known:
        parser.error(f"Unknown or ineligible calls: {sorted(requested - known)}")
    if requested:
        calls = [call for call in calls if str(call["call_id"]) in requested]
    missing_audio = sorted(str(call["call_id"]) for call in calls if str(call["call_id"]) not in audio_calls)
    if missing_audio:
        parser.error(f"Audio packet is missing calls: {missing_audio}")
    api_key = (load_env_value("OPENROUTER_API_KEY", args.env_file) or "").strip()
    if not api_key:
        parser.error("OPENROUTER_API_KEY is missing")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "AzCall/0.6",
    }

    def request_decisions(target_audio: Path, target_regions: list[dict]) -> tuple[dict, dict, float]:
        payload = build_payload(
            audio=target_audio, model=args.model, regions=target_regions
        )
        last_error = None
        for attempt in range(args.retries + 1):
            started = time.time()
            try:
                response = requests.post(
                    OPENROUTER_CHAT_URL,
                    json=payload,
                    headers=headers,
                    timeout=(30.0, args.timeout_sec),
                )
                if not response.ok:
                    # Provider error bodies can contain account metadata. Keep
                    # runtime errors useful without persisting that response.
                    raise RuntimeError(f"OpenRouter HTTP {response.status_code}")
                body = response.json()
                decisions = _parse_decisions(
                    extract_response_text(body), target_regions
                )
                return decisions, body.get("usage", {}), time.time() - started
            except Exception as error:
                last_error = error
                if attempt >= args.retries:
                    raise
                time.sleep(2.0 * (attempt + 1))
        raise last_error or RuntimeError("Audio selector failed")

    def process(call: dict) -> dict:
        call_id = str(call["call_id"])
        source_id = str(call["source_id"])
        audio_call = audio_calls[call_id]
        audio = audio_packet / str(audio_call["audio_file"])
        duration = float(audio_call.get("audio_duration_sec") or 0.0)
        anchor_result = read_source_verified_json(
            anchor_root / f"{call_id}.json",
            expected_source_id=source_id,
            artifact="Anchor prediction",
        )
        anchor = _tokens(anchor_result)
        candidates = []
        for name, family, directory in candidate_directories:
            result = read_source_verified_json(
                directory / f"{call_id}.json",
                expected_source_id=source_id,
                artifact=f"Candidate {name}",
            )
            alignment, gaps = _align_to_anchor(anchor, _tokens(result))
            candidates.append((name, family, alignment, gaps))
        regions = build_atomic_regions(anchor, candidates)
        timing = read_source_verified_json(
            timing_root / f"{call_id}.json",
            expected_source_id=source_id,
            artifact="Timing prediction",
        )
        add_region_times(
            regions,
            project_anchor_times(anchor, timing, duration_sec=duration),
            duration_sec=duration,
        )
        configuration = {
            "prompt_version": PROMPT_VERSION,
            "model": args.model,
            "granularity": args.granularity,
            "region_padding_sec": args.region_padding_sec,
            "audio_sha256": hashlib.sha256(audio.read_bytes()).hexdigest(),
            "regions": regions,
        }
        configuration_digest = hashlib.sha256(
            json.dumps(configuration, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        decision_path = output / "decisions" / f"{call_id}.json"
        cached = False
        if decision_path.is_file() and not args.force:
            stored = json.loads(decision_path.read_text(encoding="utf-8"))
            if stored.get("configuration_digest") != configuration_digest:
                raise ValueError(f"Cached selector configuration mismatch for {call_id}")
            decisions = stored["decisions"]
            usage = stored.get("usage", {})
            elapsed = float(stored.get("elapsed_sec") or 0.0)
            cached = True
        else:
            if args.granularity == "full-call":
                decisions, usage, elapsed = request_decisions(audio, regions)
            else:
                decoded = decode_audio(audio)
                request_started = time.time()

                def judge_region(region: dict) -> tuple[str, dict | None, dict]:
                    clip_start = max(
                        0.0, float(region["start_sec"]) - args.region_padding_sec
                    )
                    clip_end = min(
                        duration, float(region["end_sec"]) + args.region_padding_sec
                    )
                    clip = output / "clips" / call_id / f"{region['region_id']}.wav"
                    write_audio_chunk(
                        decoded,
                        AudioChunk(
                            index=0,
                            start_sec=clip_start,
                            end_sec=max(clip_start + 0.05, clip_end),
                        ),
                        clip,
                    )
                    localized = {
                        **region,
                        "start_sec": round(float(region["start_sec"]) - clip_start, 3),
                        "end_sec": round(float(region["end_sec"]) - clip_start, 3),
                    }
                    selected, region_usage, _region_elapsed = request_decisions(
                        clip, [localized]
                    )
                    return (
                        str(region["region_id"]),
                        selected.get(str(region["region_id"])),
                        region_usage,
                    )

                decisions = {}
                region_usages = []
                with ThreadPoolExecutor(
                    max_workers=min(args.region_workers, len(regions))
                ) as region_pool:
                    region_futures = [
                        region_pool.submit(judge_region, region) for region in regions
                    ]
                    for region_future in as_completed(region_futures):
                        region_id, decision, region_usage = region_future.result()
                        if decision is not None:
                            decisions[region_id] = decision
                        region_usages.append(region_usage)
                elapsed = time.time() - request_started
                usage = {
                    "cost": round(
                        sum(float(item.get("cost") or 0.0) for item in region_usages),
                        8,
                    ),
                    "request_count": len(region_usages),
                    "prompt_tokens": sum(
                        int(item.get("prompt_tokens") or 0) for item in region_usages
                    ),
                    "completion_tokens": sum(
                        int(item.get("completion_tokens") or 0)
                        for item in region_usages
                    ),
                }
            _write(
                decision_path,
                {
                    "schema_version": 1,
                    "call_id": call_id,
                    "source_id": source_id,
                    "audio_path": str(audio),
                    "model": args.model,
                    "prompt_version": PROMPT_VERSION,
                    "granularity": args.granularity,
                    "region_padding_sec": args.region_padding_sec,
                    "configuration_digest": configuration_digest,
                    "region_count": len(regions),
                    "regions": regions,
                    "decisions": decisions,
                    "returned_decision_count": len(decisions),
                    "usage": usage,
                    "elapsed_sec": round(elapsed, 3),
                },
            )

        for mode in ("any", "medium", "high", "numeric_high"):
            words, changes = apply_decisions(
                anchor, regions, decisions, mode=mode
            )
            text = " ".join(_surface_token(word) for word in words)
            _write(
                output / "predictions" / mode / f"{call_id}.json",
                {
                    "schema_version": 1,
                    "source_id": source_id,
                    "provider": "openrouter_audio_variant_selector",
                    "model": f"{args.model}+{PROMPT_VERSION}+{mode}",
                    "model_family": "google-gemini-audio-variant-selector",
                    "transcript": {
                        "language": "aze",
                        "text": text,
                        "segments": [
                            {
                                "start": 0.0,
                                "end": duration,
                                "role": "unknown",
                                "speaker": "unknown",
                                "text": text,
                                "words": [],
                            }
                        ],
                    },
                    "capabilities": {
                        "acoustic_evidence_used": True,
                        "native_timestamps": False,
                        "native_diarization": False,
                        "selection_mode": mode,
                        "decision_file": str(decision_path),
                        "region_count": len(regions),
                        "returned_decision_count": len(decisions),
                        "change_count": changes,
                    },
                },
            )
        return {
            "call_id": call_id,
            "status": "cached" if cached else "completed",
            "region_count": len(regions),
            "returned_decision_count": len(decisions),
            "elapsed_sec": round(elapsed, 3),
            "cost": usage.get("cost"),
        }

    rows = []
    failures = []
    with ThreadPoolExecutor(max_workers=min(args.workers, len(calls))) as pool:
        futures = {pool.submit(process, call): call for call in calls}
        for future in as_completed(futures):
            call_id = str(futures[future]["call_id"])
            try:
                row = future.result()
                rows.append(row)
                print(
                    f"{call_id}: {row['status']} regions={row['region_count']} "
                    f"decisions={row['returned_decision_count']}",
                    flush=True,
                )
            except Exception as error:
                failures.append(
                    {
                        "call_id": call_id,
                        "error_type": type(error).__name__,
                        "error": str(error)[:500],
                    }
                )
                print(f"{call_id}: failed ({type(error).__name__})", flush=True)
    summary = {
        "schema_version": 1,
        "provider": "openrouter_audio_variant_selector",
        "model": args.model,
        "prompt_version": PROMPT_VERSION,
        "granularity": args.granularity,
        "region_padding_sec": args.region_padding_sec,
        "packet": str(packet),
        "audio_packet": str(audio_packet),
        "anchor_directory": str(anchor_root),
        "candidate_count": len(candidate_directories),
        "call_count": len(calls),
        "completed": sorted(rows, key=lambda row: row["call_id"]),
        "failures": sorted(failures, key=lambda row: row["call_id"]),
        "total_regions": sum(row["region_count"] for row in rows),
        "total_returned_decisions": sum(
            row["returned_decision_count"] for row in rows
        ),
        "total_reported_cost": round(
            sum(float(row.get("cost") or 0.0) for row in rows), 8
        ),
    }
    _write(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
