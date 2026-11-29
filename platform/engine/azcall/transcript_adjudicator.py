from __future__ import annotations

import json
import re
import ssl
import time
import urllib.error
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

import certifi

from .quality import AZ_WORD_PATTERN, normalize_word


OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-5.6-sol-pro"
CONSENSUS_MODEL = "deterministic/multi-stt-consensus-v1"
OPENROUTER_TLS_CONTEXT = ssl.create_default_context(cafile=certifi.where())
RETRYABLE_HTTP_STATUS_CODES = {429, 500, 502, 503, 504}

SYSTEM_PROMPT = (
    "You are a conservative transcript adjudicator for Azerbaijani call-center "
    "speech. You cannot hear the audio. For each disagreement region, choose only "
    "one supplied variant index or null. Never rewrite, combine, normalize, or "
    "invent words. Prefer independently supported variants, but account for the "
    "local conversational context. Names, dates, phone numbers, money, product "
    "models, and other critical entities require especially strong evidence. "
    "Choose null whenever text-only evidence is insufficient."
)

_REASON_CODES = {
    "consensus",
    "context",
    "entity_consensus",
    "primary_preserved",
    "uncertain",
}


def _tokens(text: str) -> list[dict[str, str]]:
    return [
        {"text": match.group(0), "normalized": normalize_word(match.group(0))}
        for match in AZ_WORD_PATTERN.finditer(text)
    ]


def result_text(result: dict) -> str:
    transcript = result.get("transcript", {})
    direct = str(transcript.get("text", "")).strip()
    if direct:
        return direct
    return " ".join(
        str(segment.get("text", "")).strip()
        for segment in transcript.get("segments", [])
        if str(segment.get("text", "")).strip()
    )


def _candidate_name(result: dict, index: int) -> str:
    return str(result.get("model") or result.get("provider") or f"candidate-{index + 1}")


def _candidate_family(result: dict, index: int) -> str:
    explicit = str(result.get("model_family") or "").strip().lower()
    if explicit:
        return explicit
    name = _candidate_name(result, index).strip().lower()
    if name.startswith("google/gemini"):
        return "google-gemini"
    if name.startswith("openai/") and "transcribe" in name:
        return "openai-transcribe"
    if "whisper" in name or name.startswith("local/"):
        return "whisper"
    return name


def _changed_intervals(
    reference: list[dict[str, str]], candidate: list[dict[str, str]]
) -> tuple[list[tuple[int, int]], list[tuple[str, int, int, int, int]]]:
    matcher = SequenceMatcher(
        None,
        [token["normalized"] for token in reference],
        [token["normalized"] for token in candidate],
        autojunk=False,
    )
    opcodes = matcher.get_opcodes()
    return (
        [(i1, i2) for tag, i1, i2, _j1, _j2 in opcodes if tag != "equal"],
        opcodes,
    )


def _merge_intervals(
    intervals: list[tuple[int, int]], *, merge_gap: int
) -> list[tuple[int, int]]:
    if not intervals:
        return []
    merged: list[list[int]] = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1] + merge_gap:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


def _variant_tokens(
    *,
    reference_start: int,
    reference_end: int,
    candidate: list[dict[str, str]],
    opcodes: list[tuple[str, int, int, int, int]],
) -> list[dict[str, str]]:
    selected: list[dict[str, str]] = []
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "insert":
            if reference_start <= i1 <= reference_end:
                selected.extend(candidate[j1:j2])
            continue
        overlap_start = max(reference_start, i1)
        overlap_end = min(reference_end, i2)
        if overlap_start >= overlap_end:
            continue
        if tag == "equal":
            offset_start = overlap_start - i1
            offset_end = overlap_end - i1
            selected.extend(candidate[j1 + offset_start : j1 + offset_end])
        elif tag == "replace":
            selected.extend(candidate[j1:j2])
    return selected


def build_disagreement_regions(
    results: list[dict],
    *,
    primary_index: int = 0,
    merge_gap: int = 1,
    context_words: int = 8,
) -> dict:
    if len(results) < 2:
        raise ValueError("At least two transcript candidates are required")
    source_ids = {str(result.get("source_id", "")) for result in results}
    if len(source_ids) != 1 or not next(iter(source_ids)):
        raise ValueError("Transcript candidates must refer to the same audio")
    if primary_index < 0 or primary_index >= len(results):
        raise ValueError("primary_index is out of range")
    if merge_gap < 0 or context_words < 0:
        raise ValueError("merge_gap and context_words must be non-negative")

    candidates = [
        {
            "name": _candidate_name(result, index),
            "family": _candidate_family(result, index),
            "tokens": _tokens(result_text(result)),
        }
        for index, result in enumerate(results)
    ]
    if any(not candidate["tokens"] for candidate in candidates):
        raise ValueError("Every transcript candidate must contain words")

    primary = candidates[primary_index]
    reference = primary["tokens"]
    alignments: list[list[tuple[str, int, int, int, int]]] = []
    intervals: list[tuple[int, int]] = []
    for candidate in candidates:
        changed, opcodes = _changed_intervals(reference, candidate["tokens"])
        intervals.extend(changed)
        alignments.append(opcodes)

    regions: list[dict] = []
    for region_index, (start, end) in enumerate(
        _merge_intervals(intervals, merge_gap=merge_gap), start=1
    ):
        variants_by_key: dict[tuple[str, ...], dict] = {}
        for candidate_index, candidate in enumerate(candidates):
            variant_tokens = _variant_tokens(
                reference_start=start,
                reference_end=end,
                candidate=candidate["tokens"],
                opcodes=alignments[candidate_index],
            )
            key = tuple(token["normalized"] for token in variant_tokens)
            variant = variants_by_key.setdefault(
                key,
                {
                    "text": " ".join(token["text"] for token in variant_tokens),
                    "tokens": [token["text"] for token in variant_tokens],
                    "support_models": [],
                    "support_families": [],
                },
            )
            variant["support_models"].append(candidate["name"])
            variant["support_families"].append(candidate["family"])

        primary_key = tuple(
            token["normalized"]
            for token in _variant_tokens(
                reference_start=start,
                reference_end=end,
                candidate=primary["tokens"],
                opcodes=alignments[primary_index],
            )
        )
        ordered_keys = [primary_key] + [
            key for key in variants_by_key if key != primary_key
        ]
        candidate_keys = [
            tuple(token["normalized"] for token in _variant_tokens(
                reference_start=start,
                reference_end=end,
                candidate=candidate["tokens"],
                opcodes=alignments[candidate_index],
            ))
            for candidate_index, candidate in enumerate(candidates)
        ]
        variants: list[dict] = []
        primary_variant_index = 0
        for variant_index, key in enumerate(ordered_keys):
            raw = variants_by_key[key]
            token_support = [
                sum(token in candidate_key for candidate_key in candidate_keys)
                for token in set(key)
            ]
            token_family_support = [
                len(
                    {
                        candidate["family"]
                        for candidate, candidate_key in zip(candidates, candidate_keys)
                        if token in candidate_key
                    }
                )
                for token in set(key)
            ]
            position_support = [
                sum(
                    len(candidate_key) == len(key)
                    and candidate_key[position] == token
                    for candidate_key in candidate_keys
                )
                for position, token in enumerate(key)
            ]
            position_family_support = [
                len(
                    {
                        candidate["family"]
                        for candidate, candidate_key in zip(candidates, candidate_keys)
                        if len(candidate_key) == len(key)
                        and candidate_key[position] == token
                    }
                )
                for position, token in enumerate(key)
            ]
            support_families = sorted(set(raw["support_families"]))
            variants.append(
                {
                    "index": variant_index,
                    "text": raw["text"],
                    "tokens": raw["tokens"],
                    "support_models": raw["support_models"],
                    "support_count": len(raw["support_models"]),
                    "support_families": support_families,
                    "support_family_count": len(support_families),
                    "minimum_token_support": min(token_support, default=len(raw["support_models"])),
                    "minimum_token_family_support": min(
                        token_family_support, default=len(support_families)
                    ),
                    "minimum_position_support": min(
                        position_support, default=len(raw["support_models"])
                    ),
                    "minimum_position_family_support": min(
                        position_family_support, default=len(support_families)
                    ),
                    "is_primary": key == primary_key,
                }
            )
            if key == primary_key:
                primary_variant_index = variant_index

        all_variant_text = " ".join(variant["text"] for variant in variants)
        regions.append(
            {
                "region_id": f"R{region_index:04d}",
                "reference_start": start,
                "reference_end": end,
                "context_before": " ".join(
                    token["text"]
                    for token in reference[max(0, start - context_words) : start]
                ),
                "context_after": " ".join(
                    token["text"]
                    for token in reference[end : end + context_words]
                ),
                "contains_digits": bool(re.search(r"\d", all_variant_text)),
                "primary_variant_index": primary_variant_index,
                "variants": variants,
            }
        )

    return {
        "source_id": next(iter(source_ids)),
        "primary_model": primary["name"],
        "primary_tokens": [token["text"] for token in reference],
        "candidate_models": [candidate["name"] for candidate in candidates],
        "candidate_families": [candidate["family"] for candidate in candidates],
        "regions": regions,
    }


def build_payload(*, lattice: dict, model: str, max_tokens: int = 8192) -> dict:
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    public_regions = [
        {
            "region_id": region["region_id"],
            "context_before": region["context_before"],
            "context_after": region["context_after"],
            "contains_digits": region["contains_digits"],
            "primary_variant_index": region["primary_variant_index"],
            "variants": [
                {
                    "index": variant["index"],
                    "text": variant["text"],
                    "support_models": variant["support_models"],
                    "support_count": variant["support_count"],
                    "support_families": variant["support_families"],
                    "support_family_count": variant["support_family_count"],
                    "minimum_token_support": variant["minimum_token_support"],
                    "minimum_token_family_support": variant[
                        "minimum_token_family_support"
                    ],
                    "minimum_position_support": variant["minimum_position_support"],
                    "minimum_position_family_support": variant[
                        "minimum_position_family_support"
                    ],
                    "is_primary": variant["is_primary"],
                }
                for variant in region["variants"]
            ],
        }
        for region in lattice["regions"]
    ]
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "decisions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "region_id": {"type": "string"},
                        "variant_index": {"type": ["integer", "null"]},
                        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                        "reason_code": {
                            "type": "string",
                            "enum": sorted(_REASON_CODES),
                        },
                        "rationale": {"type": "string"},
                    },
                    "required": [
                        "region_id",
                        "variant_index",
                        "confidence",
                        "reason_code",
                        "rationale",
                    ],
                },
            }
        },
        "required": ["decisions"],
    }
    return {
        "model": model,
        # Adjudication needs a short schema-constrained answer, not hidden chain-of-thought.
        # Without this, reasoning models can exhaust max_tokens before emitting JSON.
        "reasoning": {"effort": "none"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Return one decision for every region in this JSON input:\n"
                    + json.dumps({"regions": public_regions}, ensure_ascii=False)
                ),
            },
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "transcript_adjudication",
                "strict": True,
                "schema": schema,
            },
        },
        "temperature": 0,
        "max_tokens": max_tokens,
    }


def _response_content(body: dict) -> str:
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("OpenRouter adjudication response has no choices")
    content = choices[0].get("message", {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("OpenRouter adjudication response has no JSON content")
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I)
    return cleaned


def request_decisions(
    *,
    lattice: dict,
    model: str,
    api_key: str,
    timeout_sec: float = 240.0,
    max_tokens: int = 8192,
    max_attempts: int = 3,
    retry_delay_sec: float = 1.0,
) -> tuple[dict, dict, float]:
    if timeout_sec <= 0 or max_attempts <= 0 or retry_delay_sec < 0:
        raise ValueError("OpenRouter request settings are invalid")
    payload = build_payload(lattice=lattice, model=model, max_tokens=max_tokens)
    request = urllib.request.Request(
        OPENROUTER_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "AzCall/0.5",
        },
        method="POST",
    )
    started = time.monotonic()
    body = None
    for attempt in range(1, max_attempts + 1):
        try:
            with urllib.request.urlopen(
                request,
                timeout=timeout_sec,
                context=OPENROUTER_TLS_CONTEXT,
            ) as response:
                body = json.loads(response.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:2000]
            if (
                error.code in RETRYABLE_HTTP_STATUS_CODES
                and attempt < max_attempts
            ):
                if retry_delay_sec:
                    time.sleep(retry_delay_sec * attempt)
                continue
            safe_detail = detail.replace(api_key, "[redacted]")
            raise RuntimeError(
                f"OpenRouter transcript adjudication HTTP {error.code}: "
                f"{safe_detail}"
            ) from error
        except (TimeoutError, urllib.error.URLError) as error:
            if attempt < max_attempts:
                if retry_delay_sec:
                    time.sleep(retry_delay_sec * attempt)
                continue
            detail = str(getattr(error, "reason", error)).replace(
                api_key, "[redacted]"
            )[:500]
            raise RuntimeError(
                f"OpenRouter transcript adjudication network error: {detail}"
            ) from error
    if not isinstance(body, dict):
        raise ValueError("OpenRouter adjudication response must be a JSON object")
    decisions = json.loads(_response_content(body))
    return body, decisions, time.monotonic() - started


def apply_decisions(
    *, lattice: dict, decisions: dict, min_confidence: float = 0.82
) -> tuple[list[str], list[dict]]:
    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be between 0 and 1")
    expected = {region["region_id"]: region for region in lattice["regions"]}
    raw_decisions = decisions.get("decisions")
    if not isinstance(raw_decisions, list):
        raise ValueError("Adjudication response must contain a decisions array")
    by_id: dict[str, dict] = {}
    for decision in raw_decisions:
        if not isinstance(decision, dict):
            raise ValueError("Every adjudication decision must be an object")
        region_id = str(decision.get("region_id", ""))
        if region_id not in expected or region_id in by_id:
            raise ValueError(f"Unexpected or duplicate region decision: {region_id}")
        confidence = decision.get("confidence")
        if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
            raise ValueError(f"Invalid confidence for {region_id}")
        if decision.get("reason_code") not in _REASON_CODES:
            raise ValueError(f"Invalid reason_code for {region_id}")
        variant_index = decision.get("variant_index")
        if variant_index is not None and (
            not isinstance(variant_index, int)
            or variant_index < 0
            or variant_index >= len(expected[region_id]["variants"])
        ):
            raise ValueError(f"Invalid variant_index for {region_id}")
        by_id[region_id] = decision

    tokens = list(lattice["primary_tokens"])
    audit: list[dict] = []
    for region in reversed(lattice["regions"]):
        decision = by_id.get(region["region_id"])
        primary_index = region["primary_variant_index"]
        selected_index = None if decision is None else decision.get("variant_index")
        status = "unresolved"
        reason = "missing_or_null_decision"
        applied_index = primary_index
        if decision is not None and selected_index is not None:
            variant = region["variants"][selected_index]
            primary_variant = region["variants"][primary_index]
            confidence = float(decision["confidence"])
            changes_word_count_without_audio = (
                selected_index != primary_index
                and len(variant["tokens"]) != len(primary_variant["tokens"])
            )
            critical_without_consensus = (
                region["contains_digits"]
                and selected_index != primary_index
                and variant["support_family_count"] < 2
            )
            claimed_entity_consensus_without_support = (
                decision["reason_code"] == "entity_consensus"
                and selected_index != primary_index
                and variant["minimum_position_family_support"] < 2
            )
            if confidence < min_confidence:
                status = "kept_primary"
                reason = "below_confidence_gate"
            elif changes_word_count_without_audio:
                status = "kept_primary"
                reason = "word_count_change_requires_audio_review"
            elif critical_without_consensus:
                status = "kept_primary"
                reason = "critical_entity_requires_two_models"
            elif claimed_entity_consensus_without_support:
                status = "kept_primary"
                reason = "entity_consensus_not_supported"
            else:
                applied_index = selected_index
                status = "applied" if selected_index != primary_index else "kept_primary"
                reason = str(decision["reason_code"])
        replacement = region["variants"][applied_index]["tokens"]
        tokens[region["reference_start"] : region["reference_end"]] = replacement
        audit.append(
            {
                "region_id": region["region_id"],
                "status": status,
                "reason": reason,
                "primary_variant_index": primary_index,
                "selected_variant_index": selected_index,
                "applied_variant_index": applied_index,
                "confidence": None if decision is None else decision["confidence"],
                "rationale": "" if decision is None else str(decision.get("rationale", "")),
            }
        )
    audit.reverse()
    return tokens, audit


def build_consensus_decisions(lattice: dict) -> dict:
    decisions: list[dict] = []
    for region in lattice["regions"]:
        variants = region["variants"]
        exact_max = max(variant["support_family_count"] for variant in variants)
        exact_winners = [
            variant
            for variant in variants
            if variant["support_family_count"] == exact_max
        ]
        chosen = exact_winners[0] if exact_max >= 2 and len(exact_winners) == 1 else None
        reason_code = "consensus"
        rationale = "No unique variant has support from two independent models."
        confidence = 0.0
        if chosen is not None:
            confidence = 0.96 if exact_max >= 3 else 0.9
            rationale = (
                f"Exact variant is supported by {exact_max} independent models."
            )
        else:
            token_max = max(
                variant["minimum_position_family_support"] for variant in variants
            )
            primary_length = len(
                variants[region["primary_variant_index"]]["tokens"]
            )
            token_winners = [
                variant
                for variant in variants
                if variant["minimum_position_family_support"] == token_max
                and len(variant["tokens"]) == primary_length
            ]
            if token_max >= 2 and len(token_winners) == 1:
                chosen = token_winners[0]
                confidence = 0.86
                reason_code = "entity_consensus"
                rationale = (
                    "Every token in the selected variant has support from at least "
                    f"{token_max} independent models."
                )
        decisions.append(
            {
                "region_id": region["region_id"],
                "variant_index": None if chosen is None else chosen["index"],
                "confidence": confidence,
                "reason_code": reason_code if chosen is not None else "uncertain",
                "rationale": rationale,
            }
        )
    return {"decisions": decisions}


def compose_adjudicated_result(
    *,
    lattice: dict,
    decisions: dict,
    model: str,
    min_confidence: float,
    usage: dict | None = None,
    elapsed: float = 0.0,
) -> dict:
    final_tokens, audit = apply_decisions(
        lattice=lattice,
        decisions=decisions,
        min_confidence=min_confidence,
    )
    usage = usage or {}
    changed = sum(row["status"] == "applied" for row in audit)
    unresolved = sum(row["status"] == "unresolved" for row in audit)
    rejected = sum(
        row["status"] == "kept_primary"
        and row["selected_variant_index"] is not None
        and row["selected_variant_index"] != row["primary_variant_index"]
        for row in audit
    )
    text = " ".join(final_tokens)
    return {
        "schema_version": 1,
        "benchmark_type": "text_only_multi_stt_adjudication",
        "source_id": lattice["source_id"],
        "provider": "ensemble_adjudicator",
        "model": model,
        "primary_model": lattice["primary_model"],
        "candidate_models": lattice["candidate_models"],
        "candidate_families": lattice["candidate_families"],
        "transcript": {"language": "aze", "text": text, "segments": []},
        "adjudication": {
            "can_hear_audio": False,
            "requires_human_gold": True,
            "min_confidence": min_confidence,
            "region_count": len(lattice["regions"]),
            "applied_change_count": changed,
            "unresolved_region_count": unresolved,
            "rejected_change_count": rejected,
            "review_region_count": unresolved + rejected,
            "regions": lattice["regions"],
            "decisions": decisions["decisions"],
            "audit": audit,
        },
        "usage": usage,
        "summary": {
            "status": "review_required",
            "elapsed_sec": round(elapsed, 3),
            "word_count": len(final_tokens),
            "region_count": len(lattice["regions"]),
            "applied_change_count": changed,
            "unresolved_region_count": unresolved,
            "rejected_change_count": rejected,
            "review_region_count": unresolved + rejected,
            "cost": usage.get("cost"),
            "accuracy_status": "awaiting_human_reference",
        },
    }


def adjudicate_results(
    *,
    results: list[dict],
    model: str,
    api_key: str,
    primary_index: int = 0,
    min_confidence: float = 0.82,
    timeout_sec: float = 240.0,
    max_tokens: int = 8192,
    max_attempts: int = 3,
    retry_delay_sec: float = 1.0,
) -> dict:
    lattice = build_disagreement_regions(results, primary_index=primary_index)
    if lattice["regions"]:
        body, decisions, elapsed = request_decisions(
            lattice=lattice,
            model=model,
            api_key=api_key,
            timeout_sec=timeout_sec,
            max_tokens=max_tokens,
            max_attempts=max_attempts,
            retry_delay_sec=retry_delay_sec,
        )
        usage = body.get("usage", {})
    else:
        decisions = {"decisions": []}
        elapsed = 0.0
        usage = {}
    return compose_adjudicated_result(
        lattice=lattice,
        decisions=decisions,
        model=model,
        min_confidence=min_confidence,
        usage=usage,
        elapsed=elapsed,
    )


def consensus_adjudicate_results(
    *,
    results: list[dict],
    primary_index: int = 0,
    min_confidence: float = 0.82,
) -> dict:
    lattice = build_disagreement_regions(results, primary_index=primary_index)
    decisions = build_consensus_decisions(lattice)
    return compose_adjudicated_result(
        lattice=lattice,
        decisions=decisions,
        model=CONSENSUS_MODEL,
        min_confidence=min_confidence,
    )


def run(
    *,
    result_paths: list[str | Path],
    output_path: str | Path,
    model: str,
    api_key: str,
    primary_index: int = 0,
    min_confidence: float = 0.82,
    timeout_sec: float = 240.0,
    max_tokens: int = 8192,
    max_attempts: int = 3,
    retry_delay_sec: float = 1.0,
    force: bool = False,
) -> dict:
    destination = Path(output_path).resolve()
    if destination.is_file() and not force:
        return json.loads(destination.read_text(encoding="utf-8"))
    results = [
        json.loads(Path(path).read_text(encoding="utf-8")) for path in result_paths
    ]
    result = adjudicate_results(
        results=results,
        model=model,
        api_key=api_key,
        primary_index=primary_index,
        min_confidence=min_confidence,
        timeout_sec=timeout_sec,
        max_tokens=max_tokens,
        max_attempts=max_attempts,
        retry_delay_sec=retry_delay_sec,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(destination)
    return result


def run_consensus(
    *,
    result_paths: list[str | Path],
    output_path: str | Path,
    primary_index: int = 0,
    min_confidence: float = 0.82,
    force: bool = False,
) -> dict:
    destination = Path(output_path).resolve()
    if destination.is_file() and not force:
        return json.loads(destination.read_text(encoding="utf-8"))
    results = [
        json.loads(Path(path).read_text(encoding="utf-8")) for path in result_paths
    ]
    result = consensus_adjudicate_results(
        results=results,
        primary_index=primary_index,
        min_confidence=min_confidence,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(destination)
    return result
