from __future__ import annotations

import hashlib
import json
import os
import ssl
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import certifi


OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_TLS_CONTEXT = ssl.create_default_context(cafile=certifi.where())
AZURE_MODEL_PREFIX = "azure/"
LOCAL_MODEL_PREFIX = "local/"
AZURE_OPENAI_API_VERSION = "2025-04-01-preview"
ALLOWED_ROLES = {"operator", "customer", "system"}
CONTEXT_RESOLVER_ROLES = {"operator", "customer", "unknown"}
MAX_ROLE_AUDIT_SEGMENTS = 48
ROLE_AUDIT_CONTEXT_SEGMENTS = 2
MAX_CONTEXT_RESOLVER_TARGETS = 24
CONTEXT_RESOLVER_CONTEXT_SEGMENTS = 3
MIN_BASE_SUPPORT_CONFIDENCE = 0.65
GLOBAL_SPEAKER_ROLE_STRATEGY = "four_source_global_speaker_role_consistency_v1"
GLOBAL_SPEAKER_ROLE_AUDIT_STRATEGY = "three_model_full_dialogue_speaker_role_v1"
GUARDED_SPEAKER_ROLE_PROPAGATION_STRATEGY = (
    "guarded_existing_speaker_role_propagation_v1"
)


def _post_chat(payload: dict, *, api_key: str, timeout_sec: float, label: str) -> dict:
    """Send a chat completion to OpenRouter, to Azure AI Foundry for azure/ models, or to a local server for local/ models.

    ``azure/<deployment>`` routes to the Azure OpenAI deployment of that name using
    AZURE_OPENAI_ENDPOINT / AZURE_OPENAI_API_KEY, so usage is billed to Azure credits.
    """
    model = str(payload.get("model", ""))
    tls_context = OPENROUTER_TLS_CONTEXT
    if model.startswith(LOCAL_MODEL_PREFIX):
        # ``local/<model>``: an OpenAI-compatible server on AZCALL_LLM_BASE_URL (e.g. mlx_lm.server).
        base = (os.environ.get("AZCALL_LLM_BASE_URL") or "").rstrip("/")
        if not base:
            raise RuntimeError("AZCALL_LLM_BASE_URL is required for local/ models")
        url = f"{base}/chat/completions"
        body_payload = {
            **{key: value for key, value in payload.items() if key not in {"provider"}},
            "model": model.removeprefix(LOCAL_MODEL_PREFIX),
        }
        headers = {}
        provider_name, secret = "Local LLM", ""
        tls_context = None
    elif model.startswith(AZURE_MODEL_PREFIX):
        deployment = model.removeprefix(AZURE_MODEL_PREFIX)
        endpoint = (os.environ.get("AZURE_OPENAI_ENDPOINT") or "").rstrip("/")
        azure_key = os.environ.get("AZURE_OPENAI_API_KEY") or ""
        if not endpoint or not azure_key:
            raise RuntimeError(
                "AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY are required for azure/ models"
            )
        url = (
            f"{endpoint}/openai/deployments/{deployment}/chat/completions"
            f"?api-version={AZURE_OPENAI_API_VERSION}"
        )
        body_payload = {
            key: value for key, value in payload.items() if key not in {"model", "provider"}
        }
        headers = {"api-key": azure_key}
        provider_name, secret = "Azure OpenAI", azure_key
    else:
        url = OPENROUTER_CHAT_URL
        body_payload = payload
        headers = {"Authorization": f"Bearer {api_key}"}
        provider_name, secret = "OpenRouter", api_key
    request = urllib.request.Request(
        url,
        data=json.dumps(body_payload, ensure_ascii=False).encode("utf-8"),
        headers={
            **headers,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "AzCall/0.6",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(
            request,
            timeout=timeout_sec,
            context=tls_context,
        ) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:2000]
        if secret:
            detail = detail.replace(secret, "[redacted]")
        raise RuntimeError(f"{provider_name} {label} HTTP {error.code}: {detail}") from error


def _segment_digest(result: dict) -> str:
    payload = [
        [segment.get("start"), segment.get("end"), segment.get("role"), segment.get("text")]
        for segment in result.get("transcript", {}).get("segments", [])
    ]
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]


def _prompt(result: dict, *, target_start: int, target_end: int) -> str:
    segments = result.get("transcript", {}).get("segments", [])
    context_start = max(0, target_start - ROLE_AUDIT_CONTEXT_SEGMENTS)
    context_end = min(len(segments), target_end + ROLE_AUDIT_CONTEXT_SEGMENTS)
    rows = [
        {
            "index": index,
            "start": segment.get("start"),
            "end": segment.get("end"),
            "provider_role": segment.get("role", "unknown"),
            "text": segment.get("text", ""),
            "target": target_start <= index < target_end,
        }
        for index, segment in enumerate(segments[context_start:context_end], context_start)
    ]
    return json.dumps(rows, ensure_ascii=False, separators=(",", ":"))


def _audit_role_chunk(
    *,
    result: dict,
    api_key: str,
    model: str,
    target_start: int,
    target_end: int,
    timeout_sec: float,
) -> tuple[list[dict], dict, float]:
    target_count = target_end - target_start
    item_schema = {
        "type": "object",
        "properties": {
            "index": {
                "type": "integer",
                "minimum": target_start,
                "maximum": target_end - 1,
            },
            "role": {"type": "string", "enum": sorted(ALLOWED_ROLES)},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": ["index", "role", "confidence"],
        "additionalProperties": False,
    }
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You audit speaker roles in Azerbaijani call-center transcripts. "
                    "Assign each utterance to operator, customer, or system. Never rewrite, "
                    "correct, summarize, merge, or omit text. Provider roles are noisy hints, "
                    "not truth. The operator answers or initiates the call, verifies identity, "
                    "asks account questions, requests waiting, explains policy, and closes the "
                    "call. The customer asks for help, gives personal details or numbers, and "
                    "confirms answers. System is only an automated IVR prompt. Use dialogue "
                    "adjacency and local context to repair short role swaps. Rows marked target=false "
                    "are context only. Return every target=true index exactly once and in ascending "
                    "order; never return context-only indexes."
                ),
            },
            {
                "role": "user",
                "content": _prompt(
                    result,
                    target_start=target_start,
                    target_end=target_end,
                ),
            },
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "azcall_role_audit",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "assignments": {
                            "type": "array",
                            "minItems": target_count,
                            "maxItems": target_count,
                            "items": item_schema,
                        }
                    },
                    "required": ["assignments"],
                    "additionalProperties": False,
                },
            },
        },
        "provider": {"require_parameters": True},
    }
    started = time.time()
    body = _post_chat(
        payload, api_key=api_key, timeout_sec=timeout_sec, label="role audit"
    )
    message = body.get("choices", [{}])[0].get("message", {}).get("content")
    if not isinstance(message, str):
        raise ValueError("OpenRouter role audit returned no structured content")
    parsed = json.loads(message)
    assignments = parsed.get("assignments")
    if not isinstance(assignments, list) or len(assignments) != target_count:
        raise ValueError("Role audit assignment count does not match transcript")
    expected = list(range(target_start, target_end))
    indexes = [assignment.get("index") for assignment in assignments]
    if indexes != expected:
        raise ValueError("Role audit indexes are incomplete or out of order")
    for assignment in assignments:
        if assignment.get("role") not in ALLOWED_ROLES:
            raise ValueError("Role audit returned an unsupported role")
        confidence = float(assignment.get("confidence", -1))
        if not 0 <= confidence <= 1:
            raise ValueError("Role audit returned invalid confidence")
        assignment["confidence"] = round(confidence, 4)
    return assignments, body.get("usage", {}), time.time() - started


def audit_roles(
    *, result: dict, api_key: str, model: str, timeout_sec: float = 180.0
) -> dict:
    segments = result.get("transcript", {}).get("segments", [])
    if not segments:
        raise ValueError("Hybrid result has no segments to audit")
    started = time.time()
    assignments: list[dict] = []
    usage_rows: list[dict] = []
    for target_start in range(0, len(segments), MAX_ROLE_AUDIT_SEGMENTS):
        target_end = min(len(segments), target_start + MAX_ROLE_AUDIT_SEGMENTS)
        chunk_assignments, usage, _ = _audit_role_chunk(
            result=result,
            api_key=api_key,
            model=model,
            target_start=target_start,
            target_end=target_end,
            timeout_sec=timeout_sec,
        )
        assignments.extend(chunk_assignments)
        usage_rows.append(usage)

    def usage_total(name: str) -> int | float | None:
        values = [row.get(name) for row in usage_rows]
        numeric = [value for value in values if isinstance(value, (int, float))]
        return sum(numeric) if numeric else None

    return {
        "schema_version": 1,
        "source_id": result.get("source_id"),
        "segment_digest": _segment_digest(result),
        "model": model,
        "elapsed_sec": round(time.time() - started, 3),
        "assignments": assignments,
        "usage": {
            "prompt_tokens": usage_total("prompt_tokens"),
            "completion_tokens": usage_total("completion_tokens"),
            "cost": usage_total("cost"),
        },
    }


def _validate_audits(*, result: dict, audits: list[dict]) -> tuple[list[dict], str]:
    if len(audits) < 3:
        raise ValueError("At least three independent role audits are required")
    segments = result.get("transcript", {}).get("segments", [])
    digest = _segment_digest(result)
    for audit in audits:
        if audit.get("source_id") != result.get("source_id"):
            raise ValueError("Role audit source does not match transcript")
        if audit.get("segment_digest") != digest:
            raise ValueError("Role audit segments do not match transcript")
        if len(audit.get("assignments", [])) != len(segments):
            raise ValueError("Role audit assignment count does not match transcript")
    return segments, digest


def _unsafe_for_context_resolution(segment: dict) -> bool:
    words = segment.get("words", [])
    return any(
        bool(word.get("overlap"))
        or (
            bool(word.get("role_boundary_uncertain"))
            and word.get("role_boundary_reason") != "long_inserted_gap"
        )
        for word in words
    )


def _context_candidates(
    *, result: dict, audits: list[dict], minimum_confidence: float
) -> list[dict]:
    segments, _ = _validate_audits(result=result, audits=audits)
    candidates: list[dict] = []
    for index, segment in enumerate(segments):
        assignments = [audit["assignments"][index] for audit in audits]
        roles = [assignment["role"] for assignment in assignments]
        confidences = [float(assignment["confidence"]) for assignment in assignments]
        if len(set(roles)) == 1 and min(confidences) >= minimum_confidence:
            continue
        if _unsafe_for_context_resolution(segment):
            continue

        votes = Counter(roles)
        provider_role = str(segment.get("role") or "unknown")
        supported_role: str | None = None
        max_votes = max(votes.values(), default=0)
        leaders = [role for role, count in votes.items() if count == max_votes]
        if (
            len(leaders) == 1
            and leaders[0] in {"operator", "customer"}
            and max_votes >= 2
        ):
            supported_role = leaders[0]
        elif (
            provider_role in {"operator", "customer"}
            and votes[provider_role] >= 1
            and votes[provider_role] == max_votes
        ):
            supported_role = provider_role
        if supported_role is None:
            continue

        supporting_confidences = [
            float(assignment["confidence"])
            for assignment in assignments
            if assignment["role"] == supported_role
        ]
        required_support = 2 if provider_role == "unknown" else 1
        if (
            len(supporting_confidences) < required_support
            or min(supporting_confidences) < MIN_BASE_SUPPORT_CONFIDENCE
        ):
            continue
        candidates.append(
            {
                "index": index,
                "supported_role": supported_role,
                "provider_role": provider_role,
                "provider_conflict": provider_role not in {
                    supported_role,
                    "unknown",
                },
                "votes": dict(votes),
                "supporting_confidences": [
                    round(confidence, 4) for confidence in supporting_confidences
                ],
            }
        )
    return candidates


def _context_resolver_prompt(
    *, result: dict, audits: list[dict], candidates: list[dict]
) -> str:
    segments = result.get("transcript", {}).get("segments", [])
    tasks: list[dict] = []
    for candidate in candidates:
        index = int(candidate["index"])
        context_start = max(0, index - CONTEXT_RESOLVER_CONTEXT_SEGMENTS)
        context_end = min(len(segments), index + CONTEXT_RESOLVER_CONTEXT_SEGMENTS + 1)
        tasks.append(
            {
                "target_index": index,
                "supported_role": candidate["supported_role"],
                "provider_role": candidate["provider_role"],
                "auditor_votes": [
                    {
                        "model": audit.get("model"),
                        "role": audit["assignments"][index]["role"],
                        "confidence": audit["assignments"][index]["confidence"],
                    }
                    for audit in audits
                ],
                "context": [
                    {
                        "index": context_index,
                        "start": segment.get("start"),
                        "end": segment.get("end"),
                        "provider_role": segment.get("role", "unknown"),
                        "text": segment.get("text", ""),
                        "target": context_index == index,
                    }
                    for context_index, segment in enumerate(
                        segments[context_start:context_end], context_start
                    )
                ],
            }
        )
    return json.dumps(tasks, ensure_ascii=False, separators=(",", ":"))


def _resolve_context_chunk(
    *,
    result: dict,
    audits: list[dict],
    candidates: list[dict],
    api_key: str,
    model: str,
    timeout_sec: float,
) -> tuple[list[dict], dict, float]:
    expected_indexes = [int(candidate["index"]) for candidate in candidates]
    item_schema = {
        "type": "object",
        "properties": {
            "index": {
                "type": "integer",
                "minimum": min(expected_indexes),
                "maximum": max(expected_indexes),
            },
            "role": {"type": "string", "enum": sorted(CONTEXT_RESOLVER_ROLES)},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": ["index", "role", "confidence"],
        "additionalProperties": False,
    }
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are the final conservative judge for ambiguous Azerbaijani call-center "
                    "speaker roles. Each task contains a target utterance, nearby dialogue, an "
                    "acoustic provider role, and votes from three independent auditors. Return "
                    "the supplied supported_role only when dialogue adjacency and speaker intent "
                    "make it highly reliable; otherwise return unknown. Never choose a different "
                    "role, rewrite text, or infer identity from names or gender. A greeting alone "
                    "is not enough. Use questions and their answers, verification requests and "
                    "responses, hold requests, policy explanations, and call closing structure. "
                    "Return every target index exactly once in ascending order."
                ),
            },
            {
                "role": "user",
                "content": _context_resolver_prompt(
                    result=result,
                    audits=audits,
                    candidates=candidates,
                ),
            },
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "azcall_context_role_resolution",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "assignments": {
                            "type": "array",
                            "minItems": len(candidates),
                            "maxItems": len(candidates),
                            "items": item_schema,
                        }
                    },
                    "required": ["assignments"],
                    "additionalProperties": False,
                },
            },
        },
        "provider": {"require_parameters": True},
    }
    started = time.time()
    body = _post_chat(
        payload, api_key=api_key, timeout_sec=timeout_sec, label="context role resolver"
    )
    message = body.get("choices", [{}])[0].get("message", {}).get("content")
    if not isinstance(message, str):
        raise ValueError("OpenRouter context role resolver returned no structured content")
    assignments = json.loads(message).get("assignments")
    if not isinstance(assignments, list) or len(assignments) != len(candidates):
        raise ValueError("Context role resolver assignment count does not match candidates")
    if [assignment.get("index") for assignment in assignments] != expected_indexes:
        raise ValueError("Context role resolver indexes are incomplete or out of order")
    for assignment in assignments:
        if assignment.get("role") not in CONTEXT_RESOLVER_ROLES:
            raise ValueError("Context role resolver returned an unsupported role")
        confidence = float(assignment.get("confidence", -1))
        if not 0 <= confidence <= 1:
            raise ValueError("Context role resolver returned invalid confidence")
        assignment["confidence"] = round(confidence, 4)
    return assignments, body.get("usage", {}), time.time() - started


def audit_ambiguous_roles(
    *,
    result: dict,
    audits: list[dict],
    api_key: str,
    model: str,
    minimum_confidence: float = 0.8,
    timeout_sec: float = 180.0,
) -> dict:
    candidates = _context_candidates(
        result=result,
        audits=audits,
        minimum_confidence=minimum_confidence,
    )
    started = time.time()
    assignments: list[dict] = []
    usage_rows: list[dict] = []
    for offset in range(0, len(candidates), MAX_CONTEXT_RESOLVER_TARGETS):
        chunk = candidates[offset : offset + MAX_CONTEXT_RESOLVER_TARGETS]
        chunk_assignments, usage, _ = _resolve_context_chunk(
            result=result,
            audits=audits,
            candidates=chunk,
            api_key=api_key,
            model=model,
            timeout_sec=timeout_sec,
        )
        assignments.extend(chunk_assignments)
        usage_rows.append(usage)

    def usage_total(name: str) -> int | float | None:
        values = [row.get(name) for row in usage_rows]
        numeric = [value for value in values if isinstance(value, (int, float))]
        return sum(numeric) if numeric else None

    return {
        "schema_version": 1,
        "source_id": result.get("source_id"),
        "segment_digest": _segment_digest(result),
        "model": model,
        "elapsed_sec": round(time.time() - started, 3),
        "eligible_candidates": candidates,
        "assignments": assignments,
        "usage": {
            "prompt_tokens": usage_total("prompt_tokens"),
            "completion_tokens": usage_total("completion_tokens"),
            "cost": usage_total("cost"),
        },
    }


def _global_speaker_digest(result: dict) -> str:
    payload = [
        [
            segment.get("start"),
            segment.get("end"),
            segment.get("speaker"),
            segment.get("text"),
        ]
        for segment in result.get("transcript", {}).get("segments", [])
    ]
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()[:16]


def _global_speakers(result: dict) -> list[str]:
    return sorted(
        {
            str(segment.get("speaker") or "").strip()
            for segment in result.get("transcript", {}).get("segments", [])
            if str(segment.get("speaker") or "").strip()
            not in {"", "unknown"}
        }
    )


def _global_speaker_role_prompt(result: dict) -> str:
    return json.dumps(
        {
            "speakers": _global_speakers(result),
            "turns": [
                {
                    "index": index,
                    "speaker": segment.get("speaker"),
                    "start": segment.get("start"),
                    "end": segment.get("end"),
                    "text": segment.get("text", ""),
                }
                for index, segment in enumerate(
                    result.get("transcript", {}).get("segments", [])
                )
            ],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def audit_global_speaker_roles(
    *, result: dict, api_key: str, model: str, timeout_sec: float = 180.0
) -> dict:
    """Classify final acoustic speakers from the complete dialogue context."""

    speakers = _global_speakers(result)
    if len(speakers) != 2:
        raise ValueError("Global speaker role audit requires exactly two speakers")
    segments = result.get("transcript", {}).get("segments", [])
    if not segments or any(
        str(segment.get("speaker") or "").strip() not in speakers
        for segment in segments
    ):
        raise ValueError("Every transcript segment must have a final speaker ID")

    item_schema = {
        "type": "object",
        "properties": {
            "speaker": {"type": "string", "enum": speakers},
            "role": {
                "type": "string",
                "enum": ["operator", "customer", "unknown"],
            },
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": ["speaker", "role", "confidence"],
        "additionalProperties": False,
    }
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You map the two stable acoustic speakers in a complete Azerbaijani "
                    "call-center dialogue to operator and customer. Use all turns, dialogue "
                    "adjacency, questions and answers, verification requests, policy or "
                    "service explanations, hold requests, and closing structure. Never infer "
                    "identity from names, gender, voice, or speaker number. Automated IVR text "
                    "does not change the human speaker's global role. Return a complementary "
                    "operator/customer mapping only when reliable; otherwise use unknown. "
                    "Return both supplied speaker IDs exactly once in the supplied sorted order."
                ),
            },
            {"role": "user", "content": _global_speaker_role_prompt(result)},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "azcall_global_speaker_roles",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "assignments": {
                            "type": "array",
                            "minItems": 2,
                            "maxItems": 2,
                            "items": item_schema,
                        }
                    },
                    "required": ["assignments"],
                    "additionalProperties": False,
                },
            },
        },
        "provider": {"require_parameters": True},
    }
    started = time.time()
    body = _post_chat(
        payload, api_key=api_key, timeout_sec=timeout_sec, label="global speaker role audit"
    )
    message = body.get("choices", [{}])[0].get("message", {}).get("content")
    if not isinstance(message, str):
        raise ValueError("Global speaker role audit returned no structured content")
    assignments = json.loads(message).get("assignments")
    if not isinstance(assignments, list) or len(assignments) != 2:
        raise ValueError("Global speaker role audit must return two assignments")
    if [assignment.get("speaker") for assignment in assignments] != speakers:
        raise ValueError("Global speaker role assignments are incomplete or out of order")
    for assignment in assignments:
        if assignment.get("role") not in {"operator", "customer", "unknown"}:
            raise ValueError("Global speaker role audit returned an unsupported role")
        confidence = float(assignment.get("confidence", -1))
        if not 0 <= confidence <= 1:
            raise ValueError("Global speaker role audit returned invalid confidence")
        assignment["confidence"] = round(confidence, 4)
    return {
        "schema_version": 1,
        "source_id": result.get("source_id"),
        "speaker_digest": _global_speaker_digest(result),
        "model": model,
        "assignments": assignments,
        "elapsed_sec": round(time.time() - started, 3),
        "usage": body.get("usage", {}),
    }


def apply_global_speaker_role_audit_consensus(
    *, result: dict, audits: list[dict], minimum_confidence: float = 0.8
) -> dict:
    """Apply only a unanimous, complementary full-dialogue speaker mapping."""

    if len(audits) < 3 or len({str(audit.get("model")) for audit in audits}) != len(
        audits
    ):
        raise ValueError("Three distinct global speaker role audits are required")
    output = json.loads(json.dumps(result, ensure_ascii=False))
    speakers = _global_speakers(output)
    if len(speakers) != 2:
        return output
    digest = _global_speaker_digest(output)
    mappings: list[dict[str, str]] = []
    confidences: list[float] = []
    for audit in audits:
        if audit.get("source_id") != output.get("source_id"):
            raise ValueError("Global speaker role audit source does not match transcript")
        if audit.get("speaker_digest") != digest:
            raise ValueError("Global speaker role audit speakers do not match transcript")
        assignments = audit.get("assignments", [])
        if [assignment.get("speaker") for assignment in assignments] != speakers:
            raise ValueError("Global speaker role audit assignments do not match speakers")
        mapping = {
            str(assignment["speaker"]): str(assignment["role"])
            for assignment in assignments
        }
        mappings.append(mapping)
        confidences.extend(float(assignment["confidence"]) for assignment in assignments)

    accepted = (
        all(mapping == mappings[0] for mapping in mappings[1:])
        and set(mappings[0].values()) == {"operator", "customer"}
        and min(confidences, default=0.0) >= minimum_confidence
    )
    evidence = {
        "strategy": GLOBAL_SPEAKER_ROLE_AUDIT_STRATEGY,
        "model_count": len(audits),
        "models": [audit.get("model") for audit in audits],
        "minimum_confidence": round(min(confidences, default=0.0), 4),
        "required_confidence": minimum_confidence,
        "unanimous": all(mapping == mappings[0] for mapping in mappings[1:]),
        "complementary_roles": bool(
            mappings and set(mappings[0].values()) == {"operator", "customer"}
        ),
        "status": "accepted" if accepted else "review_required",
    }
    output["global_speaker_role_audit"] = evidence
    if not accepted:
        return output

    mapping = mappings[0]
    for segment in output.get("transcript", {}).get("segments", []):
        speaker = str(segment.get("speaker"))
        role = mapping[speaker]
        for word in segment.get("words", []):
            if not (
                str(word.get("role")) == "system"
                and str(word.get("role_source")) == "system_prompt_lexicon"
            ):
                word["role"] = role
                word["role_source"] = GLOBAL_SPEAKER_ROLE_AUDIT_STRATEGY
                word["role_global_speaker_resolved"] = True
        if not (
            segment.get("words")
            and all(str(word.get("role")) == "system" for word in segment["words"])
        ):
            segment["role"] = role
        segment.setdefault("role_audit", {})[
            "resolution_source"
        ] = GLOBAL_SPEAKER_ROLE_AUDIT_STRATEGY

    output["role_mapping"] = mapping
    identity = output.setdefault("role_identity", {})
    identity.update(
        {
            "source": GLOBAL_SPEAKER_ROLE_AUDIT_STRATEGY,
            "verified": False,
            "requires_human_gold": True,
            "role_global_speaker_resolved_segment_count": len(
                output.get("transcript", {}).get("segments", [])
            ),
            "role_review_segment_count": 0,
        }
    )
    role_audit = output.setdefault("role_audit", {})
    role_audit["global_speaker_role_strategy"] = GLOBAL_SPEAKER_ROLE_AUDIT_STRATEGY
    role_audit["global_speaker_resolved_segment_count"] = len(
        output.get("transcript", {}).get("segments", [])
    )
    role_audit["resolved_segment_count"] = len(
        output.get("transcript", {}).get("segments", [])
    )
    role_audit["review_segment_count"] = 0
    role_audit["status"] = "awaiting_human_gold"
    return output


def apply_consensus(
    *,
    result: dict,
    audits: list[dict],
    minimum_confidence: float = 0.8,
    context_audits: list[dict] | None = None,
    context_minimum_confidence: float = 0.9,
) -> dict:
    segments, digest = _validate_audits(result=result, audits=audits)
    context_audits = context_audits or []
    if context_audits and len(context_audits) < 2:
        raise ValueError("At least two independent context role audits are required")
    context_assignments: list[dict[int, dict]] = []
    context_evidence: dict[int, dict] = {}
    for context_audit in context_audits:
        if context_audit.get("source_id") != result.get("source_id"):
            raise ValueError("Context role audit source does not match transcript")
        if context_audit.get("segment_digest") != digest:
            raise ValueError("Context role audit segments do not match transcript")
        eligible = context_audit.get("eligible_candidates", [])
        assignments = context_audit.get("assignments", [])
        if len(eligible) != len(assignments):
            raise ValueError("Context role audit assignment count does not match candidates")
        current_evidence = {int(row["index"]): row for row in eligible}
        if context_evidence and current_evidence != context_evidence:
            raise ValueError("Context role audits used different candidate evidence")
        context_evidence = current_evidence
        assignment_map = {int(row["index"]): row for row in assignments}
        if set(assignment_map) != set(context_evidence):
            raise ValueError("Context role audit indexes do not match candidates")
        context_assignments.append(assignment_map)

    corrected_segments: list[dict] = []
    unanimous_count = 0
    context_resolved_count = 0
    correction_count = 0
    review_count = 0
    for index, segment in enumerate(segments):
        assignments = [audit["assignments"][index] for audit in audits]
        roles = [assignment["role"] for assignment in assignments]
        confidences = [float(assignment["confidence"]) for assignment in assignments]
        unanimous = len(set(roles)) == 1 and min(confidences) >= minimum_confidence
        provider_role = str(segment.get("role") or "unknown")
        role = roles[0] if unanimous else "unknown"
        context_applied = False
        context_detail: dict | None = None
        if not unanimous and index in context_evidence and context_assignments:
            supported_role = context_evidence[index]["supported_role"]
            judge_rows = [assignment_map[index] for assignment_map in context_assignments]
            context_applied = (
                not _unsafe_for_context_resolution(segment)
                and all(row["role"] == supported_role for row in judge_rows)
                and min(float(row["confidence"]) for row in judge_rows)
                >= max(
                    context_minimum_confidence,
                    0.95 if context_evidence[index].get("provider_conflict") else 0.0,
                )
            )
            if context_applied:
                role = supported_role
            context_detail = {
                "supported_role": supported_role,
                "models": [audit.get("model") for audit in context_audits],
                "roles": [row["role"] for row in judge_rows],
                "confidences": [float(row["confidence"]) for row in judge_rows],
                "minimum_confidence": round(
                    min(float(row["confidence"]) for row in judge_rows), 4
                ),
                "provider_conflict": bool(
                    context_evidence[index].get("provider_conflict")
                ),
                "applied": context_applied,
            }
        unanimous_count += int(unanimous)
        context_resolved_count += int(context_applied)
        review_count += int(not unanimous and not context_applied)
        correction_count += int(
            (unanimous or context_applied) and role != segment.get("role")
        )
        role_source = (
            "three_model_unanimous"
            if unanimous
            else "guarded_context_resolver"
            if context_applied
            else "unresolved_role_review"
        )
        words = [
            {
                **word,
                "role": role,
                "role_source": role_source,
                "role_audit_consensus": unanimous,
                "role_context_resolved": context_applied,
            }
            for word in segment.get("words", [])
        ]
        corrected_segments.append(
            {
                **segment,
                "role": role,
                "words": words,
                "role_audit": {
                    "unanimous": unanimous,
                    "resolution_source": role_source,
                    "votes": dict(Counter(roles)),
                    "minimum_confidence": round(min(confidences), 4),
                    "provider_role": provider_role,
                    "context_resolution": context_detail,
                },
            }
        )

    output = json.loads(json.dumps(result, ensure_ascii=False))
    output["provider"] = "hybrid_role_consensus"
    output["model"] = f"{result.get('model')}+role-consensus"
    output["transcript"]["segments"] = corrected_segments
    output["role_identity"] = {
        "source": (
            "three_model_text_role_consensus_with_guarded_context_resolver"
            if context_audits
            else "three_model_text_role_consensus"
        ),
        "verified": False,
        "provider_native_labels_returned": True,
        "requires_human_gold": True,
        "role_unanimous_segment_count": unanimous_count,
        "role_context_resolved_segment_count": context_resolved_count,
        "role_review_segment_count": review_count,
        "models": [audit.get("model") for audit in audits],
        "context_models": [audit.get("model") for audit in context_audits],
    }
    output["role_audit"] = {
        "model_count": len(audits),
        "minimum_confidence": minimum_confidence,
        "context_model_count": len(context_audits),
        "context_minimum_confidence": context_minimum_confidence,
        "unanimous_segment_count": unanimous_count,
        "context_eligible_segment_count": len(context_evidence),
        "context_resolved_segment_count": context_resolved_count,
        "resolved_segment_count": unanimous_count + context_resolved_count,
        "review_segment_count": review_count,
        "corrected_segment_count": correction_count,
        "segment_count": len(segments),
        "context_models": [audit.get("model") for audit in context_audits],
        "status": "review_required" if review_count else "awaiting_human_gold",
    }
    summary = output.setdefault("summary", {})
    summary["role_word_counts"] = {
        role: sum(
            len(segment.get("words", []))
            for segment in corrected_segments
            if segment.get("role") == role
        )
        for role in ("operator", "customer", "system", "unknown")
    }
    summary["status"] = "review_required"
    return apply_global_speaker_role_consistency(output)


def apply_global_speaker_role_consistency(result: dict) -> dict:
    """Recover a complete two-speaker role map from four-source agreement.

    Segment confidence can be conservative even when the role-aware audio model
    and all three independent text auditors agree.  This guard accepts that
    evidence only when every segment has the same provider/auditor role, each
    acoustic speaker is globally consistent, and the two speakers form an
    operator/customer pair.  Partial or contradictory calls remain untouched.
    """

    output = json.loads(json.dumps(result, ensure_ascii=False))
    segments = output.get("transcript", {}).get("segments", [])
    audit_summary = output.get("role_audit")
    if not isinstance(audit_summary, dict) or not audit_summary:
        nested = output.get("ensemble", {}).get("role_audit")
        audit_summary = nested if isinstance(nested, dict) else {}
    model_count = int(audit_summary.get("model_count") or 0)
    if model_count < 3 or not segments:
        return output
    if all(
        str(segment.get("role") or "unknown") in {"operator", "customer"}
        for segment in segments
    ):
        return output

    speaker_roles: dict[str, set[str]] = {}
    segment_roles: list[str] = []
    for segment in segments:
        speaker = str(segment.get("speaker") or "").strip()
        detail = segment.get("role_audit", {})
        votes = {
            str(role): int(count)
            for role, count in detail.get("votes", {}).items()
            if int(count) > 0
        }
        supported = [
            role
            for role in ("operator", "customer")
            if votes == {role: model_count}
        ]
        if len(supported) != 1 or not speaker:
            return output
        role = supported[0]
        if str(detail.get("provider_role") or "unknown") != role:
            return output
        speaker_roles.setdefault(speaker, set()).add(role)
        segment_roles.append(role)

    if len(speaker_roles) != 2 or any(len(roles) != 1 for roles in speaker_roles.values()):
        return output
    mapping = {speaker: next(iter(roles)) for speaker, roles in speaker_roles.items()}
    if set(mapping.values()) != {"operator", "customer"}:
        return output

    resolved_count = 0
    for segment, role in zip(segments, segment_roles):
        was_resolved = str(segment.get("role") or "unknown") in {
            "operator",
            "customer",
        }
        segment["role"] = role
        detail = segment.setdefault("role_audit", {})
        detail["resolution_source"] = GLOBAL_SPEAKER_ROLE_STRATEGY
        detail["global_speaker_consistency_applied"] = True
        for word in segment.get("words", []):
            word["role"] = role
            word["role_source"] = GLOBAL_SPEAKER_ROLE_STRATEGY
            word["role_global_speaker_resolved"] = True
        resolved_count += int(not was_resolved)

    output["role_mapping"] = mapping
    identity = output.setdefault("role_identity", {})
    identity["source"] = GLOBAL_SPEAKER_ROLE_STRATEGY
    identity["verified"] = False
    identity["requires_human_gold"] = True
    identity["role_global_speaker_resolved_segment_count"] = resolved_count
    identity["role_review_segment_count"] = max(
        0,
        int(identity.get("role_review_segment_count") or 0) - resolved_count,
    )

    audit_summary["global_speaker_role_strategy"] = GLOBAL_SPEAKER_ROLE_STRATEGY
    audit_summary["global_speaker_resolved_segment_count"] = resolved_count
    audit_summary["resolved_segment_count"] = int(
        audit_summary.get("resolved_segment_count") or 0
    ) + resolved_count
    audit_summary["review_segment_count"] = max(
        0,
        int(audit_summary.get("review_segment_count") or 0) - resolved_count,
    )
    audit_summary["status"] = (
        "review_required"
        if audit_summary["review_segment_count"]
        else "awaiting_human_gold"
    )
    summary = output.setdefault("summary", {})
    summary["role_word_counts"] = {
        role: sum(
            len(segment.get("words", []))
            for segment in segments
            if segment.get("role") == role
        )
        for role in ("operator", "customer", "system", "unknown")
    }
    return output


def apply_guarded_speaker_role_propagation(result: dict) -> dict:
    """Resolve conservative unknown segments from an existing acoustic speaker map.

    This does not guess roles from speaker order.  A role is propagated only when
    the existing map, the provider role, and at least two of three configured
    role auditors agree for that same speaker.  A missing half of an otherwise
    valid two-speaker operator/customer map can be inferred only when every
    segment from that speaker independently satisfies the same evidence gate.
    """

    output = json.loads(json.dumps(result, ensure_ascii=False))
    segments = output.get("transcript", {}).get("segments", [])
    audit_summary = output.get("role_audit")
    if not isinstance(audit_summary, dict) or not audit_summary:
        nested = output.get("ensemble", {}).get("role_audit")
        audit_summary = nested if isinstance(nested, dict) else {}
    model_count = int(audit_summary.get("model_count") or 0)
    if model_count < 3 or not segments:
        return output

    mapping = {
        str(speaker): str(role)
        for speaker, role in (output.get("role_mapping") or {}).items()
        if str(role) in {"operator", "customer"}
    }
    speakers = sorted(
        {
            str(segment["speaker"])
            for segment in segments
            if segment.get("speaker") is not None
        }
    )
    if not speakers or any(
        str(segment.get("role") or "unknown") == "system" for segment in segments
    ):
        return output

    def evidence_supports(segment: dict, role: str) -> bool:
        detail = segment.get("role_audit", {})
        votes = Counter(
            {
                str(candidate): int(count)
                for candidate, count in detail.get("votes", {}).items()
                if int(count) > 0
            }
        )
        if votes.get("system", 0):
            return False
        try:
            minimum_confidence = float(detail.get("minimum_confidence", 0.0))
        except (TypeError, ValueError):
            return False
        if minimum_confidence < MIN_BASE_SUPPORT_CONFIDENCE:
            return False
        provider_role = str(detail.get("provider_role") or "unknown")
        return (
            votes[role] >= 2 and provider_role == role
        ) or (
            votes[role] == model_count and provider_role == "unknown"
        )

    # Reject a stale mapping that contradicts an already resolved segment.
    for segment in segments:
        speaker = segment.get("speaker")
        role = str(segment.get("role") or "unknown")
        if speaker is None or role not in {"operator", "customer"}:
            continue
        mapped = mapping.get(str(speaker))
        if mapped is not None and mapped != role:
            return output

    inferred_speaker: str | None = None
    if (
        len(speakers) == 2
        and len(mapping) == 1
        and len(set(mapping.values())) == 1
    ):
        missing = [speaker for speaker in speakers if speaker not in mapping]
        target_roles = {"operator", "customer"} - set(mapping.values())
        if len(missing) == 1 and len(target_roles) == 1:
            target = next(iter(target_roles))
            relevant = [
                segment
                for segment in segments
                if str(segment.get("speaker")) == missing[0]
            ]
            if relevant and all(
                str(segment.get("role") or "unknown") in {"unknown", target}
                and evidence_supports(segment, target)
                for segment in relevant
            ):
                inferred_speaker = missing[0]
                mapping[inferred_speaker] = target

    resolved_segments = 0
    resolved_words = 0
    for segment in segments:
        if str(segment.get("role") or "unknown") != "unknown":
            continue
        speaker = segment.get("speaker")
        target = mapping.get(str(speaker)) if speaker is not None else None
        if target is None or not evidence_supports(segment, target):
            continue
        segment["role"] = target
        detail = segment.setdefault("role_audit", {})
        detail["resolution_source"] = GUARDED_SPEAKER_ROLE_PROPAGATION_STRATEGY
        detail["speaker_role_propagation_applied"] = True
        for word in segment.get("words", []):
            word["role"] = target
            word["role_source"] = GUARDED_SPEAKER_ROLE_PROPAGATION_STRATEGY
            word["role_speaker_propagated"] = True
            resolved_words += 1
        resolved_segments += 1

    if not resolved_segments:
        return output
    output["role_mapping"] = mapping
    identity = output.setdefault("role_identity", {})
    identity["verified"] = False
    identity["requires_human_gold"] = True
    identity["speaker_role_propagation_strategy"] = (
        GUARDED_SPEAKER_ROLE_PROPAGATION_STRATEGY
    )
    identity["speaker_role_propagated_segment_count"] = resolved_segments
    identity["speaker_role_propagated_word_count"] = resolved_words
    identity["speaker_role_complement_inferred"] = inferred_speaker is not None

    audit_summary["speaker_role_propagation_strategy"] = (
        GUARDED_SPEAKER_ROLE_PROPAGATION_STRATEGY
    )
    audit_summary["speaker_role_propagated_segment_count"] = resolved_segments
    audit_summary["speaker_role_propagated_word_count"] = resolved_words
    audit_summary["speaker_role_complement_inferred"] = inferred_speaker is not None
    audit_summary["resolved_segment_count"] = int(
        audit_summary.get("resolved_segment_count") or 0
    ) + resolved_segments
    audit_summary["review_segment_count"] = max(
        0,
        int(audit_summary.get("review_segment_count") or 0) - resolved_segments,
    )
    audit_summary["status"] = (
        "review_required"
        if audit_summary["review_segment_count"]
        else "awaiting_human_gold"
    )
    summary = output.setdefault("summary", {})
    summary["role_word_counts"] = {
        role: sum(
            len(segment.get("words", []))
            for segment in segments
            if segment.get("role") == role
        )
        for role in ("operator", "customer", "system", "unknown")
    }
    return output


def write_json(path: str | Path, value: dict) -> None:
    destination = Path(path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
