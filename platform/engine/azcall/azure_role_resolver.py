"""Resolve operator/customer for a local (non-ensemble) result with Azure LLM judges.

The local pipeline maps diarized speakers to roles from lexical cues only, which is often
uncertain. This enhancer rebuilds speaker turns from the word-level diarization, asks several
independent Azure AI Foundry deployments (``azure/<deployment>``) which of the two speakers is
the operator, and applies the mapping only when a majority agree with enough confidence and the
mapping is complementary. Otherwise the result is left untouched.
"""
from __future__ import annotations

import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .role_audit import audit_global_speaker_roles

LOGGER = logging.getLogger(__name__)
STRATEGY = "azure_llm_global_speaker_role_vote_v1"


def speaker_turns(result: dict) -> list[dict]:
    turns: list[dict] = []
    for segment in result.get("transcript", {}).get("segments", []):
        for word in segment.get("words") or []:
            speaker = word.get("speaker")
            text = str(word.get("text", "")).strip()
            if speaker is None or not text:
                continue
            speaker = str(speaker)
            if turns and turns[-1]["speaker"] == speaker and word["start"] - turns[-1]["end"] < 1.5:
                turns[-1]["text"] += " " + text
                turns[-1]["end"] = word["end"]
            else:
                turns.append({"start": word["start"], "end": word["end"], "speaker": speaker, "text": text})
    return turns


def resolve_roles(result: dict, models: list[str], minimum_confidence: float = 0.7) -> dict:
    turns = speaker_turns(result)
    speakers = sorted({turn["speaker"] for turn in turns})
    report: dict = {"strategy": STRATEGY, "models": models, "applied": False}
    if len(speakers) != 2 or len(turns) < 2:
        report["reason"] = f"needs exactly two speakers, found {len(speakers)}"
        result["azure_role_audit"] = report
        return result
    view = {"source_id": result.get("source_id"), "transcript": {"segments": turns}}

    def run(model: str) -> dict | None:
        try:
            return audit_global_speaker_roles(result=view, api_key="", model=model, timeout_sec=90)
        except Exception as error:  # one failing judge must not fail the job
            LOGGER.warning("Azure role judge failed model=%s error=%s", model, type(error).__name__)
            return None

    with ThreadPoolExecutor(len(models)) as pool:
        audits = [audit for audit in pool.map(run, models) if audit]
    votes: Counter = Counter()
    confidences: dict[str, list[float]] = {}
    for audit in audits:
        mapping = {a["speaker"]: a["role"] for a in audit["assignments"] if a["confidence"] >= minimum_confidence}
        if sorted(mapping.values()) == ["customer", "operator"]:
            key = tuple(sorted(mapping.items()))
            votes[key] += 1
            confidences.setdefault(str(key), []).extend(a["confidence"] for a in audit["assignments"])
    report["votes"] = {str(dict(k)): v for k, v in votes.items()}
    report["judges_answered"] = len(audits)
    if not votes:
        report["reason"] = "no confident complementary mapping"
        result["azure_role_audit"] = report
        return result
    best, count = votes.most_common(1)[0]
    if count * 2 <= len(models):
        report["reason"] = "no majority"
        result["azure_role_audit"] = report
        return result
    mapping = dict(best)
    confidence = round(sum(confidences[str(best)]) / len(confidences[str(best)]) * count / len(models), 4)
    for segment in result.get("transcript", {}).get("segments", []):
        for word in segment.get("words") or []:
            if word.get("speaker") is not None and str(word["speaker"]) in mapping:
                word["role"] = mapping[str(word["speaker"])]
    result["role_mapping"] = mapping
    result["role_confidence"] = confidence
    findings = result.get("quality", {}).get("findings", [])
    result.get("quality", {})["findings"] = [f for f in findings if f.get("code") != "ROLE_ATTRIBUTION_UNCERTAIN"]
    report.update({"applied": True, "mapping": mapping, "agreeing_judges": count, "confidence": confidence})
    result["azure_role_audit"] = report
    return result


def sentence_units(result: dict) -> list[dict]:
    """Split the word stream into sentence-sized units (punctuation, speaker change or pause)."""
    units: list[dict] = []
    current: dict | None = None
    for segment in result.get("transcript", {}).get("segments", []):
        for word in segment.get("words") or []:
            text = str(word.get("text", "")).strip()
            if not text:
                continue
            speaker = word.get("speaker")
            if current is not None and (
                speaker != current["speaker"] or word["start"] - current["end"] > 0.8
            ):
                units.append(current)
                current = None
            if current is None:
                current = {"start": word["start"], "end": word["end"], "speaker": speaker,
                           "text": text, "words": [word]}
            else:
                current["text"] += " " + text
                current["end"] = word["end"]
                current["words"].append(word)
            if text[-1] in ".?!":
                units.append(current)
                current = None
    if current is not None:
        units.append(current)
    for unit in units:
        roles = Counter(w.get("role") for w in unit["words"] if w.get("role") in {"operator", "customer"})
        unit["role"] = roles.most_common(1)[0][0] if roles else "unknown"
    return units


def resolve_sentence_roles(result: dict, models: list[str], minimum_confidence: float = 0.6) -> dict:
    """Assign operator/customer per sentence by majority vote of Azure LLM judges.

    Mono call audio often merges both people into one diarized speaker, so a speaker-level
    mapping cannot be right; judging each sentence in dialogue context can.
    """
    from .role_audit import audit_roles  # noqa: PLC0415

    if result.get("diarization", {}).get("strategy") == "stereo_channels":
        # Separated PBX channels already identify each speaker; never let text judges override them.
        result["azure_role_audit"] = {"strategy": "azure_llm_sentence_role_vote_v1", "applied": False,
                                      "reason": "stereo channels define roles"}
        return result
    units = sentence_units(result)
    report: dict = {"strategy": "azure_llm_sentence_role_vote_v1", "models": models, "applied": False,
                    "sentences": len(units)}
    if len(units) < 2:
        report["reason"] = "too few sentences"
        result["azure_role_audit"] = report
        return result
    view = {"source_id": result.get("source_id"),
            "transcript": {"segments": [{k: u[k] for k in ("start", "end", "role", "text")} for u in units]}}

    def run(model: str) -> dict | None:
        try:
            return audit_roles(result=view, api_key="", model=model, timeout_sec=120)
        except Exception as error:  # one failing judge must not fail the job
            LOGGER.warning("Azure sentence role judge failed model=%s error=%s", model, type(error).__name__)
            return None

    with ThreadPoolExecutor(len(models)) as pool:
        audits = [audit for audit in pool.map(run, models) if audit]
    report["judges_answered"] = len(audits)
    if len(audits) * 2 <= len(models):
        report["reason"] = "too few judges answered"
        result["azure_role_audit"] = report
        return result
    changed = agreed = 0
    confidences: list[float] = []
    for index, unit in enumerate(units):
        votes = Counter()
        confidence = {}
        for audit in audits:
            assignment = audit["assignments"][index]
            if assignment["confidence"] >= minimum_confidence and assignment["role"] in {"operator", "customer"}:
                votes[assignment["role"]] += 1
                confidence.setdefault(assignment["role"], []).append(assignment["confidence"])
        if not votes:
            continue
        role, count = votes.most_common(1)[0]
        if count * 2 <= len(models):
            continue
        agreed += 1
        confidences.append(sum(confidence[role]) / len(confidence[role]) * count / len(models))
        if role != unit["role"]:
            changed += 1
        for word in unit["words"]:
            word["role"] = role
            word["role_source"] = "azure_llm_sentence_vote"
    if agreed:
        result["role_confidence"] = round(sum(confidences) / len(confidences), 4)
        findings = result.get("quality", {}).get("findings", [])
        if agreed == len(units):
            result.get("quality", {})["findings"] = [
                f for f in findings if f.get("code") != "ROLE_ATTRIBUTION_UNCERTAIN"
            ]
    report.update({"applied": bool(agreed), "agreed_sentences": agreed, "changed_sentences": changed,
                   "confidence": result.get("role_confidence")})
    result["azure_role_audit"] = report
    return result


def make_enhancer(models: list[str]):
    def enhance(_audio_path: Path, result: dict) -> dict:
        return resolve_sentence_roles(result, models)

    return enhance
