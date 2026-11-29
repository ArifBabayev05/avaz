from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher

from .evaluation import gold_tokens, numeric_entities, validate_gold
from .quality import normalized_words


@dataclass(frozen=True, slots=True)
class AnnotationComparison:
    decision: str
    reasons: tuple[str, ...]
    metrics: dict[str, float | int | bool | str]
    disagreement_regions: tuple[dict, ...]

    def to_dict(self) -> dict:
        return {
            "decision": self.decision,
            "reasons": list(self.reasons),
            "metrics": self.metrics,
            "disagreement_regions": list(self.disagreement_regions),
        }


def validate_draft_pair(call: dict, first: dict, second: dict) -> None:
    validate_gold(first)
    validate_gold(second)
    if first.get("review_status") != "draft" or second.get("review_status") != "draft":
        raise ValueError("Adjudication inputs must both be draft annotations")
    if first["source_id"] != call.get("source_id") or second["source_id"] != call.get(
        "source_id"
    ):
        raise ValueError("Draft and call source_id values do not match")
    if first["annotator"] == second["annotator"]:
        raise ValueError("Adjudication requires two distinct annotators")
    if first.get("annotation_guideline_version") != second.get(
        "annotation_guideline_version"
    ):
        raise ValueError("Adjudication drafts must use the same annotation guideline")


def _segment_tokens(segment: dict) -> list[str]:
    return normalized_words(str(segment.get("text", "")))


def _overlaps(left: dict, right: dict) -> bool:
    return min(float(left["end"]), float(right["end"])) > max(
        float(left["start"]), float(right["start"])
    )


def _raw_regions(first: dict, second: dict) -> list[dict]:
    first_segments = first.get("segments", [])
    second_segments = second.get("segments", [])
    raw: list[dict] = []
    covered_second: set[int] = set()
    for left in first_segments:
        matching = [
            (index, right)
            for index, right in enumerate(second_segments)
            if _overlaps(left, right)
        ]
        covered_second.update(index for index, _ in matching)
        right_segments = [right for _, right in matching]
        right_tokens = [token for right in right_segments for token in _segment_tokens(right)]
        right_roles = {str(right.get("role")) for right in right_segments}
        same_text = _segment_tokens(left) == right_tokens
        same_role = right_roles == {str(left.get("role"))}
        same_flags = all(
            bool(right.get("unintelligible")) == bool(left.get("unintelligible"))
            for right in right_segments
        )
        if matching and same_text and same_role and same_flags:
            continue
        bounds = [left, *right_segments]
        raw.append(
            {
                "start": min(float(item["start"]) for item in bounds),
                "end": max(float(item["end"]) for item in bounds),
                "text_disagreement": not same_text,
                "role_disagreement": not same_role,
                "flag_disagreement": not same_flags,
            }
        )
    for index, right in enumerate(second_segments):
        if index not in covered_second:
            raw.append(
                {
                    "start": float(right["start"]),
                    "end": float(right["end"]),
                    "text_disagreement": True,
                    "role_disagreement": True,
                    "flag_disagreement": bool(right.get("unintelligible")),
                }
            )
    return raw


def _merge_regions(regions: list[dict], *, merge_gap_sec: float = 0.25) -> tuple[dict, ...]:
    merged: list[dict] = []
    for region in sorted(regions, key=lambda item: (item["start"], item["end"])):
        if merged and float(region["start"]) <= float(merged[-1]["end"]) + merge_gap_sec:
            current = merged[-1]
            current["end"] = max(float(current["end"]), float(region["end"]))
            for key in ("text_disagreement", "role_disagreement", "flag_disagreement"):
                current[key] = bool(current[key] or region[key])
        else:
            merged.append(dict(region))
    return tuple(
        {
            **region,
            "start": round(float(region["start"]), 3),
            "end": round(float(region["end"]), 3),
            "duration_sec": round(float(region["end"]) - float(region["start"]), 3),
        }
        for region in merged
    )


def compare_annotations(call: dict, first: dict, second: dict) -> AnnotationComparison:
    """Compare two private human drafts without declaring either one correct."""
    validate_draft_pair(call, first, second)
    first_tokens = gold_tokens(first)
    second_tokens = gold_tokens(second)
    first_role_tokens = gold_tokens(first, speaker_aware=True)
    second_role_tokens = gold_tokens(second, speaker_aware=True)
    first_numbers = numeric_entities(first_tokens)
    second_numbers = numeric_entities(second_tokens)
    token_agreement = SequenceMatcher(
        None, first_tokens, second_tokens, autojunk=False
    ).ratio()
    role_token_agreement = SequenceMatcher(
        None, first_role_tokens, second_role_tokens, autojunk=False
    ).ratio()
    numeric_exact = first_numbers == second_numbers
    regions = _merge_regions(_raw_regions(first, second))
    reasons: list[str] = []
    if first_tokens != second_tokens:
        reasons.append("ANNOTATOR_TEXT_DISAGREEMENT")
    if first_role_tokens != second_role_tokens:
        reasons.append("ANNOTATOR_ROLE_DISAGREEMENT")
    if not numeric_exact:
        reasons.append("ANNOTATOR_NUMERIC_DISAGREEMENT")
    if regions:
        reasons.append("ANNOTATOR_SEGMENT_DISAGREEMENT")
    return AnnotationComparison(
        decision="agreed" if not reasons else "adjudication_required",
        reasons=tuple(reasons),
        metrics={
            "source_id": first["source_id"],
            "first_annotator": first["annotator"],
            "second_annotator": second["annotator"],
            "first_word_count": len(first_tokens),
            "second_word_count": len(second_tokens),
            "token_agreement": round(token_agreement, 4),
            "role_token_agreement": round(role_token_agreement, 4),
            "numeric_exact": numeric_exact,
            "first_numeric_entities": len(first_numbers),
            "second_numeric_entities": len(second_numbers),
            "first_segment_count": len(first.get("segments", [])),
            "second_segment_count": len(second.get("segments", [])),
            "disagreement_region_count": len(regions),
            "disagreement_duration_sec": round(
                sum(float(region["duration_sec"]) for region in regions), 3
            ),
        },
        disagreement_regions=regions,
    )


def build_adjudicated_gold(
    call: dict,
    first: dict,
    second: dict,
    *,
    adjudicator: str,
    segments: object,
) -> dict:
    validate_draft_pair(call, first, second)
    provenances = [first.get("annotation_provenance"), second.get("annotation_provenance")]
    if any(
        not isinstance(provenance, dict)
        or provenance.get("workflow") != "blind_text_and_role_v2"
        or provenance.get("model_candidates_revealed") is not False
        for provenance in provenances
    ):
        raise ValueError(
            "Production adjudication requires two blind drafts with hidden model candidates"
        )
    adjudicator = adjudicator.strip()
    if adjudicator in {first["annotator"], second["annotator"]}:
        raise ValueError("Adjudicator must be distinct from both annotators")
    gold = {
        "schema_version": 2,
        "annotation_guideline_version": first["annotation_guideline_version"],
        "source_id": call["source_id"],
        "annotator": first["annotator"],
        "second_annotator": second["annotator"],
        "adjudicator": adjudicator,
        "review_status": "adjudicated",
        "annotation_provenance": {
            "workflow": "double_blind_text_and_role_v2",
            "independent_drafts": True,
            "presegmented_timestamps": all(
                provenance.get("presegmented_timestamps") is True
                for provenance in provenances
            ),
            "model_candidates_revealed": False,
        },
        "segments": segments,
    }
    validate_gold(gold)
    return gold
