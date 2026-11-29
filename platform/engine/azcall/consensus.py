from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher

from .evaluation import edit_counts, numeric_entities, prediction_tokens


@dataclass(frozen=True, slots=True)
class ConsensusThresholds:
    min_token_agreement: float = 0.82
    min_role_token_agreement: float = 0.78
    max_word_count_delta_ratio: float = 0.15
    require_numeric_exact: bool = True


@dataclass(frozen=True, slots=True)
class ConsensusReport:
    decision: str
    reasons: tuple[str, ...]
    metrics: dict[str, float | int | bool | str]
    thresholds: ConsensusThresholds

    def to_dict(self) -> dict:
        return {
            "decision": self.decision,
            "reasons": list(self.reasons),
            "metrics": self.metrics,
            "thresholds": asdict(self.thresholds),
        }


@dataclass(frozen=True, slots=True)
class RoleConsensusReport:
    decision: str
    reasons: tuple[str, ...]
    selected_role_mapping: dict[str, str]
    metrics: dict[str, float | int | bool | str]

    def to_dict(self) -> dict:
        return {
            "decision": self.decision,
            "reasons": list(self.reasons),
            "selected_role_mapping": self.selected_role_mapping,
            "metrics": self.metrics,
        }


def _decision(prediction: dict) -> str:
    return str(prediction.get("quality", {}).get("decision", "unknown"))


def evaluate_consensus(
    primary: dict,
    secondary: dict,
    thresholds: ConsensusThresholds | None = None,
) -> ConsensusReport:
    """Compare two local ASR results without returning transcript content."""
    thresholds = thresholds or ConsensusThresholds()
    primary_source = str(primary.get("source_id", ""))
    secondary_source = str(secondary.get("source_id", ""))
    if not primary_source or primary_source != secondary_source:
        raise ValueError("Consensus inputs must have the same non-empty source_id")

    primary_tokens = prediction_tokens(primary)
    secondary_tokens = prediction_tokens(secondary)
    primary_role_tokens = prediction_tokens(primary, speaker_aware=True)
    secondary_role_tokens = prediction_tokens(secondary, speaker_aware=True)
    primary_numbers = numeric_entities(primary_tokens)
    secondary_numbers = numeric_entities(secondary_tokens)

    token_agreement = SequenceMatcher(
        None, primary_tokens, secondary_tokens, autojunk=False
    ).ratio()
    role_token_agreement = SequenceMatcher(
        None, primary_role_tokens, secondary_role_tokens, autojunk=False
    ).ratio()
    numeric_edits = edit_counts(primary_numbers, secondary_numbers)
    numeric_exact = primary_numbers == secondary_numbers
    word_count_delta_ratio = abs(len(primary_tokens) - len(secondary_tokens)) / max(
        len(primary_tokens), 1
    )

    primary_decision = _decision(primary)
    secondary_decision = _decision(secondary)
    reasons: list[str] = []
    if primary_decision != "accepted":
        reasons.append("PRIMARY_NOT_ACCEPTED")
    if secondary_decision != "accepted":
        reasons.append("SECONDARY_NOT_ACCEPTED")
    if token_agreement < thresholds.min_token_agreement:
        reasons.append("TOKEN_DISAGREEMENT")
    if role_token_agreement < thresholds.min_role_token_agreement:
        reasons.append("ROLE_TOKEN_DISAGREEMENT")
    if word_count_delta_ratio > thresholds.max_word_count_delta_ratio:
        reasons.append("WORD_COUNT_DISAGREEMENT")
    if thresholds.require_numeric_exact and not numeric_exact:
        reasons.append("NUMERIC_DISAGREEMENT")

    metrics: dict[str, float | int | bool | str] = {
        "source_id": primary_source,
        "primary_decision": primary_decision,
        "secondary_decision": secondary_decision,
        "primary_word_count": len(primary_tokens),
        "secondary_word_count": len(secondary_tokens),
        "word_count_delta_ratio": round(word_count_delta_ratio, 4),
        "token_agreement": round(token_agreement, 4),
        "role_token_agreement": round(role_token_agreement, 4),
        "primary_numeric_entities": len(primary_numbers),
        "secondary_numeric_entities": len(secondary_numbers),
        "numeric_exact": numeric_exact,
        "numeric_error_rate": round(numeric_edits.rate, 4),
    }
    return ConsensusReport(
        decision="accepted" if not reasons else "review_required",
        reasons=tuple(reasons),
        metrics=metrics,
        thresholds=thresholds,
    )


def evaluate_role_consensus(
    predictions: dict[str, dict],
    *,
    min_agreeing_models: int = 2,
    min_mean_confidence: float = 0.75,
) -> RoleConsensusReport:
    """Select an operator/customer mapping by fail-closed model majority."""
    if len(predictions) < 2:
        raise ValueError("At least two predictions are required")
    source_ids = {str(item.get("source_id", "")) for item in predictions.values()}
    if "" in source_ids or len(source_ids) != 1:
        raise ValueError("All predictions must have the same non-empty source_id")

    canonical: dict[str, tuple[tuple[int, str], ...]] = {}
    confidences: dict[str, float] = {}
    speaker_sets: set[tuple[int, ...]] = set()
    for name, prediction in predictions.items():
        raw_mapping = prediction.get("role_mapping", {})
        mapping = tuple(
            sorted((int(speaker), str(role)) for speaker, role in raw_mapping.items())
        )
        if not mapping or any(role not in {"operator", "customer"} for _, role in mapping):
            raise ValueError(f"Prediction {name} has an invalid role_mapping")
        canonical[name] = mapping
        speaker_sets.add(tuple(speaker for speaker, _ in mapping))
        confidences[name] = float(prediction.get("role_confidence", 0.0))
    if len(speaker_sets) != 1:
        raise ValueError("Predictions do not contain the same diarized speakers")

    counts = Counter(canonical.values())
    ranked = counts.most_common()
    selected, agreeing_count = ranked[0]
    tied = len(ranked) > 1 and ranked[1][1] == agreeing_count
    agreeing_models = [name for name, mapping in canonical.items() if mapping == selected]
    mean_confidence = sum(confidences[name] for name in agreeing_models) / max(
        len(agreeing_models), 1
    )

    reasons: list[str] = []
    if tied:
        reasons.append("ROLE_MAPPING_TIE")
    if agreeing_count < min_agreeing_models:
        reasons.append("INSUFFICIENT_ROLE_MODEL_AGREEMENT")
    if mean_confidence < min_mean_confidence:
        reasons.append("LOW_ROLE_CONFIDENCE")

    return RoleConsensusReport(
        decision="accepted" if not reasons else "review_required",
        reasons=tuple(reasons),
        selected_role_mapping={str(speaker): role for speaker, role in selected},
        metrics={
            "source_id": next(iter(source_ids)),
            "model_count": len(predictions),
            "agreeing_models": agreeing_count,
            "agreement_ratio": round(agreeing_count / len(predictions), 4),
            "mean_agreeing_role_confidence": round(mean_confidence, 4),
            "mapping_variants": len(counts),
            "min_agreeing_models": min_agreeing_models,
            "min_mean_confidence": min_mean_confidence,
        },
    )
