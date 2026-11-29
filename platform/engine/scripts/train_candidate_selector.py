from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path

import numpy as np

from azcall.evaluation import edit_counts, evaluation_words, gold_tokens, prediction_tokens
from azcall.gold_quality import audit_saved_gold
from azcall.owner_gold import normalize_owner_gold
from azcall.quality import normalized_words
from azcall.rover import RoverToken, _align_to_anchor


def _named_directory(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected NAME=DIRECTORY")
    return name.strip(), Path(raw_path.strip()).resolve()


def _gold_rover_tokens(words: list[str]) -> list[RoverToken]:
    return [RoverToken(word, word) for word in words]


def _prediction_rover_tokens(result: dict) -> list[RoverToken]:
    return _gold_rover_tokens(prediction_tokens(result))


@dataclass
class Choice:
    key: tuple[str, ...]
    tokens: list[RoverToken]
    features: np.ndarray
    support_count: int


@dataclass
class Slot:
    choices: list[Choice]
    target_index: int | None
    current_index: int
    left_context: str
    right_context: str
    is_token: bool


@dataclass
class Call:
    call_id: str
    group: str
    reference: list[str]
    anchor_result: dict
    slots: list[Slot]


@dataclass
class WordBigramModel:
    unigram: Counter
    bigram: Counter
    vocabulary_size: int
    smoothing: float = 0.25

    @classmethod
    def train(cls, references: list[list[str]]) -> WordBigramModel:
        unigram = Counter()
        bigram = Counter()
        vocabulary = {"<s>", "</s>"}
        for reference in references:
            sequence = ["<s>", *reference, "</s>"]
            vocabulary.update(sequence)
            unigram.update(sequence[:-1])
            bigram.update(zip(sequence[:-1], sequence[1:]))
        return cls(unigram, bigram, max(1, len(vocabulary)))

    def score(self, slot: Slot, choice: Choice) -> float:
        sequence = [
            slot.left_context or "<s>",
            *choice.key,
            slot.right_context or "</s>",
        ]
        scores = []
        for left, right in zip(sequence[:-1], sequence[1:]):
            numerator = self.bigram[(left, right)] + self.smoothing
            denominator = (
                self.unigram[left] + self.smoothing * self.vocabulary_size
            )
            scores.append(math.log(numerator / denominator))
        return sum(scores) / max(1, len(scores))


_DOMAIN_LINE = re.compile(
    r"^\[[^\]]+\]\s*\|\s*([^|]+?)\s*:\s*\|\s*(.*?)\s*\|\s*$"
)


def _domain_references(
    directory: Path | None, *, excluded_stems: set[str]
) -> tuple[list[list[str]], dict]:
    if directory is None:
        return [], {"file_count": 0, "word_count": 0, "excluded_stems": []}
    references: list[list[str]] = []
    files = []
    for path in sorted(directory.resolve().glob("*.txt")):
        if path.stem in excluded_stems:
            continue
        words: list[str] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            match = _DOMAIN_LINE.match(line.strip())
            if match is None:
                continue
            role = match.group(1).strip().casefold()
            if role not in {"agent", "customer", "operator", "müştəri"}:
                continue
            words.extend(normalized_words(match.group(2)))
        if words:
            references.append(words)
            files.append(path.stem)
    return references, {
        "file_count": len(files),
        "word_count": sum(len(reference) for reference in references),
        "files": files,
        "excluded_stems": sorted(excluded_stems),
    }


def _corpus_signature(directory: Path, call_ids: list[str]) -> str:
    digest = hashlib.sha256()
    for call_id in call_ids:
        result = json.loads((directory / f"{call_id}.json").read_text(encoding="utf-8"))
        normalized = " ".join(prediction_tokens(result))
        digest.update(normalized.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _choice_features(
    *,
    support: set[int],
    model_count: int,
    is_token: bool,
    is_current: bool,
    key: tuple[str, ...],
    acoustic_support: dict[int, float] | None = None,
    pairwise_support_features: bool = False,
) -> np.ndarray:
    base_feature_count = model_count * (
        2 if acoustic_support is not None else 1
    )
    pair_feature_count = (
        model_count * (model_count - 1) // 2
        if pairwise_support_features
        else 0
    )
    special_offset = base_feature_count + pair_feature_count
    features = np.zeros(special_offset + 5, dtype=np.float64)
    for index in support:
        features[index] = 1.0
    if acoustic_support is not None:
        for index, confidence in acoustic_support.items():
            features[model_count + index] = confidence
    if pairwise_support_features:
        pair_offset = base_feature_count
        for pair_index, (left, right) in enumerate(combinations(range(model_count), 2)):
            if left in support and right in support:
                features[pair_offset + pair_index] = 1.0
    if is_token:
        features[special_offset] = float(is_current)
        features[special_offset + 1] = float(not key)
    else:
        features[special_offset + 2] = float(not key)
        features[special_offset + 3] = float(bool(key))
        features[special_offset + 4] = min(len(key), 4) / 4
    return features


def _slot(
    *,
    variants: list[list[RoverToken]],
    target: list[RoverToken],
    current: list[RoverToken],
    model_count: int,
    is_token: bool,
    left_context: str,
    right_context: str,
    variant_confidences: list[float | None] | None = None,
    pairwise_support_features: bool = False,
) -> Slot:
    by_key: dict[tuple[str, ...], dict] = {}
    for model_index, tokens in enumerate(variants):
        key = tuple(token.normalized for token in tokens)
        row = by_key.setdefault(
            key, {"tokens": tokens, "support": set(), "acoustic": {}}
        )
        row["support"].add(model_index)
        if (
            variant_confidences is not None
            and variant_confidences[model_index] is not None
        ):
            row["acoustic"][model_index] = float(
                variant_confidences[model_index]
            )
    current_key = tuple(token.normalized for token in current)
    by_key.setdefault(
        current_key, {"tokens": current, "support": set(), "acoustic": {}}
    )
    target_key = tuple(token.normalized for token in target)
    ordered_keys = [current_key] + sorted(key for key in by_key if key != current_key)
    choices = [
        Choice(
            key=key,
            tokens=list(by_key[key]["tokens"]),
            features=_choice_features(
                support=by_key[key]["support"],
                model_count=model_count,
                is_token=is_token,
                is_current=key == current_key,
                key=key,
                acoustic_support=(
                    by_key[key]["acoustic"]
                    if variant_confidences is not None
                    else None
                ),
                pairwise_support_features=pairwise_support_features,
            ),
            support_count=len(by_key[key]["support"]),
        )
        for key in ordered_keys
    ]
    target_index = next(
        (index for index, choice in enumerate(choices) if choice.key == target_key),
        None,
    )
    return Slot(
        choices=choices,
        target_index=target_index,
        current_index=0,
        left_context=left_context,
        right_context=right_context,
        is_token=is_token,
    )


def _fit(
    slots: list[Slot],
    *,
    l2: float,
    allow_deletions: bool = False,
    epochs: int = 250,
) -> np.ndarray:
    examples = [
        slot
        for slot in slots
        if slot.is_token
        and slot.target_index is not None
        and (
            allow_deletions
            or bool(slot.choices[slot.target_index].key)
        )
    ]
    if not examples:
        raise ValueError("No trainable selector slots")
    dimension = len(examples[0].choices[0].features)
    weights = np.zeros(dimension, dtype=np.float64)
    weights[:-5] = 0.5
    weights[-5] = 0.5
    first = np.zeros_like(weights)
    second = np.zeros_like(weights)
    step = 0
    for epoch in range(epochs):
        gradient = np.zeros_like(weights)
        for slot in examples:
            matrix = np.stack([choice.features for choice in slot.choices])
            scores = matrix @ weights
            scores -= np.max(scores)
            probabilities = np.exp(scores)
            probabilities /= probabilities.sum()
            gradient += probabilities @ matrix
            gradient -= matrix[slot.target_index]
        gradient /= len(examples)
        gradient += l2 * weights / dimension
        step += 1
        first = 0.9 * first + 0.1 * gradient
        second = 0.999 * second + 0.001 * gradient * gradient
        first_hat = first / (1 - 0.9**step)
        second_hat = second / (1 - 0.999**step)
        learning_rate = 0.04 * (0.25 + 0.75 * (1 - epoch / epochs))
        weights -= learning_rate * first_hat / (np.sqrt(second_hat) + 1e-8)
        weights[:-5] = np.clip(weights[:-5], 0.0, 5.0)
        weights[-5:] = np.clip(weights[-5:], -5.0, 5.0)
    return weights


def _character_edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for left_index, left_character in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_character in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1]
                    + int(left_character != right_character),
                )
            )
        previous = current
    return previous[-1]


def _select(
    slot: Slot,
    weights: np.ndarray,
    *,
    min_margin: float,
    min_support: int,
    language_model: WordBigramModel,
    language_weight: float,
    allow_deletions: bool = False,
    minimum_deletion_token_length: int = 1,
    minimum_deletion_support: int = 0,
    minimum_substitution_support: int = 0,
    minimum_substitution_character_distance: int = 0,
) -> list[RoverToken]:
    if not slot.is_token:
        return slot.choices[slot.current_index].tokens
    current = slot.choices[slot.current_index]
    if any(character.isdigit() for token in current.tokens for character in token.text):
        return current.tokens
    scores = [
        float(choice.features @ weights)
        + language_weight * language_model.score(slot, choice)
        for choice in slot.choices
    ]
    alternative_indexes = [
        index
        for index, choice in enumerate(slot.choices)
        if index != slot.current_index
        and (
            bool(choice.key)
            or (
                allow_deletions
                and all(
                    len(token.normalized) >= minimum_deletion_token_length
                    for token in current.tokens
                )
            )
        )
    ]
    if not alternative_indexes:
        return slot.choices[slot.current_index].tokens
    best_score = max(scores[index] for index in alternative_indexes)
    winners = [
        index
        for index in alternative_indexes
        if abs(scores[index] - best_score) < 1e-10
    ]
    selected = winners[0]
    required_support = min_support
    if slot.is_token and not slot.choices[selected].key:
        required_support = max(required_support, minimum_deletion_support)
    if (
        slot.is_token
        and slot.choices[slot.current_index].key
        and slot.choices[selected].key
    ):
        required_support = max(required_support, minimum_substitution_support)
        current_key = slot.choices[slot.current_index].key
        selected_key = slot.choices[selected].key
        if (
            minimum_substitution_character_distance > 0
            and len(current_key) == 1
            and len(selected_key) == 1
            and _character_edit_distance(current_key[0], selected_key[0])
            < minimum_substitution_character_distance
        ):
            selected = slot.current_index
    if (
        best_score - scores[slot.current_index] < min_margin
        or slot.choices[selected].support_count < required_support
    ):
        selected = slot.current_index
    return slot.choices[selected].tokens


def _predict(
    call: Call,
    weights: np.ndarray,
    *,
    min_margin: float,
    min_support: int,
    language_model: WordBigramModel,
    language_weight: float,
    allow_deletions: bool = False,
    minimum_deletion_token_length: int = 1,
    protect_terminal_deletion_run: int = 0,
    minimum_deletion_support: int = 0,
    minimum_substitution_support: int = 0,
    minimum_substitution_character_distance: int = 0,
) -> list[str]:
    output: list[RoverToken] = []
    for slot in call.slots:
        output.extend(
            _select(
                slot,
                weights,
                min_margin=min_margin,
                min_support=min_support,
                language_model=language_model,
                language_weight=language_weight,
                allow_deletions=allow_deletions,
                minimum_deletion_token_length=minimum_deletion_token_length,
                minimum_deletion_support=minimum_deletion_support,
                minimum_substitution_support=minimum_substitution_support,
                minimum_substitution_character_distance=(
                    minimum_substitution_character_distance
                ),
            )
        )
    words = [token.text for token in output]
    if protect_terminal_deletion_run <= 0:
        return words

    anchor = _prediction_rover_tokens(call.anchor_result)
    selected = [RoverToken(word, word) for word in words]
    aligned, gaps = _align_to_anchor(anchor, selected)
    deleted_suffix_length = 0
    for token in reversed(aligned):
        if token is not None:
            break
        deleted_suffix_length += 1
    if deleted_suffix_length < protect_terminal_deletion_run:
        return words

    restored: list[RoverToken] = []
    protected_from = len(anchor) - deleted_suffix_length
    for position in range(len(anchor) + 1):
        restored.extend(gaps.get(position, []))
        if position == len(anchor):
            continue
        token = aligned[position]
        if token is not None:
            restored.append(token)
        elif position >= protected_from:
            restored.append(anchor[position])
    return [token.text for token in restored]


def _error_count(reference: list[str], hypothesis: list[str]) -> int:
    edits = edit_counts(reference, hypothesis)
    return edits.substitutions + edits.deletions + edits.insertions


def _surface_words(words: list[str]) -> list[str]:
    """Render evaluator-internal numeric tokens back to transcript text."""
    return [
        word[4:] if word.startswith("num:") and len(word) > 4 else word
        for word in words
    ]


def _write_prediction(directory: Path, call: Call, words: list[str], model: str) -> None:
    result, applied = _apply_selected_words_to_anchor(call.anchor_result, words)
    result["schema_version"] = 1
    result["benchmark_type"] = "cross_validated_candidate_selector"
    result["provider"] = "local_selector"
    result["model"] = model
    result["transcript"]["name"] = model
    result["transcript"]["model"] = model
    result["selector_provenance"] = {
        "text_source": "source_group_cross_validated_candidate_selector",
        "role_source": "call_anchor",
        "lexical_edit_applied": applied,
        "unsafe_edit_fallback": not applied and words != prediction_tokens(call.anchor_result),
    }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{call.call_id}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _inference_call(
    *,
    raw_call: dict,
    anchor_result: dict,
    candidate_results: list[dict],
    token_slots_only: bool = False,
    pairwise_support_features: bool = False,
) -> Call:
    """Build selector slots for a Gold-free application packet."""
    anchor = _prediction_rover_tokens(anchor_result)
    if not anchor:
        raise ValueError(f"Empty application anchor: {raw_call['call_id']}")
    alignments = []
    gaps = []
    for result in candidate_results:
        candidate = _prediction_rover_tokens(result)
        if candidate:
            aligned, candidate_gaps = _align_to_anchor(anchor, candidate)
        else:
            aligned, candidate_gaps = [None] * len(anchor), {}
        alignments.append(aligned)
        gaps.append(candidate_gaps)

    slots = []
    for position in range(len(anchor) + 1):
        if not token_slots_only:
            slots.append(
                _slot(
                    variants=[candidate.get(position, []) for candidate in gaps],
                    target=[],
                    current=[],
                    model_count=len(candidate_results),
                    is_token=False,
                    left_context=(
                        anchor[position - 1].normalized if position > 0 else ""
                    ),
                    right_context=(
                        anchor[position].normalized if position < len(anchor) else ""
                    ),
                    pairwise_support_features=pairwise_support_features,
                )
            )
        if position == len(anchor):
            continue
        slots.append(
            _slot(
                variants=[
                    [] if aligned[position] is None else [aligned[position]]
                    for aligned in alignments
                ],
                target=[],
                current=[anchor[position]],
                model_count=len(candidate_results),
                is_token=True,
                left_context=(anchor[position - 1].normalized if position > 0 else ""),
                right_context=(
                    anchor[position + 1].normalized
                    if position + 1 < len(anchor)
                    else ""
                ),
                pairwise_support_features=pairwise_support_features,
            )
        )
    return Call(
        call_id=str(raw_call["call_id"]),
        group=str(
            raw_call.get("clip_provenance", {}).get("original_source_id")
            or raw_call["source_id"]
        ),
        reference=[],
        anchor_result=anchor_result,
        slots=slots,
    )


def _apply_selected_words_to_anchor(
    anchor_result: dict, selected_words: list[str]
) -> tuple[dict, bool]:
    """Apply safe lexical edits in-place so timing, roles and numeric surface survive."""
    anchor_tokens = prediction_tokens(anchor_result)
    if selected_words == anchor_tokens:
        return copy.deepcopy(anchor_result), False

    segments = anchor_result.get("transcript", {}).get("segments", [])
    records: list[tuple[int, int | None, int, str]] = []
    raw_tokens: list[str] = []
    raw_token_owners: list[int] = []
    for segment_index, segment in enumerate(segments):
        words = list(segment.get("words", []))
        surfaces = (
            [(word_index, str(word.get("text", ""))) for word_index, word in enumerate(words)]
            if words
            else [(None, word) for word in normalized_words(str(segment.get("text", "")))]
        )
        for virtual_index, (word_index, surface) in enumerate(surfaces):
            normalized = normalized_words(surface)
            if len(normalized) != 1:
                return copy.deepcopy(anchor_result), False
            record_index = len(records)
            records.append((segment_index, word_index, virtual_index, normalized[0]))
            expanded = evaluation_words(normalized[0])
            raw_tokens.extend(expanded)
            raw_token_owners.extend([record_index] * len(expanded))

    internal_to_raw: dict[int, int] = {}
    for tag, anchor_start, anchor_end, raw_start, raw_end in SequenceMatcher(
        a=anchor_tokens, b=raw_tokens, autojunk=False
    ).get_opcodes():
        if tag != "equal":
            continue
        for offset in range(anchor_end - anchor_start):
            internal_to_raw[anchor_start + offset] = raw_start + offset

    replacements: dict[tuple[int, int | None, int], str] = {}
    deletions: set[tuple[int, int | None, int]] = set()
    for tag, anchor_start, anchor_end, selected_start, selected_end in SequenceMatcher(
        a=anchor_tokens, b=selected_words, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            continue
        old = anchor_tokens[anchor_start:anchor_end]
        new = selected_words[selected_start:selected_end]
        if tag not in {"delete", "replace"}:
            return copy.deepcopy(anchor_result), False
        if any(token.startswith("num:") for token in (*old, *new)):
            return copy.deepcopy(anchor_result), False
        raw_token_indexes = [
            internal_to_raw.get(index) for index in range(anchor_start, anchor_end)
        ]
        if any(index is None for index in raw_token_indexes):
            return copy.deepcopy(anchor_result), False
        resolved_token_indexes = [int(index) for index in raw_token_indexes]
        if resolved_token_indexes != list(
            range(
                resolved_token_indexes[0],
                resolved_token_indexes[0] + len(resolved_token_indexes),
            )
        ):
            return copy.deepcopy(anchor_result), False
        record_indexes = list(
            dict.fromkeys(raw_token_owners[index] for index in resolved_token_indexes)
        )
        if any(
            owner in record_indexes
            and raw_index not in resolved_token_indexes
            for raw_index, owner in enumerate(raw_token_owners)
        ):
            return copy.deepcopy(anchor_result), False
        refs = [records[index][:3] for index in record_indexes]
        if tag == "delete":
            deletions.update(refs)
            continue
        if len(new) != len(refs):
            return copy.deepcopy(anchor_result), False
        for ref, replacement in zip(refs, new):
            replacements[ref] = replacement

    rendered = copy.deepcopy(anchor_result)
    rendered_segments = rendered["transcript"]["segments"]
    for segment_index, segment in enumerate(rendered_segments):
        source_words = list(segment.get("words", []))
        if source_words:
            words = []
            for word_index, word in enumerate(source_words):
                ref = (segment_index, word_index, word_index)
                if ref in deletions:
                    continue
                if ref in replacements:
                    word["text"] = replacements[ref]
                    word["normalized"] = replacements[ref]
                    word["alignment"] = "selector_substituted_token"
                    word["probability"] = None
                    word["probability_source"] = None
                words.append(word)
            segment["words"] = words
            segment["text"] = " ".join(
                str(word.get("text", "")) for word in words
            ).strip()
        else:
            surfaces = normalized_words(str(segment.get("text", "")))
            rendered_surfaces = []
            for virtual_index, surface in enumerate(surfaces):
                ref = (segment_index, None, virtual_index)
                if ref in deletions:
                    continue
                rendered_surfaces.append(replacements.get(ref, surface))
            segment["text"] = " ".join(rendered_surfaces).strip()
    rendered_segments[:] = [
        segment for segment in rendered_segments if str(segment.get("text", "")).strip()
    ]
    text_token_index = 0
    for segment in rendered_segments:
        for word in segment.get("words", []):
            word["text_token_index"] = text_token_index
            text_token_index += 1
    rendered["transcript"]["text"] = " ".join(
        str(segment.get("text", "")).strip() for segment in rendered_segments
    ).strip()
    if prediction_tokens(rendered) != selected_words:
        return copy.deepcopy(anchor_result), False
    return rendered, True


def _write_role_fused_prediction(
    directory: Path,
    call: Call,
    words: list[str],
    model: str,
) -> None:
    result, applied = _apply_selected_words_to_anchor(call.anchor_result, words)
    result["schema_version"] = 1
    result["benchmark_type"] = "frozen_candidate_selector_with_anchor_roles"
    result["provider"] = "local_selector"
    result["model"] = model
    result["transcript"]["name"] = model
    result["transcript"]["model"] = model
    result["selector_provenance"] = {
        "text_source": "frozen_targeted_owner_gold_selector",
        "role_source": "application_anchor",
        "gold_used_from_application_packet": False,
        "lexical_edit_applied": applied,
        "unsafe_edit_fallback": not applied and words != prediction_tokens(call.anchor_result),
    }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{call.call_id}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a Gold-calibrated, source-group cross-validated candidate selector"
    )
    parser.add_argument("packet")
    parser.add_argument("--anchor-dir", required=True)
    parser.add_argument("--owner-reviewer", default="reviewer-a")
    parser.add_argument(
        "--include-revealed",
        action="store_true",
        help="Use quality-ready owner Gold revealed for training, never application Gold",
    )
    parser.add_argument(
        "--acoustic-scores",
        help="Optional score_ctc_candidates.py schema-v2 report",
    )
    parser.add_argument(
        "--candidate-set", action="append", type=_named_directory, required=True
    )
    parser.add_argument("--l2", nargs="+", type=float, default=[0.01, 0.1, 1.0, 5.0])
    parser.add_argument(
        "--min-margin", nargs="+", type=float, default=[0.0, 0.1, 0.2, 0.4, 0.8]
    )
    parser.add_argument("--min-support", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument(
        "--allow-deletions",
        action="store_true",
        help=(
            "Permit a source-group-validated selector to remove a non-numeric "
            "anchor token when candidate omission support passes the same margin "
            "and held-out improvement gates"
        ),
    )
    parser.add_argument(
        "--token-slots-only",
        action="store_true",
        help=(
            "Train and apply only edits aligned to existing anchor tokens, "
            "matching the insertion-disabled production selector"
        ),
    )
    parser.add_argument(
        "--pairwise-support-features",
        action="store_true",
        help=(
            "Learn interactions between candidate pairs that agree on the same "
            "aligned token; disabled by default to preserve the production model"
        ),
    )
    parser.add_argument(
        "--minimum-deletion-token-length",
        type=int,
        default=1,
        help=(
            "Keep shorter anchor tokens even when deletion is enabled; 2 protects "
            "single-letter product/model tokens"
        ),
    )
    parser.add_argument(
        "--protect-terminal-deletion-run",
        type=int,
        default=0,
        help=(
            "Restore an anchor-ending deletion run of at least this many tokens; "
            "0 disables the guard"
        ),
    )
    parser.add_argument(
        "--minimum-substitution-support",
        type=int,
        default=0,
        help=(
            "Require at least this many candidates for a non-empty token "
            "replacement; 0 reuses --min-support"
        ),
    )
    parser.add_argument(
        "--minimum-substitution-character-distance",
        type=int,
        default=0,
        help=(
            "Keep the anchor for single-token spelling variants closer than "
            "this character edit distance; 0 disables the guard"
        ),
    )
    parser.add_argument(
        "--minimum-deletion-support",
        type=int,
        default=0,
        help=(
            "Require at least this many candidates to omit an anchor token; "
            "0 reuses --min-support"
        ),
    )
    parser.add_argument(
        "--language-weight", nargs="+", type=float, default=[0.0, 0.05, 0.1, 0.2, 0.4]
    )
    parser.add_argument(
        "--domain-transcript-dir",
        help="Independent timestamped call transcripts used only for language scoring",
    )
    parser.add_argument(
        "--exclude-domain-stem",
        action="append",
        default=[],
        help="Exclude an audio duplicate from the weak domain corpus (repeatable)",
    )
    parser.add_argument("--output-dir")
    parser.add_argument("--report-output")
    parser.add_argument(
        "--apply-packet",
        help="Optional Gold-free packet on which to apply the frozen global selector",
    )
    parser.add_argument(
        "--apply-anchor-dir",
        help="Anchor predictions for --apply-packet",
    )
    parser.add_argument(
        "--apply-candidate-set",
        action="append",
        type=_named_directory,
        default=[],
        help="NAME=DIRECTORY candidates for --apply-packet; names/order must match training",
    )
    parser.add_argument(
        "--apply-call",
        action="append",
        default=[],
        help="Limit Gold-free application to this call id (repeatable)",
    )
    args = parser.parse_args()
    if args.minimum_deletion_token_length <= 0:
        parser.error("--minimum-deletion-token-length must be positive")
    if args.protect_terminal_deletion_run < 0:
        parser.error("--protect-terminal-deletion-run cannot be negative")
    if args.minimum_substitution_support < 0:
        parser.error("--minimum-substitution-support cannot be negative")
    if args.minimum_substitution_character_distance < 0:
        parser.error("--minimum-substitution-character-distance cannot be negative")
    if args.minimum_deletion_support < 0:
        parser.error("--minimum-deletion-support cannot be negative")

    packet = Path(args.packet).resolve()
    anchor_root = Path(args.anchor_dir).resolve()
    output_root = Path(args.output_dir).resolve() if args.output_dir else None
    tasks = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))["calls"]
    draft_gold_root = packet / "gold" / "drafts" / args.owner_reviewer
    owner_reviewed_root = packet / "gold" / "owner-reviewed" / args.owner_reviewer
    use_owner_drafts = draft_gold_root.is_dir()
    if use_owner_drafts:
        quality = audit_saved_gold(packet, annotator=args.owner_reviewer)
        readiness = (
            "ready_for_training_review_call_ids"
            if args.include_revealed
            else "ready_for_blind_evaluation_review_call_ids"
        )
        eligible = set(quality[readiness])
        tasks = [call for call in tasks if str(call["call_id"]) in eligible]
        if not tasks:
            raise ValueError("No quality-ready owner Gold calls are available")
    call_ids = [str(call["call_id"]) for call in tasks]
    domain_references, domain_corpus = _domain_references(
        Path(args.domain_transcript_dir) if args.domain_transcript_dir else None,
        excluded_stems=set(args.exclude_domain_stem),
    )
    acoustic_by_call = None
    if args.acoustic_scores:
        acoustic_report = json.loads(
            Path(args.acoustic_scores).read_text(encoding="utf-8")
        )
        if int(acoustic_report.get("schema_version", 0)) < 2:
            raise ValueError("Acoustic report must contain word-level schema-v2 scores")
        acoustic_names = list(acoustic_report.get("candidate_names", []))
        acoustic_by_call = {
            str(row["call_id"]): row["word_scores"]
            for row in acoustic_report.get("calls", [])
        }

    unique_candidates = []
    signatures = set()
    for name, directory in args.candidate_set:
        signature = _corpus_signature(directory, call_ids)
        if signature in signatures:
            continue
        signatures.add(signature)
        unique_candidates.append((name, directory))
    names = [name for name, _directory in unique_candidates]
    if acoustic_by_call is not None and names != acoustic_names:
        raise ValueError("Candidate order does not match acoustic score report")

    calls: list[Call] = []
    for raw_call in tasks:
        call_id = str(raw_call["call_id"])
        gold_path = (
            draft_gold_root / f"{call_id}.json"
            if use_owner_drafts
            else owner_reviewed_root / f"{call_id}.json"
        )
        gold = json.loads(gold_path.read_text(encoding="utf-8"))
        if use_owner_drafts:
            gold, _normalization_audit = normalize_owner_gold(
                gold, allow_revealed_for_training=args.include_revealed
            )
        reference = gold_tokens(gold)
        anchor_result = json.loads(
            (anchor_root / f"{call_id}.json").read_text(encoding="utf-8")
        )
        anchor = _prediction_rover_tokens(anchor_result)
        aligned_gold, gold_gaps = _align_to_anchor(anchor, _gold_rover_tokens(reference))
        alignments = []
        gaps = []
        confidence_alignments = []
        for name, directory in unique_candidates:
            result = json.loads(
                (directory / f"{call_id}.json").read_text(encoding="utf-8")
            )
            candidate = _prediction_rover_tokens(result)
            candidate_confidences = (
                list(acoustic_by_call[call_id][name])
                if acoustic_by_call is not None
                else None
            )
            if (
                candidate_confidences is not None
                and len(candidate_confidences) != len(candidate)
            ):
                raise ValueError(
                    f"{call_id}/{name}: acoustic scores do not match tokens"
                )
            if candidate:
                aligned, candidate_gaps = _align_to_anchor(anchor, candidate)
                if candidate_confidences is not None:
                    indexed_candidate = [
                        RoverToken(str(index), token.normalized)
                        for index, token in enumerate(candidate)
                    ]
                    indexed_anchor = [
                        RoverToken(str(index), token.normalized)
                        for index, token in enumerate(anchor)
                    ]
                    aligned_indexes, _index_gaps = _align_to_anchor(
                        indexed_anchor, indexed_candidate
                    )
                    confidence_alignments.append(
                        [
                            None
                            if index is None
                            else candidate_confidences[int(index.text)]
                            for index in aligned_indexes
                        ]
                    )
            else:
                aligned, candidate_gaps = [None] * len(anchor), {}
                if candidate_confidences is not None:
                    confidence_alignments.append([None] * len(anchor))
            alignments.append(aligned)
            gaps.append(candidate_gaps)

        slots = []
        for position in range(len(anchor) + 1):
            if not args.token_slots_only:
                slots.append(
                    _slot(
                        variants=[candidate.get(position, []) for candidate in gaps],
                        target=gold_gaps.get(position, []),
                        current=[],
                        model_count=len(names),
                        is_token=False,
                        left_context=(
                            anchor[position - 1].normalized if position > 0 else ""
                        ),
                        right_context=(
                            anchor[position].normalized if position < len(anchor) else ""
                        ),
                        variant_confidences=(
                            [None] * len(names)
                            if acoustic_by_call is not None
                            else None
                        ),
                        pairwise_support_features=args.pairwise_support_features,
                    ),
                )
            if position == len(anchor):
                continue
            slots.append(
                _slot(
                    variants=[
                        [] if aligned[position] is None else [aligned[position]]
                        for aligned in alignments
                    ],
                    target=[] if aligned_gold[position] is None else [aligned_gold[position]],
                    current=[anchor[position]],
                    model_count=len(names),
                    is_token=True,
                    left_context=(
                        anchor[position - 1].normalized if position > 0 else ""
                    ),
                    right_context=(
                        anchor[position + 1].normalized
                        if position + 1 < len(anchor)
                        else ""
                    ),
                    variant_confidences=(
                        [row[position] for row in confidence_alignments]
                        if acoustic_by_call is not None
                        else None
                    ),
                    pairwise_support_features=args.pairwise_support_features,
                )
            )
        calls.append(
            Call(
                call_id=call_id,
                group=str(
                    raw_call.get("clip_provenance", {}).get("original_source_id")
                    or raw_call["source_id"]
                ),
                reference=reference,
                anchor_result=anchor_result,
                slots=slots,
            )
        )

    groups = sorted({call.group for call in calls})
    reference_words = sum(len(call.reference) for call in calls)
    baseline_errors = sum(
        _error_count(call.reference, prediction_tokens(call.anchor_result))
        for call in calls
    )
    configuration_rows = []
    fold_predictions: dict[tuple[float, float, int, float], dict[str, list[str]]] = {}
    for l2 in args.l2:
        configurations = [
            (l2, margin, support, language_weight)
            for margin in args.min_margin
            for support in args.min_support
            for language_weight in args.language_weight
        ]
        errors_by_configuration = {config: 0 for config in configurations}
        changes_by_configuration = {config: 0 for config in configurations}
        predictions_by_configuration = {config: {} for config in configurations}
        folds_by_configuration = {config: [] for config in configurations}
        for group in groups:
            train_slots = [
                slot for call in calls if call.group != group for slot in call.slots
            ]
            weights = _fit(
                train_slots,
                l2=l2,
                allow_deletions=args.allow_deletions,
            )
            test_calls = [call for call in calls if call.group == group]
            fold_baseline_errors = sum(
                _error_count(
                    call.reference,
                    prediction_tokens(call.anchor_result),
                )
                for call in test_calls
            )
            language_model = WordBigramModel.train(
                [
                    *domain_references,
                    *(call.reference for call in calls if call.group != group),
                ]
            )
            for config in configurations:
                _config_l2, margin, support, language_weight = config
                fold_errors = 0
                fold_changes = 0
                for call in test_calls:
                    hypothesis = _predict(
                        call,
                        weights,
                        min_margin=margin,
                        min_support=support,
                        language_model=language_model,
                        language_weight=language_weight,
                        allow_deletions=args.allow_deletions,
                        minimum_deletion_token_length=args.minimum_deletion_token_length,
                        protect_terminal_deletion_run=args.protect_terminal_deletion_run,
                        minimum_deletion_support=args.minimum_deletion_support,
                        minimum_substitution_support=args.minimum_substitution_support,
                        minimum_substitution_character_distance=args.minimum_substitution_character_distance,
                    )
                    predictions_by_configuration[config][call.call_id] = hypothesis
                    fold_errors += _error_count(call.reference, hypothesis)
                    fold_changes += _error_count(
                        prediction_tokens(call.anchor_result), hypothesis
                    )
                errors_by_configuration[config] += fold_errors
                changes_by_configuration[config] += fold_changes
                folds_by_configuration[config].append(
                    {
                        "group": group,
                        "call_ids": [call.call_id for call in test_calls],
                        "baseline_errors": fold_baseline_errors,
                        "errors": fold_errors,
                        "improvement": fold_baseline_errors - fold_errors,
                        "change_count": fold_changes,
                        "net_improvement_per_change": round(
                            (fold_baseline_errors - fold_errors)
                            / max(1, fold_changes),
                            6,
                        ),
                    }
                )
        for config in configurations:
            _config_l2, margin, support, language_weight = config
            fold_predictions[config] = predictions_by_configuration[config]
            folds = folds_by_configuration[config]
            heldout_improvement = baseline_errors - errors_by_configuration[config]
            heldout_changes = changes_by_configuration[config]
            configuration_rows.append(
                {
                    "l2": l2,
                    "min_margin": margin,
                    "min_support": support,
                    "language_weight": language_weight,
                    "held_out_errors": errors_by_configuration[config],
                    "held_out_change_count": heldout_changes,
                    "net_improvement_per_change": round(
                        heldout_improvement / max(1, heldout_changes), 6
                    ),
                    "micro_word_accuracy": round(
                        1 - errors_by_configuration[config] / reference_words, 4
                    ),
                    "harmed_source_group_count": sum(
                        int(fold["improvement"] < 0) for fold in folds
                    ),
                    "improved_source_group_count": sum(
                        int(fold["improvement"] > 0) for fold in folds
                    ),
                    "folds": folds,
                }
            )

    best_learned = min(
        configuration_rows,
        key=lambda row: (
            row["held_out_errors"],
            row["harmed_source_group_count"],
            -row["min_margin"],
            -row["min_support"],
            row["language_weight"],
            row["l2"],
        ),
    )
    safe_rows = [
        row
        for row in configuration_rows
        if int(row["harmed_source_group_count"]) == 0
        and float(row["net_improvement_per_change"]) >= 0.5
    ]
    best = (
        min(
            safe_rows,
            key=lambda row: (
                row["held_out_errors"],
                -row["improved_source_group_count"],
                -row["min_margin"],
                -row["min_support"],
                row["language_weight"],
                row["l2"],
            ),
        )
        if safe_rows
        else best_learned
    )
    best_l2 = float(best["l2"])
    best_margin = float(best["min_margin"])
    best_support = int(best["min_support"])
    best_language_weight = float(best["language_weight"])
    best_key = (best_l2, best_margin, best_support, best_language_weight)
    heldout_improvement = baseline_errors - int(best["held_out_errors"])
    required_heldout_improvement = max(3, math.ceil(reference_words * 0.01))
    learned_route_improves_holdout = (
        heldout_improvement >= required_heldout_improvement
        and bool(safe_rows)
        and int(best["harmed_source_group_count"]) == 0
        and int(best["improved_source_group_count"]) >= 2
        and float(best["net_improvement_per_change"]) >= 0.5
    )
    global_weights = _fit(
        [slot for call in calls for slot in call.slots],
        l2=best_l2,
        allow_deletions=args.allow_deletions,
    )
    global_language_model = WordBigramModel.train(
        [*domain_references, *(call.reference for call in calls)]
    )
    global_errors = sum(
        _error_count(
            call.reference,
            _predict(
                call,
                global_weights,
                min_margin=best_margin,
                min_support=best_support,
                language_model=global_language_model,
                language_weight=best_language_weight,
                allow_deletions=args.allow_deletions,
                minimum_deletion_token_length=args.minimum_deletion_token_length,
                protect_terminal_deletion_run=args.protect_terminal_deletion_run,
                minimum_deletion_support=args.minimum_deletion_support,
                minimum_substitution_support=args.minimum_substitution_support,
                minimum_substitution_character_distance=args.minimum_substitution_character_distance,
            ),
        )
        for call in calls
    )
    if output_root is not None:
        cross_validated = output_root / "cross-validated"
        best_learned_cross_validated = (
            output_root / "best-learned-cross-validated-diagnostic"
        )
        global_fit = output_root / "global-fit"
        best_learned_key = (
            float(best_learned["l2"]),
            float(best_learned["min_margin"]),
            int(best_learned["min_support"]),
            float(best_learned["language_weight"]),
        )
        for call in calls:
            selected_words = (
                fold_predictions[best_key][call.call_id]
                if learned_route_improves_holdout
                else prediction_tokens(call.anchor_result)
            )
            _write_prediction(
                cross_validated,
                call,
                selected_words,
                (
                    "local/cross-validated-candidate-selector-v1"
                    if learned_route_improves_holdout
                    else "local/candidate-selector-anchor-fallback-v1"
                ),
            )
            _write_prediction(
                best_learned_cross_validated,
                call,
                fold_predictions[best_learned_key][call.call_id],
                "local/best-learned-cross-validated-selector-diagnostic-v1",
            )
            _write_prediction(
                global_fit,
                call,
                _predict(
                    call,
                    global_weights,
                    min_margin=best_margin,
                    min_support=best_support,
                    language_model=global_language_model,
                    language_weight=best_language_weight,
                    allow_deletions=args.allow_deletions,
                    minimum_deletion_token_length=args.minimum_deletion_token_length,
                    protect_terminal_deletion_run=args.protect_terminal_deletion_run,
                    minimum_deletion_support=args.minimum_deletion_support,
                    minimum_substitution_support=args.minimum_substitution_support,
                    minimum_substitution_character_distance=args.minimum_substitution_character_distance,
                ),
                "local/global-fit-candidate-selector-v1",
            )

    ranked_weights = sorted(
        zip(names, global_weights[: len(names)]), key=lambda row: row[1], reverse=True
    )
    acoustic_weights = (
        sorted(
            zip(names, global_weights[len(names) : 2 * len(names)]),
            key=lambda row: row[1],
            reverse=True,
        )
        if acoustic_by_call is not None
        else []
    )
    pairwise_offset = len(names) * (2 if acoustic_by_call is not None else 1)
    pairwise_weights = (
        sorted(
            (
                {
                    "candidates": [names[left], names[right]],
                    "weight": round(float(global_weights[pairwise_offset + index]), 6),
                }
                for index, (left, right) in enumerate(
                    combinations(range(len(names)), 2)
                )
            ),
            key=lambda row: abs(float(row["weight"])),
            reverse=True,
        )
        if args.pairwise_support_features
        else []
    )
    report = {
        "candidate_count_before_deduplication": len(args.candidate_set),
        "candidate_count": len(names),
        "token_slots_only": args.token_slots_only,
        "pairwise_support_features": args.pairwise_support_features,
        "allow_deletions": args.allow_deletions,
        "minimum_deletion_token_length": args.minimum_deletion_token_length,
        "protect_terminal_deletion_run": args.protect_terminal_deletion_run,
        "minimum_deletion_support": args.minimum_deletion_support,
        "minimum_substitution_support": args.minimum_substitution_support,
        "minimum_substitution_character_distance": args.minimum_substitution_character_distance,
        "domain_corpus": domain_corpus,
        "reference_words": reference_words,
        "cross_validation": configuration_rows,
        "baseline": {
            "errors": baseline_errors,
            "micro_word_accuracy": round(1 - baseline_errors / reference_words, 4),
        },
        "selection_decision": (
            "learned_selector"
            if learned_route_improves_holdout
            else "anchor_baseline"
        ),
        "heldout_improvement": heldout_improvement,
        "harmed_source_group_count": int(best["harmed_source_group_count"]),
        "improved_source_group_count": int(best["improved_source_group_count"]),
        "source_safe_configuration_available": bool(safe_rows),
        "selected_heldout_change_count": int(best["held_out_change_count"]),
        "selected_net_improvement_per_change": float(
            best["net_improvement_per_change"]
        ),
        "required_heldout_improvement": required_heldout_improvement,
        "selected_l2": best_l2 if learned_route_improves_holdout else None,
        "selected_min_margin": (
            best_margin if learned_route_improves_holdout else None
        ),
        "selected_min_support": (
            best_support if learned_route_improves_holdout else None
        ),
        "selected_language_weight": (
            best_language_weight if learned_route_improves_holdout else None
        ),
        "selected_held_out_errors": (
            best["held_out_errors"]
            if learned_route_improves_holdout
            else baseline_errors
        ),
        "selected_held_out_micro_word_accuracy": round(
            1
            - (
                best["held_out_errors"]
                if learned_route_improves_holdout
                else baseline_errors
            )
            / reference_words,
            4,
        ),
        "best_learned_configuration": {
            "l2": float(best_learned["l2"]),
            "min_margin": float(best_learned["min_margin"]),
            "min_support": int(best_learned["min_support"]),
            "language_weight": float(best_learned["language_weight"]),
            "held_out_errors": int(best_learned["held_out_errors"]),
            "micro_word_accuracy": best_learned["micro_word_accuracy"],
            "held_out_change_count": int(best_learned["held_out_change_count"]),
            "net_improvement_per_change": float(
                best_learned["net_improvement_per_change"]
            ),
            "harmed_source_group_count": int(
                best_learned["harmed_source_group_count"]
            ),
            "improved_source_group_count": int(
                best_learned["improved_source_group_count"]
            ),
        },
        "best_source_safe_configuration": (
            {
                "l2": best_l2,
                "min_margin": best_margin,
                "min_support": best_support,
                "language_weight": best_language_weight,
                "held_out_errors": best["held_out_errors"],
                "micro_word_accuracy": best["micro_word_accuracy"],
                "held_out_change_count": int(best["held_out_change_count"]),
                "net_improvement_per_change": float(
                    best["net_improvement_per_change"]
                ),
                "harmed_source_group_count": int(
                    best["harmed_source_group_count"]
                ),
                "improved_source_group_count": int(
                    best["improved_source_group_count"]
                ),
            }
            if safe_rows
            else None
        ),
        "safety_policy": {
            "minimum_heldout_error_reduction": required_heldout_improvement,
            "maximum_harmed_source_groups": 0,
            "minimum_improved_source_groups": 2,
            "minimum_net_improvement_per_change": 0.5,
            "numeric_anchor_tokens_protected": True,
        },
        "global_fit": {
            "errors": global_errors,
            "micro_word_accuracy": round(1 - global_errors / reference_words, 4),
        },
        "global_provider_weights": [
            {"candidate": name, "weight": round(float(weight), 6)}
            for name, weight in ranked_weights
        ],
        "global_acoustic_weights": [
            {"candidate": name, "weight": round(float(weight), 6)}
            for name, weight in acoustic_weights
        ],
        "global_pairwise_weights": pairwise_weights,
        "global_special_weights": {
            "token_current": round(float(global_weights[-5]), 6),
            "token_null": round(float(global_weights[-4]), 6),
            "gap_empty": round(float(global_weights[-3]), 6),
            "gap_nonempty": round(float(global_weights[-2]), 6),
            "gap_length": round(float(global_weights[-1]), 6),
        },
    }
    application_arguments = bool(
        args.apply_packet
        or args.apply_anchor_dir
        or args.apply_candidate_set
        or args.apply_call
    )
    if application_arguments:
        if not (
            args.apply_packet
            and args.apply_anchor_dir
            and args.apply_candidate_set
            and output_root is not None
        ):
            raise ValueError(
                "--apply-packet, --apply-anchor-dir, --apply-candidate-set and "
                "--output-dir are required together"
            )
        apply_names = [name for name, _directory in args.apply_candidate_set]
        if apply_names != names:
            raise ValueError(
                "Application candidate names/order must match the training candidates"
            )
        apply_packet = Path(args.apply_packet).resolve()
        apply_anchor_root = Path(args.apply_anchor_dir).resolve()
        apply_tasks = json.loads(
            (apply_packet / "tasks.json").read_text(encoding="utf-8")
        )["calls"]
        if args.apply_call:
            requested_apply_calls = set(args.apply_call)
            known_apply_calls = {str(call["call_id"]) for call in apply_tasks}
            unknown_apply_calls = sorted(requested_apply_calls - known_apply_calls)
            if unknown_apply_calls:
                raise ValueError(
                    f"Unknown application calls: {unknown_apply_calls}"
                )
            apply_tasks = [
                call
                for call in apply_tasks
                if str(call["call_id"]) in requested_apply_calls
            ]
        applied_root = output_root / "applied"
        applied_call_ids = []
        for raw_call in apply_tasks:
            call_id = str(raw_call["call_id"])
            source_id = str(raw_call["source_id"])
            anchor_result = json.loads(
                (apply_anchor_root / f"{call_id}.json").read_text(encoding="utf-8")
            )
            if str(anchor_result.get("source_id") or "") != source_id:
                raise ValueError(f"Application anchor source_id mismatch: {call_id}")
            candidate_results = []
            for name, directory in args.apply_candidate_set:
                result = json.loads(
                    (directory / f"{call_id}.json").read_text(encoding="utf-8")
                )
                if str(result.get("source_id") or "") != source_id:
                    raise ValueError(
                        f"Application candidate source_id mismatch for {name}: {call_id}"
                    )
                candidate_results.append(result)
            call = _inference_call(
                raw_call=raw_call,
                anchor_result=anchor_result,
                candidate_results=candidate_results,
                token_slots_only=args.token_slots_only,
                pairwise_support_features=args.pairwise_support_features,
            )
            if learned_route_improves_holdout:
                selected_words = _predict(
                    call,
                    global_weights,
                    min_margin=best_margin,
                    min_support=best_support,
                    language_model=global_language_model,
                    language_weight=best_language_weight,
                    allow_deletions=args.allow_deletions,
                    minimum_deletion_token_length=args.minimum_deletion_token_length,
                    protect_terminal_deletion_run=args.protect_terminal_deletion_run,
                    minimum_deletion_support=args.minimum_deletion_support,
                    minimum_substitution_support=args.minimum_substitution_support,
                    minimum_substitution_character_distance=args.minimum_substitution_character_distance,
                )
                _write_role_fused_prediction(
                    applied_root,
                    call,
                    selected_words,
                    "local/frozen-targeted-gold-candidate-selector-v1",
                )
            else:
                fallback = copy.deepcopy(anchor_result)
                fallback["selector_provenance"] = {
                    "decision": "anchor_fallback",
                    "heldout_improvement": heldout_improvement,
                    "required_heldout_improvement": required_heldout_improvement,
                    "gold_used_from_application_packet": False,
                }
                applied_root.mkdir(parents=True, exist_ok=True)
                (applied_root / f"{call.call_id}.json").write_text(
                    json.dumps(fallback, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            applied_call_ids.append(call_id)
        report["application"] = {
            "packet": str(apply_packet),
            "anchor_dir": str(apply_anchor_root),
            "candidate_names": apply_names,
            "output_dir": str(applied_root),
            "call_count": len(applied_call_ids),
            "call_ids": applied_call_ids,
            "application_gold_used": False,
            "roles_and_timing_source": "application_anchor",
        }
    serialized = json.dumps(report, ensure_ascii=True, indent=2)
    if args.report_output:
        report_path = Path(args.report_output).resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(serialized, encoding="utf-8")
        print(
            json.dumps(
                {
                    "report": str(report_path),
                    "candidate_count": report["candidate_count"],
                    "reference_words": report["reference_words"],
                    "selected_held_out_errors": report[
                        "selected_held_out_errors"
                    ],
                    "selected_held_out_micro_word_accuracy": report[
                        "selected_held_out_micro_word_accuracy"
                    ],
                    "global_fit": report["global_fit"],
                },
                ensure_ascii=True,
                indent=2,
            )
        )
    else:
        print(serialized)


if __name__ == "__main__":
    main()
