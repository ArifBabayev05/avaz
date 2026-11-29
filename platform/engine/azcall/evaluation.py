from __future__ import annotations

import re
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

from .quality import normalized_words


GOLD_ROLES = {"operator", "customer", "system"}
SOURCE_ID_PATTERN = re.compile(r"^[a-f0-9]{16,64}$")
NUMBER_UNITS = {
    "sıfır": 0,
    "bir": 1,
    "iki": 2,
    "üç": 3,
    "dörd": 4,
    "beş": 5,
    "altı": 6,
    "yeddi": 7,
    "səkkiz": 8,
    "doqquz": 9,
}
NUMBER_TENS = {
    "on": 10,
    "iyirmi": 20,
    "otuz": 30,
    "qırx": 40,
    "əlli": 50,
    "altmış": 60,
    "yetmiş": 70,
    "səksən": 80,
    "doxsan": 90,
}
NUMBER_SCALES = {"yüz", "min"}
AZ_SUFFIX = "a-zəöüğçşı"
NUMBER_UNIT_SUFFIXES = (
    "sında",
    "sində",
    "sunda",
    "sündə",
    "ında",
    "ində",
    "unda",
    "ündə",
    "sını",
    "sini",
    "sunu",
    "sünü",
    "ını",
    "ini",
    "unu",
    "ünü",
    "ıncı",
    "inci",
    "uncu",
    "üncü",
    "ncı",
    "nci",
    "ncu",
    "ncü",
    "sı",
    "si",
    "su",
    "sü",
    "nı",
    "ni",
    "nu",
    "nü",
    "ya",
    "yə",
    "ı",
    "i",
    "u",
    "ü",
)
NUMBER_TENS_SUFFIXES = (
    "ıncı",
    "inci",
    "uncu",
    "üncü",
    "ncı",
    "nci",
    "ncu",
    "ncü",
)
NON_NUMERIC_UNIT_PHRASES = {
    ("bir", "az"),
    ("bir", "çox"),
    ("bir", "daha"),
    ("bir", "qədər"),
    ("bir", "neçə"),
    ("bir", "şey"),
    ("bir", "sözlə"),
}
ORTHOGRAPHIC_TOKEN_SPLITS = {
    "sağol": ("sağ", "ol"),
    "sağolun": ("sağ", "olun"),
    "bilki": ("bil", "ki"),
}
DETACHED_NUMERIC_SUFFIXES = {
    "cı",
    "ci",
    "cu",
    "cü",
    "ncı",
    "nci",
    "ncu",
    "ncü",
    "ıncı",
    "inci",
    "uncu",
    "üncü",
}


def _digit_tokens(digits: str) -> list[str]:
    return [f"num:{digit}" for digit in digits]


def _spoken_number_value(
    token: str,
    values: dict[str, int],
    suffixes: tuple[str, ...],
) -> int | None:
    if token in values:
        return values[token]
    for stem, value in values.items():
        if token.startswith(stem) and token[len(stem) :] in suffixes:
            return value
    return None


def _unit_value(token: str) -> int | None:
    return _spoken_number_value(token, NUMBER_UNITS, NUMBER_UNIT_SUFFIXES)


def _tens_value(token: str) -> int | None:
    return _spoken_number_value(token, NUMBER_TENS, NUMBER_TENS_SUFFIXES)


def _consume_scaled_number(tokens: list[str], start: int) -> tuple[int, int]:
    total = 0
    current = 0
    index = start
    while index < len(tokens):
        token = tokens[index]
        unit = _unit_value(token)
        tens = _tens_value(token)
        if unit is not None:
            if (
                index + 1 < len(tokens)
                and _tens_value(tokens[index + 1]) is not None
                and index > start
            ):
                break
            current += unit
        elif tens is not None:
            current += tens
        elif token == "yüz":
            current = max(1, current) * 100
        elif token == "min":
            total += max(1, current) * 1000
            current = 0
        else:
            break
        index += 1
    return total + current, index


def evaluation_words(text: str) -> list[str]:
    """Normalize equivalent Azerbaijani digit and spoken-number forms for scoring."""
    text = re.sub(r"\b(\d{1,2}):00\b", r"\1", text)
    words = [
        rendered
        for word in normalized_words(text)
        for rendered in ORTHOGRAPHIC_TOKEN_SPLITS.get(word, (word,))
    ]
    rendered: list[str] = []
    index = 0
    while index < len(words):
        token = words[index]
        numeric = re.fullmatch(rf"(\d+)([{AZ_SUFFIX}]*)", token)
        if numeric:
            digits, suffix = numeric.groups()
            if suffix == "min":
                digits = str(int(digits) * 1000)
            rendered.extend(_digit_tokens(digits))
            index += 1
            if index < len(words) and words[index] in DETACHED_NUMERIC_SUFFIXES:
                index += 1
            continue
        product = re.fullmatch(rf"([{AZ_SUFFIX}]+)(\d+)", token)
        if product:
            rendered.append(product.group(1))
            rendered.extend(_digit_tokens(product.group(2)))
            index += 1
            if index < len(words) and words[index] in DETACHED_NUMERIC_SUFFIXES:
                index += 1
            continue
        tens = _tens_value(token)
        unit = _unit_value(token)
        if tens is not None:
            value = tens
            index += 1
            next_unit = _unit_value(words[index]) if index < len(words) else None
            if next_unit is not None:
                value += next_unit
                index += 1
            rendered.extend(_digit_tokens(str(value)))
            continue
        if unit is not None:
            if index + 1 < len(words) and (token, words[index + 1]) in NON_NUMERIC_UNIT_PHRASES:
                rendered.append(token)
                index += 1
                continue
            if index + 1 < len(words) and words[index + 1] in NUMBER_SCALES:
                value, index = _consume_scaled_number(words, index)
                rendered.extend(_digit_tokens(str(value)))
            else:
                rendered.extend(_digit_tokens(str(unit)))
                index += 1
            continue
        if token in NUMBER_SCALES:
            value, index = _consume_scaled_number(words, index)
            rendered.extend(_digit_tokens(str(value)))
            continue
        rendered.append(token)
        index += 1
    return rendered


def is_production_gold(gold: dict) -> bool:
    provenance = gold.get("annotation_provenance")
    return bool(
        gold.get("schema_version") == 2
        and gold.get("review_status") == "adjudicated"
        and isinstance(provenance, dict)
        and provenance.get("workflow") == "double_blind_text_and_role_v2"
        and provenance.get("independent_drafts") is True
        and provenance.get("model_candidates_revealed") is False
    )


def validate_gold(gold: dict) -> None:
    schema_version = gold.get("schema_version")
    if schema_version not in {1, 2}:
        raise ValueError("Gold schema_version must be 1 or 2")
    if not isinstance(gold.get("source_id"), str) or not SOURCE_ID_PATTERN.fullmatch(
        gold["source_id"]
    ):
        raise ValueError("Gold source_id must be a 16-64 character lowercase hex hash")
    if not isinstance(gold.get("annotator"), str) or not gold["annotator"].strip():
        raise ValueError("Gold annotator is required")
    if schema_version == 2:
        if gold.get("annotation_guideline_version") not in {1, 2}:
            raise ValueError("Gold annotation_guideline_version must be 1 or 2")
        review_status = gold.get("review_status")
        if review_status not in {"draft", "double_annotated", "adjudicated"}:
            raise ValueError("Gold review_status is invalid")
        if review_status in {"double_annotated", "adjudicated"}:
            second_annotator = gold.get("second_annotator")
            if (
                not isinstance(second_annotator, str)
                or not second_annotator.strip()
                or second_annotator == gold["annotator"]
            ):
                raise ValueError("Gold second_annotator must be distinct")
        if review_status == "adjudicated":
            adjudicator = gold.get("adjudicator")
            if not isinstance(adjudicator, str) or not adjudicator.strip():
                raise ValueError("Gold adjudicator is required")
            provenance = gold.get("annotation_provenance")
            if provenance is not None and not isinstance(provenance, dict):
                raise ValueError("Gold annotation_provenance must be an object")
            if isinstance(provenance, dict) and provenance.get(
                "workflow"
            ) == "double_blind_text_and_role_v2":
                if provenance.get("independent_drafts") is not True:
                    raise ValueError("Gold independent draft provenance is required")
                if provenance.get("model_candidates_revealed") is not False:
                    raise ValueError("Blind production gold cannot reveal model candidates")
    segments = gold.get("segments")
    if not isinstance(segments, list):
        raise ValueError("Gold segments must be a list")

    parsed: list[tuple[float, float, str, bool]] = []
    previous_start = -1.0
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict):
            raise ValueError(f"Gold segment {index} must be an object")
        try:
            start = float(segment["start"])
            end = float(segment["end"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Gold segment {index} has invalid timestamps") from error
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise ValueError(f"Gold segment {index} has an invalid time interval")
        if start < previous_start:
            raise ValueError("Gold segments must be sorted by start time")
        previous_start = start
        role = str(segment.get("role", "")).strip().lower()
        if role not in GOLD_ROLES:
            raise ValueError(f"Gold segment {index} has an invalid role")
        text = segment.get("text")
        if not isinstance(text, str):
            raise ValueError(f"Gold segment {index} text must be a string")
        overlap = segment.get("overlap")
        unintelligible = segment.get("unintelligible")
        if not isinstance(overlap, bool) or not isinstance(unintelligible, bool):
            raise ValueError(
                f"Gold segment {index} overlap/unintelligible must be boolean"
            )
        if not unintelligible and not text.strip():
            raise ValueError(
                f"Gold segment {index} needs text unless it is unintelligible"
            )
        parsed.append((start, end, role, overlap))

    for index, (start, end, role, overlap) in enumerate(parsed):
        actual_overlap = any(
            other_index != index
            and other_role != role
            and min(end, other_end) > max(start, other_start)
            for other_index, (other_start, other_end, other_role, _) in enumerate(parsed)
        )
        if overlap != actual_overlap:
            raise ValueError(
                f"Gold segment {index} overlap flag does not match its intervals"
            )


@dataclass(slots=True)
class EditCounts:
    substitutions: int
    deletions: int
    insertions: int
    reference_length: int

    @property
    def rate(self) -> float:
        if self.reference_length == 0:
            return 0.0 if not (self.substitutions + self.deletions + self.insertions) else 1.0
        return (
            self.substitutions + self.deletions + self.insertions
        ) / self.reference_length


def edit_counts(reference: Sequence[str], hypothesis: Sequence[str]) -> EditCounts:
    rows = len(reference) + 1
    columns = len(hypothesis) + 1
    costs: list[list[tuple[int, int, int, int]]] = [
        [(0, 0, 0, 0) for _ in range(columns)] for _ in range(rows)
    ]
    for row in range(1, rows):
        costs[row][0] = (row, 0, row, 0)
    for column in range(1, columns):
        costs[0][column] = (column, 0, 0, column)

    for row in range(1, rows):
        for column in range(1, columns):
            if reference[row - 1] == hypothesis[column - 1]:
                costs[row][column] = costs[row - 1][column - 1]
                continue
            diagonal = costs[row - 1][column - 1]
            deletion = costs[row - 1][column]
            insertion = costs[row][column - 1]
            candidates = (
                (diagonal[0] + 1, diagonal[1] + 1, diagonal[2], diagonal[3]),
                (deletion[0] + 1, deletion[1], deletion[2] + 1, deletion[3]),
                (insertion[0] + 1, insertion[1], insertion[2], insertion[3] + 1),
            )
            costs[row][column] = min(candidates)
    _, substitutions, deletions, insertions = costs[-1][-1]
    return EditCounts(substitutions, deletions, insertions, len(reference))


def normalize_role(role: str | None, operator_name: str | None = None) -> str:
    if not role:
        return "unknown"
    lowered = role.strip().lower()
    if operator_name and lowered == operator_name.strip().lower():
        return "operator"
    if lowered in {"operator", "customer", "system"}:
        return lowered
    return "unknown"


def gold_tokens(
    gold: dict,
    speaker_aware: bool = False,
    *,
    overlap_only: bool = False,
    non_overlap_only: bool = False,
    intelligible_only: bool = False,
) -> list[str]:
    if overlap_only and non_overlap_only:
        raise ValueError("Gold token filters cannot request both overlap strata")
    tokens: list[str] = []
    for segment in sorted(gold.get("segments", []), key=lambda item: item.get("start", 0.0)):
        if (overlap_only or non_overlap_only) and segment.get(
            "timing_precision"
        ) == "coarse_source_interval":
            continue
        if overlap_only and not bool(segment.get("overlap")):
            continue
        if non_overlap_only and bool(segment.get("overlap")):
            continue
        if intelligible_only and bool(segment.get("unintelligible")):
            continue
        words = evaluation_words(str(segment.get("text", "")))
        if speaker_aware:
            role = normalize_role(str(segment.get("role", "unknown")))
            tokens.extend(f"{role}|{word}" for word in words)
        else:
            tokens.extend(words)
    return tokens


def prediction_tokens(
    prediction: dict,
    speaker_aware: bool = False,
    *,
    overlap_only: bool = False,
    non_overlap_only: bool = False,
) -> list[str]:
    if overlap_only and non_overlap_only:
        raise ValueError("Prediction token filters cannot request both overlap strata")
    operator_name = prediction.get("operator_name")
    segments = prediction.get("transcript", {}).get("segments", [])
    transcript_text = str(prediction.get("transcript", {}).get("text", "")).strip()
    tokens: list[str] = []
    for segment in segments:
        words = list(segment.get("words", []))
        if not words:
            if overlap_only and not bool(segment.get("overlap")):
                continue
            if non_overlap_only and bool(segment.get("overlap")):
                continue
            normalized = evaluation_words(str(segment.get("text", "")))
            if speaker_aware:
                role = normalize_role(segment.get("role"), operator_name)
                tokens.extend(f"{role}|{token}" for token in normalized)
            else:
                tokens.extend(normalized)
            continue

        selected = [
            word
            for word in words
            if (not overlap_only or bool(word.get("overlap")))
            and (not non_overlap_only or not bool(word.get("overlap")))
        ]
        group: list[dict] = []
        group_role: str | None = None
        for word in selected:
            role = normalize_role(word.get("role"), operator_name)
            if speaker_aware and group and role != group_role:
                normalized = evaluation_words(
                    " ".join(str(item.get("text", "")) for item in group)
                )
                tokens.extend(f"{group_role}|{token}" for token in normalized)
                group = []
            group.append(word)
            group_role = role
        if group:
            normalized = evaluation_words(
                " ".join(str(item.get("text", "")) for item in group)
            )
            if speaker_aware:
                tokens.extend(f"{group_role}|{token}" for token in normalized)
            else:
                tokens.extend(normalized)
    if not tokens and not overlap_only and not non_overlap_only and transcript_text:
        normalized = evaluation_words(transcript_text)
        if speaker_aware:
            tokens.extend(f"unknown|{token}" for token in normalized)
        else:
            tokens.extend(normalized)
    return tokens


def _gold_stratum_intervals(
    gold: dict,
    *,
    overlap: bool,
    intelligible_only: bool = False,
) -> list[tuple[float, float]]:
    intervals = sorted(
        (
            float(segment["start"]),
            float(segment["end"]),
        )
        for segment in gold.get("segments", [])
        if bool(segment.get("overlap")) is overlap
        and segment.get("timing_precision") != "coarse_source_interval"
        and (not intelligible_only or not bool(segment.get("unintelligible")))
    )
    merged: list[tuple[float, float]] = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def prediction_tokens_in_gold_stratum(
    prediction: dict,
    gold: dict,
    *,
    overlap: bool,
    speaker_aware: bool = False,
    intelligible_only: bool = False,
) -> list[str]:
    """Select predicted words by Gold time regions for like-for-like strata."""
    intervals = _gold_stratum_intervals(
        gold,
        overlap=overlap,
        intelligible_only=intelligible_only,
    )
    if not intervals:
        return []

    operator_name = prediction.get("operator_name")

    def included(start: object, end: object) -> bool:
        try:
            midpoint = (float(start) + float(end)) / 2
        except (TypeError, ValueError):
            return False
        return any(left <= midpoint <= right for left, right in intervals)

    selected: list[tuple[float, str, str]] = []
    for segment in prediction.get("transcript", {}).get("segments", []):
        words = list(segment.get("words", []))
        if not words:
            if included(segment.get("start"), segment.get("end")):
                selected.append(
                    (
                        float(segment.get("start", 0.0)),
                        str(segment.get("text", "")),
                        normalize_role(segment.get("role"), operator_name),
                    )
                )
            continue
        for word in words:
            if included(word.get("start"), word.get("end")):
                selected.append(
                    (
                        float(word.get("start", 0.0)),
                        str(word.get("text", "")),
                        normalize_role(
                            word.get("role", segment.get("role")), operator_name
                        ),
                    )
                )
    selected.sort(key=lambda item: item[0])
    if not speaker_aware:
        return evaluation_words(" ".join(text for _, text, _ in selected))

    tokens: list[str] = []
    group: list[str] = []
    group_role: str | None = None
    for _, text, role in selected:
        if group and role != group_role:
            tokens.extend(
                f"{group_role}|{token}" for token in evaluation_words(" ".join(group))
            )
            group = []
        group.append(text)
        group_role = role
    if group:
        tokens.extend(
            f"{group_role}|{token}" for token in evaluation_words(" ".join(group))
        )
    return tokens


def prediction_has_time_alignment(prediction: dict) -> bool:
    capabilities = prediction.get("evaluation_capabilities")
    if isinstance(capabilities, dict) and "time_alignment" in capabilities:
        return capabilities.get("time_alignment") is True
    for segment in prediction.get("transcript", {}).get("segments", []):
        words = list(segment.get("words", []))
        candidates = words or [segment]
        for candidate in candidates:
            try:
                start = float(candidate["start"])
                end = float(candidate["end"])
            except (KeyError, TypeError, ValueError):
                continue
            if end > start:
                return True
    return False


def character_tokens(tokens: list[str]) -> list[str]:
    return list(" ".join(token.removeprefix("num:") for token in tokens))


def numeric_entities(tokens: list[str]) -> list[str]:
    return [token for token in tokens if token.startswith("num:")]


def _gold_role_intervals(gold: dict) -> list[tuple[float, float, str]]:
    intervals: list[tuple[float, float, str]] = []
    for segment in gold.get("segments", []):
        start = float(segment.get("start", 0.0))
        end = float(segment.get("end", start))
        role = normalize_role(str(segment.get("role", "unknown")))
        if end > start and role != "unknown":
            intervals.append((start, end, role))
    return intervals


def _gold_temporal_exclusions(gold: dict) -> list[tuple[float, float]]:
    intervals = sorted(
        (
            float(segment.get("start", 0.0)),
            float(segment.get("end", segment.get("start", 0.0))),
        )
        for segment in gold.get("segments", [])
        if segment.get("timing_precision") == "coarse_source_interval"
    )
    merged: list[tuple[float, float]] = []
    for start, end in intervals:
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _prediction_role_intervals(prediction: dict) -> list[tuple[float, float, str]]:
    operator_name = prediction.get("operator_name")
    role_mapping = {
        str(speaker): normalize_role(str(role), operator_name)
        for speaker, role in prediction.get("role_mapping", {}).items()
    }
    intervals: list[tuple[float, float, str]] = []
    for turn in prediction.get("diarization", {}).get("turns", []):
        start = float(turn.get("start", 0.0))
        end = float(turn.get("end", start))
        speaker = str(turn.get("speaker", "unknown"))
        role = role_mapping.get(speaker, "unknown")
        if role == "unknown":
            role = f"unmapped_speaker_{speaker}"
        if end > start:
            intervals.append((start, end, role))

    # Strong IVR matches are represented at word level because the underlying
    # diarization model still sees a voice. Preserve those system intervals as
    # a distinct source for role-attributed evaluation.
    for segment in prediction.get("transcript", {}).get("segments", []):
        for word in segment.get("words", []):
            if normalize_role(word.get("role"), operator_name) != "system":
                continue
            start = float(word.get("start", 0.0))
            end = float(word.get("end", start))
            if end > start:
                intervals.append((start, end, "system"))
    return intervals


def _activity_events(
    intervals: list[tuple[float, float, str]], frame_sec: float
) -> dict[int, list[tuple[str, int]]]:
    events: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for start, end, role in intervals:
        first = max(0, math.ceil(start / frame_sec - 0.5))
        stop = max(first, math.ceil(end / frame_sec - 0.5))
        if stop <= first:
            continue
        events[first].append((role, 1))
        events[stop].append((role, -1))
    return events


def _apply_activity_events(
    counts: dict[str, int], events: list[tuple[str, int]]
) -> set[str]:
    for role, delta in events:
        counts[role] = counts.get(role, 0) + delta
        if counts[role] <= 0:
            counts.pop(role, None)
    return set(counts)


def evaluate_diarization(
    prediction: dict,
    gold: dict,
    *,
    frame_sec: float = 0.02,
    collar_sec: float = 0.25,
) -> dict:
    """Compute role-attributed DER/JER components on a fixed time grid.

    The conventional speaker-permutation problem is resolved by the product's
    operator/customer/system role mapping. A collar around gold boundaries is
    excluded to avoid penalizing annotation timestamp jitter.
    """
    if frame_sec <= 0:
        raise ValueError("frame_sec must be positive")
    if collar_sec < 0:
        raise ValueError("collar_sec cannot be negative")
    reference = _gold_role_intervals(gold)
    hypothesis = _prediction_role_intervals(prediction)
    temporal_exclusions = _gold_temporal_exclusions(gold)
    max_end = max(
        [end for _, end, _ in reference + hypothesis],
        default=0.0,
    )
    boundaries = [value for start, end, _ in reference for value in (start, end)]
    frame_count = max(0, math.ceil(max_end / frame_sec - 0.5))
    reference_events = _activity_events(reference, frame_sec)
    hypothesis_events = _activity_events(hypothesis, frame_sec)
    excluded_frames: set[int] = set()
    for start, end in temporal_exclusions:
        first = max(0, math.ceil(start / frame_sec - 0.5))
        stop = min(frame_count, math.ceil(end / frame_sec - 0.5))
        excluded_frames.update(range(first, max(first, stop)))
    if collar_sec:
        for boundary in boundaries:
            first = max(
                0, math.ceil((boundary - collar_sec) / frame_sec - 0.5)
            )
            stop = min(
                frame_count,
                math.ceil((boundary + collar_sec) / frame_sec - 0.5),
            )
            excluded_frames.update(range(first, max(first, stop)))

    miss = false_alarm = confusion = reference_speaker_frames = 0
    non_overlap_miss = non_overlap_false = non_overlap_confusion = 0
    non_overlap_reference_frames = 0
    scored_frames = 0
    overlap_reference_frames = overlap_detected_frames = 0
    role_activity: dict[str, dict[str, int]] = {}
    reference_counts: dict[str, int] = {}
    hypothesis_counts: dict[str, int] = {}

    for index in range(frame_count):
        gold_roles = _apply_activity_events(
            reference_counts, reference_events.get(index, [])
        )
        predicted_roles = _apply_activity_events(
            hypothesis_counts, hypothesis_events.get(index, [])
        )
        if index in excluded_frames:
            continue
        if "system" in predicted_roles:
            predicted_roles = {"system"}
        if not gold_roles and not predicted_roles:
            continue
        scored_frames += 1
        reference_count = len(gold_roles)
        hypothesis_count = len(predicted_roles)
        correct = len(gold_roles & predicted_roles)
        frame_miss = max(0, reference_count - hypothesis_count)
        frame_false = max(0, hypothesis_count - reference_count)
        frame_confusion = max(0, min(reference_count, hypothesis_count) - correct)
        reference_speaker_frames += reference_count
        miss += frame_miss
        false_alarm += frame_false
        confusion += frame_confusion

        if reference_count <= 1:
            non_overlap_reference_frames += reference_count
            non_overlap_miss += frame_miss
            non_overlap_false += frame_false
            non_overlap_confusion += frame_confusion
        else:
            overlap_reference_frames += 1
            if hypothesis_count > 1:
                overlap_detected_frames += 1

        for role in gold_roles | predicted_roles:
            activity = role_activity.setdefault(
                role, {"reference": 0, "hypothesis": 0, "intersection": 0}
            )
            activity["reference"] += int(role in gold_roles)
            activity["hypothesis"] += int(role in predicted_roles)
            activity["intersection"] += int(
                role in gold_roles and role in predicted_roles
            )

    denominator = reference_speaker_frames
    non_overlap_denominator = non_overlap_reference_frames
    reference_roles = [
        role for role, activity in role_activity.items() if activity["reference"] > 0
    ]
    jaccard_errors: list[float] = []
    for role in reference_roles:
        activity = role_activity[role]
        union = (
            activity["reference"]
            + activity["hypothesis"]
            - activity["intersection"]
        )
        jaccard_errors.append(
            1.0 - activity["intersection"] / max(1, union)
        )

    return {
        "diarization_error_rate": round(
            (miss + false_alarm + confusion) / denominator, 4
        )
        if denominator
        else None,
        "non_overlap_diarization_error_rate": round(
            (non_overlap_miss + non_overlap_false + non_overlap_confusion)
            / non_overlap_denominator,
            4,
        )
        if non_overlap_denominator
        else None,
        "speaker_jaccard_error_rate": round(
            sum(jaccard_errors) / len(jaccard_errors), 4
        )
        if jaccard_errors
        else None,
        "missed_speech_rate": round(miss / denominator, 4) if denominator else None,
        "false_alarm_rate": round(false_alarm / denominator, 4) if denominator else None,
        "speaker_confusion_rate": (
            round(confusion / denominator, 4) if denominator else None
        ),
        "overlap_recall": round(
            overlap_detected_frames / overlap_reference_frames, 4
        )
        if overlap_reference_frames
        else None,
        "scored_speech_sec": round(reference_speaker_frames * frame_sec, 3),
        "scored_frames": scored_frames,
        "coarse_timing_excluded_sec": round(
            sum(end - start for start, end in temporal_exclusions), 3
        ),
        "frame_sec": frame_sec,
        "collar_sec": collar_sec,
    }


def evaluate_prediction(
    prediction: dict,
    gold: dict,
    *,
    diarization_frame_sec: float = 0.02,
    diarization_collar_sec: float = 0.25,
) -> dict:
    validate_gold(gold)
    prediction_source = prediction.get("source_id")
    if prediction_source and prediction_source != gold["source_id"]:
        raise ValueError("Prediction and gold source_id do not match")
    reference = gold_tokens(gold)
    hypothesis = prediction_tokens(prediction)
    speaker_reference = gold_tokens(gold, speaker_aware=True)
    speaker_hypothesis = prediction_tokens(prediction, speaker_aware=True)
    overlap_reference = gold_tokens(gold, overlap_only=True)
    overlap_hypothesis = prediction_tokens_in_gold_stratum(
        prediction, gold, overlap=True
    )
    overlap_speaker_reference = gold_tokens(
        gold, speaker_aware=True, overlap_only=True
    )
    overlap_speaker_hypothesis = prediction_tokens_in_gold_stratum(
        prediction, gold, overlap=True, speaker_aware=True
    )
    non_overlap_reference = gold_tokens(gold, non_overlap_only=True)
    non_overlap_hypothesis = prediction_tokens_in_gold_stratum(
        prediction, gold, overlap=False
    )
    non_overlap_speaker_reference = gold_tokens(
        gold, speaker_aware=True, non_overlap_only=True
    )
    non_overlap_speaker_hypothesis = prediction_tokens_in_gold_stratum(
        prediction, gold, overlap=False, speaker_aware=True
    )
    clear_reference = gold_tokens(
        gold, non_overlap_only=True, intelligible_only=True
    )
    clear_hypothesis = prediction_tokens_in_gold_stratum(
        prediction,
        gold,
        overlap=False,
        intelligible_only=True,
    )
    clear_speaker_reference = gold_tokens(
        gold,
        speaker_aware=True,
        non_overlap_only=True,
        intelligible_only=True,
    )
    clear_speaker_hypothesis = prediction_tokens_in_gold_stratum(
        prediction,
        gold,
        overlap=False,
        speaker_aware=True,
        intelligible_only=True,
    )
    has_time_alignment = prediction_has_time_alignment(prediction)
    word_edits = edit_counts(reference, hypothesis)
    char_edits = edit_counts(character_tokens(reference), character_tokens(hypothesis))
    speaker_edits = edit_counts(speaker_reference, speaker_hypothesis)
    overlap_edits = (
        edit_counts(overlap_reference, overlap_hypothesis)
        if overlap_reference and has_time_alignment
        else None
    )
    overlap_speaker_edits = (
        edit_counts(overlap_speaker_reference, overlap_speaker_hypothesis)
        if overlap_speaker_reference and has_time_alignment
        else None
    )
    non_overlap_edits = (
        edit_counts(non_overlap_reference, non_overlap_hypothesis)
        if non_overlap_reference and has_time_alignment
        else None
    )
    non_overlap_speaker_edits = (
        edit_counts(non_overlap_speaker_reference, non_overlap_speaker_hypothesis)
        if non_overlap_speaker_reference and has_time_alignment
        else None
    )
    clear_edits = (
        edit_counts(clear_reference, clear_hypothesis)
        if clear_reference and has_time_alignment
        else None
    )
    clear_speaker_edits = (
        edit_counts(clear_speaker_reference, clear_speaker_hypothesis)
        if clear_speaker_reference and has_time_alignment
        else None
    )
    gold_numbers = numeric_entities(reference)
    predicted_numbers = numeric_entities(hypothesis)
    number_edits = edit_counts(gold_numbers, predicted_numbers)
    diarization = evaluate_diarization(
        prediction,
        gold,
        frame_sec=diarization_frame_sec,
        collar_sec=diarization_collar_sec,
    )
    return {
        "evaluation_status": (
            "production_eligible"
            if is_production_gold(gold)
            else "provisional"
        ),
        "gold_review_status": gold.get("review_status", "legacy_draft"),
        "wer": round(word_edits.rate, 4),
        "cer": round(char_edits.rate, 4),
        "speaker_attributed_wer": round(speaker_edits.rate, 4),
        "overlap_wer": (
            round(overlap_edits.rate, 4) if overlap_edits is not None else None
        ),
        "overlap_speaker_attributed_wer": (
            round(overlap_speaker_edits.rate, 4)
            if overlap_speaker_edits is not None
            else None
        ),
        "overlap_reference_words": len(overlap_reference),
        "non_overlap_wer": (
            round(non_overlap_edits.rate, 4)
            if non_overlap_edits is not None
            else None
        ),
        "non_overlap_speaker_attributed_wer": (
            round(non_overlap_speaker_edits.rate, 4)
            if non_overlap_speaker_edits is not None
            else None
        ),
        "non_overlap_reference_words": len(non_overlap_reference),
        "clear_speech_wer": (
            round(clear_edits.rate, 4) if clear_edits is not None else None
        ),
        "clear_speech_speaker_attributed_wer": (
            round(clear_speaker_edits.rate, 4)
            if clear_speaker_edits is not None
            else None
        ),
        "clear_speech_reference_words": len(clear_reference),
        "numeric_entity_error_rate": round(number_edits.rate, 4),
        "word_errors": {
            "substitutions": word_edits.substitutions,
            "deletions": word_edits.deletions,
            "insertions": word_edits.insertions,
            "reference_words": word_edits.reference_length,
        },
        "speaker_attributed_word_errors": {
            "substitutions": speaker_edits.substitutions,
            "deletions": speaker_edits.deletions,
            "insertions": speaker_edits.insertions,
            "reference_words": speaker_edits.reference_length,
        },
        "numeric_entity_errors": {
            "substitutions": number_edits.substitutions,
            "deletions": number_edits.deletions,
            "insertions": number_edits.insertions,
            "reference_entities": number_edits.reference_length,
        },
        "non_overlap_word_errors": (
            {
                "substitutions": non_overlap_edits.substitutions,
                "deletions": non_overlap_edits.deletions,
                "insertions": non_overlap_edits.insertions,
                "reference_words": non_overlap_edits.reference_length,
            }
            if non_overlap_edits is not None
            else None
        ),
        "clear_speech_word_errors": (
            {
                "substitutions": clear_edits.substitutions,
                "deletions": clear_edits.deletions,
                "insertions": clear_edits.insertions,
                "reference_words": clear_edits.reference_length,
            }
            if clear_edits is not None
            else None
        ),
        "gold_numeric_entities": len(gold_numbers),
        "predicted_numeric_entities": len(predicted_numbers),
        "diarization": diarization,
    }


def _metric_summary(values: list[float]) -> dict | None:
    if not values:
        return None
    ordered = sorted(values)
    p90_index = max(0, math.ceil(0.9 * len(ordered)) - 1)
    midpoint = len(ordered) // 2
    median = (
        ordered[midpoint]
        if len(ordered) % 2
        else (ordered[midpoint - 1] + ordered[midpoint]) / 2
    )
    return {
        "count": len(ordered),
        "mean": round(sum(ordered) / len(ordered), 4),
        "median": round(median, 4),
        "p90": round(ordered[p90_index], 4),
        "min": round(ordered[0], 4),
        "max": round(ordered[-1], 4),
    }


def aggregate_evaluations(
    evaluations: list[dict], *, require_production_eligible: bool = True
) -> dict:
    if not evaluations:
        raise ValueError("At least one evaluation is required")
    provisional = sum(
        item.get("evaluation_status") != "production_eligible"
        for item in evaluations
    )
    if require_production_eligible and provisional:
        raise ValueError(
            "Production aggregate requires adjudicated gold for every call"
        )

    def values(path: tuple[str, ...]) -> list[float]:
        collected: list[float] = []
        for item in evaluations:
            current: object = item
            for key in path:
                if not isinstance(current, dict) or key not in current:
                    current = None
                    break
                current = current[key]
            if isinstance(current, (int, float)) and not isinstance(current, bool):
                collected.append(float(current))
        return collected

    metric_paths = {
        "wer": ("wer",),
        "cer": ("cer",),
        "speaker_attributed_wer": ("speaker_attributed_wer",),
        "overlap_wer": ("overlap_wer",),
        "overlap_speaker_attributed_wer": (
            "overlap_speaker_attributed_wer",
        ),
        "non_overlap_wer": ("non_overlap_wer",),
        "non_overlap_speaker_attributed_wer": (
            "non_overlap_speaker_attributed_wer",
        ),
        "clear_speech_wer": ("clear_speech_wer",),
        "clear_speech_speaker_attributed_wer": (
            "clear_speech_speaker_attributed_wer",
        ),
        "numeric_entity_error_rate": ("numeric_entity_error_rate",),
        "diarization_error_rate": ("diarization", "diarization_error_rate"),
        "non_overlap_diarization_error_rate": (
            "diarization",
            "non_overlap_diarization_error_rate",
        ),
        "speaker_jaccard_error_rate": (
            "diarization",
            "speaker_jaccard_error_rate",
        ),
        "overlap_recall": ("diarization", "overlap_recall"),
    }

    def error_totals(field: str, reference_key: str) -> dict:
        substitutions = sum(
            int(item.get(field, {}).get("substitutions", 0))
            for item in evaluations
        )
        deletions = sum(
            int(item.get(field, {}).get("deletions", 0))
            for item in evaluations
        )
        insertions = sum(
            int(item.get(field, {}).get("insertions", 0))
            for item in evaluations
        )
        reference_count = sum(
            int(item.get(field, {}).get(reference_key, 0))
            for item in evaluations
        )
        errors = substitutions + deletions + insertions
        error_rate = errors / reference_count if reference_count else None
        return {
            "substitutions": substitutions,
            "deletions": deletions,
            "insertions": insertions,
            "errors": errors,
            reference_key: reference_count,
            "error_rate": (
                round(error_rate, 4) if error_rate is not None else None
            ),
            "accuracy": (
                round(1.0 - error_rate, 4) if error_rate is not None else None
            ),
        }

    word_totals = error_totals("word_errors", "reference_words")
    speaker_totals = error_totals(
        "speaker_attributed_word_errors", "reference_words"
    )
    numeric_totals = error_totals(
        "numeric_entity_errors", "reference_entities"
    )
    return {
        "evaluation_status": (
            "production_eligible" if provisional == 0 else "provisional"
        ),
        "call_count": len(evaluations),
        "production_eligible_calls": len(evaluations) - provisional,
        "provisional_calls": provisional,
        "metrics": {
            name: _metric_summary(values(path))
            for name, path in metric_paths.items()
        },
        "word_error_totals": word_totals,
        "speaker_attributed_word_error_totals": speaker_totals,
        "numeric_entity_error_totals": numeric_totals,
        "micro_wer": word_totals["error_rate"],
        "micro_word_accuracy": word_totals["accuracy"],
        "micro_speaker_attributed_wer": speaker_totals["error_rate"],
        "micro_speaker_attributed_word_accuracy": speaker_totals["accuracy"],
        "micro_numeric_entity_error_rate": numeric_totals["error_rate"],
        "micro_numeric_entity_accuracy": numeric_totals["accuracy"],
        "total_reference_words": word_totals["reference_words"],
        "total_scored_speech_sec": round(
            sum(
                float(item.get("diarization", {}).get("scored_speech_sec", 0.0))
                for item in evaluations
            ),
            3,
        ),
    }
