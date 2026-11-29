from __future__ import annotations

import argparse
import copy
import itertools
import json
from pathlib import Path

from azcall.evaluation import (
    edit_counts,
    evaluate_prediction,
    gold_tokens,
    prediction_tokens,
    prediction_tokens_in_gold_stratum,
)


ROLES = ("operator", "customer")


def _counts(reference: list[str], hypothesis: list[str]) -> tuple[int, int]:
    edits = edit_counts(reference, hypothesis)
    return (
        edits.substitutions + edits.deletions + edits.insertions,
        edits.reference_length,
    )


def _optimal_temporal_mapping(
    intervals: list[dict], gold: dict
) -> dict[str, str]:
    speakers = sorted(
        {
            str(interval.get("speaker", "")).strip()
            for interval in intervals
            if str(interval.get("speaker", "")).strip()
        }
    )
    if not speakers:
        return {}
    scores: dict[tuple[str, str], float] = {}
    for speaker in speakers:
        for role in ROLES:
            score = 0.0
            role_segments = [segment for segment in gold["segments"] if segment["role"] == role]
            for interval in intervals:
                if str(interval.get("speaker", "")).strip() != speaker:
                    continue
                start = float(interval.get("start", 0.0))
                end = float(interval.get("end", start))
                score += sum(
                    max(0.0, min(end, float(segment["end"])) - max(start, float(segment["start"])))
                    for segment in role_segments
                )
            scores[(speaker, role)] = score
    if len(speakers) == 1:
        return {speakers[0]: max(ROLES, key=lambda role: scores[(speakers[0], role)])}
    selected_speakers = speakers[:2]
    mapping = max(
        ({speaker: role for speaker, role in zip(selected_speakers, permutation)} for permutation in itertools.permutations(ROLES)),
        key=lambda candidate: sum(scores[(speaker, role)] for speaker, role in candidate.items()),
    )
    for speaker in speakers[2:]:
        mapping[speaker] = max(ROLES, key=lambda role: scores[(speaker, role)])
    return mapping


def _word_speaker_mapping(prediction: dict, gold: dict) -> dict[str, str]:
    words = [
        word
        for segment in prediction.get("transcript", {}).get("segments", [])
        for word in segment.get("words", [])
    ]
    return _optimal_temporal_mapping(words, gold)


def _diarization_turns(prediction: dict) -> list[dict]:
    existing = prediction.get("diarization", {}).get("turns", [])
    if existing:
        return [copy.deepcopy(turn) for turn in existing]
    turns: list[dict] = []
    for segment in prediction.get("transcript", {}).get("segments", []):
        speaker = str(segment.get("speaker", "")).strip()
        try:
            start = float(segment.get("start"))
            end = float(segment.get("end"))
        except (TypeError, ValueError):
            continue
        if speaker and end > start:
            turns.append({"start": start, "end": end, "speaker": speaker})
    if turns:
        return turns

    words = sorted(
        (
            word
            for segment in prediction.get("transcript", {}).get("segments", [])
            for word in segment.get("words", [])
            if str(word.get("speaker", "")).strip()
        ),
        key=lambda word: float(word.get("start", 0.0)),
    )
    for word in words:
        speaker = str(word.get("speaker"))
        start = float(word.get("start", 0.0))
        end = float(word.get("end", start))
        if end <= start:
            continue
        if (
            turns
            and turns[-1]["speaker"] == speaker
            and start <= float(turns[-1]["end"]) + 0.5
        ):
            turns[-1]["end"] = max(float(turns[-1]["end"]), end)
        else:
            turns.append({"start": start, "end": end, "speaker": speaker})
    return turns


def _mapped_prediction(
    prediction: dict,
    gold: dict,
    *,
    mapping_policy: str,
) -> tuple[dict, dict[str, str], dict[str, str]]:
    result = copy.deepcopy(prediction)
    turns = _diarization_turns(result)
    if mapping_policy == "native_roles":
        word_mapping = {
            str(segment.get("speaker")): str(segment.get("role"))
            for segment in result.get("transcript", {}).get("segments", [])
            if str(segment.get("speaker", "")).strip()
            and str(segment.get("role", "")).strip() in ROLES
        }
        native_mapping = {
            str(speaker): str(role)
            for speaker, role in result.get("role_mapping", {}).items()
            if str(role) in ROLES
        }
        turn_mapping = {
            str(turn.get("speaker")): native_mapping.get(
                str(turn.get("speaker")),
                word_mapping.get(str(turn.get("speaker")), "unknown"),
            )
            for turn in turns
        }
    else:
        word_mapping = _word_speaker_mapping(result, gold)
        # Timing providers and diarizers can use different speaker-ID
        # namespaces (for example, `1/2` versus `0/1`). SA-WER and DER
        # therefore resolve their own standard temporal permutations.
        turn_mapping = _optimal_temporal_mapping(turns, gold)
    for segment in result.get("transcript", {}).get("segments", []):
        speaker = str(segment.get("speaker", ""))
        if speaker in word_mapping:
            segment["role"] = word_mapping[speaker]
        for word in segment.get("words", []):
            word_speaker = str(word.get("speaker", speaker))
            word["role"] = word_mapping.get(word_speaker, "unknown")
    result["role_mapping"] = turn_mapping
    result["diarization"] = {"turns": turns}
    return result, word_mapping, turn_mapping


def evaluate(
    *,
    packet: Path,
    predictions: Path,
    label: str,
    mapping_policy: str = "optimal_temporal",
    calls: set[str] | None = None,
) -> dict:
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    rows: list[dict] = []
    totals = {
        "word_errors": 0,
        "words": 0,
        "speaker_word_errors": 0,
        "speaker_words": 0,
        "overlap_word_errors": 0,
        "overlap_words": 0,
        "non_overlap_word_errors": 0,
        "non_overlap_words": 0,
    }
    condition_totals: dict[str, dict] = {}
    source_mismatches: list[str] = []
    source_identity_verified_count = 0
    for call in manifest["calls"]:
        call_id = str(call["call_id"])
        if calls is not None and call_id not in calls:
            continue
        prediction = json.loads((predictions / f"{call_id}.json").read_text(encoding="utf-8"))
        expected_source_id = str(call.get("source_id") or "").strip()
        actual_source_id = str(prediction.get("source_id") or "").strip()
        if expected_source_id:
            if actual_source_id != expected_source_id:
                source_mismatches.append(call_id)
                continue
            source_identity_verified_count += 1
        gold = json.loads((packet / call["gold_file"]).read_text(encoding="utf-8"))
        mapped, word_mapping, turn_mapping = _mapped_prediction(
            prediction,
            gold,
            mapping_policy=mapping_policy,
        )
        metrics = evaluate_prediction(
            mapped,
            gold,
            diarization_frame_sec=0.1,
            diarization_collar_sec=0.25,
        )
        errors, words = _counts(gold_tokens(gold), prediction_tokens(mapped))
        sa_errors, sa_words = _counts(
            gold_tokens(gold, speaker_aware=True),
            prediction_tokens(mapped, speaker_aware=True),
        )
        overlap_errors, overlap_words = _counts(
            gold_tokens(gold, overlap_only=True),
            prediction_tokens_in_gold_stratum(mapped, gold, overlap=True),
        )
        overlap_sa_errors, overlap_sa_words = _counts(
            gold_tokens(gold, speaker_aware=True, overlap_only=True),
            prediction_tokens_in_gold_stratum(
                mapped,
                gold,
                overlap=True,
                speaker_aware=True,
            ),
        )
        non_overlap_errors, non_overlap_words = _counts(
            gold_tokens(gold, non_overlap_only=True),
            prediction_tokens_in_gold_stratum(mapped, gold, overlap=False),
        )
        non_overlap_sa_errors, non_overlap_sa_words = _counts(
            gold_tokens(gold, speaker_aware=True, non_overlap_only=True),
            prediction_tokens_in_gold_stratum(
                mapped,
                gold,
                overlap=False,
                speaker_aware=True,
            ),
        )
        diarization = metrics["diarization"]
        totals["word_errors"] += errors
        totals["words"] += words
        totals["speaker_word_errors"] += sa_errors
        totals["speaker_words"] += sa_words
        totals["overlap_word_errors"] += overlap_errors
        totals["overlap_words"] += overlap_words
        totals["non_overlap_word_errors"] += non_overlap_errors
        totals["non_overlap_words"] += non_overlap_words
        row = {
            "call_id": call_id,
            "condition": call["condition"],
            "speaker_mapping": word_mapping,
            "diarization_speaker_mapping": turn_mapping,
            "word_accuracy": round(1 - errors / max(words, 1), 4),
            "speaker_attributed_accuracy": round(1 - sa_errors / max(sa_words, 1), 4),
            "overlap_word_accuracy": (
                round(1 - overlap_errors / overlap_words, 4)
                if overlap_words
                else None
            ),
            "overlap_speaker_attributed_accuracy": (
                round(1 - overlap_sa_errors / overlap_sa_words, 4)
                if overlap_sa_words
                else None
            ),
            "non_overlap_word_accuracy": (
                round(1 - non_overlap_errors / non_overlap_words, 4)
                if non_overlap_words
                else None
            ),
            "non_overlap_speaker_attributed_accuracy": (
                round(1 - non_overlap_sa_errors / non_overlap_sa_words, 4)
                if non_overlap_sa_words
                else None
            ),
            "diarization_error_rate": diarization.get("diarization_error_rate"),
            "non_overlap_diarization_error_rate": diarization.get(
                "non_overlap_diarization_error_rate"
            ),
            "overlap_recall": diarization.get("overlap_recall"),
            "scored_speech_sec": diarization.get("scored_speech_sec"),
            "counts": {
                "word_errors": errors,
                "words": words,
                "speaker_word_errors": sa_errors,
                "speaker_words": sa_words,
                "overlap_word_errors": overlap_errors,
                "overlap_words": overlap_words,
                "overlap_speaker_word_errors": overlap_sa_errors,
                "overlap_speaker_words": overlap_sa_words,
                "non_overlap_word_errors": non_overlap_errors,
                "non_overlap_words": non_overlap_words,
                "non_overlap_speaker_word_errors": non_overlap_sa_errors,
                "non_overlap_speaker_words": non_overlap_sa_words,
            },
        }
        rows.append(row)
        condition_totals.setdefault(call["condition"], {"rows": []})["rows"].append(row)
    if source_mismatches:
        raise ValueError(
            "Prediction source_id does not match the benchmark audio: "
            + ", ".join(source_mismatches)
        )
    if not rows:
        raise ValueError("No benchmark calls were selected")
    def accuracy(error_key: str, word_key: str) -> float | None:
        return round(1 - totals[error_key] / totals[word_key], 4) if totals[word_key] else None
    def summarize(selected_rows: list[dict]) -> dict:
        summed = {
            key: sum(int(row["counts"][key]) for row in selected_rows)
            for key in selected_rows[0]["counts"]
        }

        def selected_accuracy(error_key: str, word_key: str) -> float | None:
            return (
                round(1 - summed[error_key] / summed[word_key], 4)
                if summed[word_key]
                else None
            )

        def mean_metric(key: str) -> float | None:
            values = [float(row[key]) for row in selected_rows if row[key] is not None]
            return round(sum(values) / len(values), 4) if values else None

        return {
            "call_count": len(selected_rows),
            "word_accuracy": selected_accuracy("word_errors", "words"),
            "speaker_attributed_accuracy": selected_accuracy(
                "speaker_word_errors", "speaker_words"
            ),
            "overlap_word_accuracy": selected_accuracy(
                "overlap_word_errors", "overlap_words"
            ),
            "overlap_speaker_attributed_accuracy": selected_accuracy(
                "overlap_speaker_word_errors", "overlap_speaker_words"
            ),
            "non_overlap_word_accuracy": selected_accuracy(
                "non_overlap_word_errors", "non_overlap_words"
            ),
            "non_overlap_speaker_attributed_accuracy": selected_accuracy(
                "non_overlap_speaker_word_errors", "non_overlap_speaker_words"
            ),
            "macro_mean_diarization_error_rate": mean_metric(
                "diarization_error_rate"
            ),
            "macro_mean_non_overlap_diarization_error_rate": mean_metric(
                "non_overlap_diarization_error_rate"
            ),
            "macro_mean_overlap_recall": mean_metric("overlap_recall"),
        }

    summary = summarize(rows)
    return {
        "schema_version": 1,
        "benchmark_type": manifest["benchmark_type"],
        "label": label,
        "source_identity_verified_count": source_identity_verified_count,
        **summary,
        "conditions": {
            condition: summarize(value["rows"])
            for condition, value in condition_totals.items()
        },
        "mapping_policy": (
            "provider-native semantic operator/customer roles"
            if mapping_policy == "native_roles"
            else (
                "independent optimal temporal word-speaker and "
                "diarization-speaker permutations; measures attribution/"
                "diarization, not semantic role identity"
            )
        ),
        "promotion_allowed": False,
        "calls": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--calls", nargs="+")
    parser.add_argument(
        "--mapping-policy",
        choices=("optimal_temporal", "native_roles"),
        default="optimal_temporal",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(
        packet=args.packet.resolve(),
        predictions=args.predictions.resolve(),
        label=args.label,
        mapping_policy=args.mapping_policy,
        calls=set(args.calls) if args.calls else None,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "calls"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
