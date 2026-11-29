from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from azcall.evaluation import edit_counts, evaluation_words, gold_tokens
from azcall.hybrid_stt import (
    exclude_system_segments,
    fuse_results,
    map_provider_speaker_roles,
    merge_local_diarization,
)
from azcall.production_ensemble import (
    PRODUCTION_ROVER_CONFIDENCE,
    PRODUCTION_ROVER_WEIGHTS,
    _result_token_confidences,
)
from azcall.rover import (
    RoverToken,
    _align_to_anchor,
    fuse as rover_fuse,
    fuse_confidence_weighted,
    restore_consensus_clock_tokens,
    select_aligned_tokens,
    tokenize,
)
from azcall.transcript_adjudicator import result_text


BASE_WEIGHTS = (0.262322, 0.283865, 0.249222, 0.188117, 0.305084, 0.122123)
CURRENT_BIAS = 0.269834
NULL_BIAS = -0.007192


def _named_directory(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected NAME=DIRECTORY")
    return name.strip(), Path(raw_path.strip()).resolve()


def _error_count(reference: list[str], hypothesis: str) -> int:
    edits = edit_counts(reference, evaluation_words(hypothesis))
    return edits.substitutions + edits.deletions + edits.insertions


def _weights(losses: list[float], mode: str, strength: float) -> list[float]:
    if mode == "none":
        return list(BASE_WEIGHTS)
    if mode == "zscore":
        center = statistics.fmean(losses)
        spread = statistics.pstdev(losses) or 1.0
        return [
            weight * math.exp(strength * (center - loss) / spread)
            for weight, loss in zip(BASE_WEIGHTS, losses)
        ]
    if mode == "winner":
        winner = min(range(len(losses)), key=losses.__getitem__)
        return [
            weight + (strength if index == winner else 0.0)
            for index, weight in enumerate(BASE_WEIGHTS)
        ]
    if mode == "rank":
        order = sorted(range(len(losses)), key=losses.__getitem__)
        rank_quality = {
            index: (len(losses) - 1 - rank) / max(1, len(losses) - 1)
            for rank, index in enumerate(order)
        }
        return [
            weight + strength * rank_quality[index]
            for index, weight in enumerate(BASE_WEIGHTS)
        ]
    raise ValueError(f"Unknown weighting mode: {mode}")


def _resolved_losses(scores: dict[str, float | None], names: list[str]) -> list[float]:
    finite = [float(scores[name]) for name in names if scores[name] is not None]
    if not finite:
        raise ValueError("Acoustic score row has no finite candidates")
    spread = statistics.pstdev(finite)
    impossible_penalty = max(finite) + max(1.0, 3.0 * spread)
    return [
        float(scores[name]) if scores[name] is not None else impossible_penalty
        for name in names
    ]


def _final_text(
    *,
    call_id: str,
    source_id: str,
    text: str,
    timing_root: Path,
    role_root: Path,
    local_root: Path,
) -> str:
    result = {
        "source_id": source_id,
        "transcript": {"language": "aze", "text": text, "segments": []},
    }
    result = fuse_results(
        text_result=result,
        role_result=json.loads(
            (timing_root / f"{call_id}.json").read_text(encoding="utf-8")
        ),
        allow_unmapped_timing=True,
    )
    result = map_provider_speaker_roles(
        role_aware_result=json.loads(
            (role_root / f"{call_id}.json").read_text(encoding="utf-8")
        ),
        provider_result=result,
        use_word_level_roles=True,
    )
    result = merge_local_diarization(
        result,
        json.loads((local_root / f"{call_id}.json").read_text(encoding="utf-8")),
    )
    return result_text(exclude_system_segments(result))


def _anchor_text(candidate_results: list[dict]) -> str:
    core = candidate_results[:4]
    texts = [result_text(candidate) for candidate in core]
    confidence_rows = []
    has_reported_confidence = False
    for candidate in core:
        confidences, reported = _result_token_confidences(candidate)
        confidence_rows.append(confidences)
        has_reported_confidence = has_reported_confidence or reported
    if has_reported_confidence:
        tokens = fuse_confidence_weighted(
            texts,
            confidence_rows,
            weights=PRODUCTION_ROVER_WEIGHTS,
            primary_index=0,
            **PRODUCTION_ROVER_CONFIDENCE,
        )
    else:
        tokens = rover_fuse(
            texts,
            weights=PRODUCTION_ROVER_WEIGHTS,
            primary_index=0,
        )
    return " ".join(token.text for token in tokens)


def _select_with_word_scores(
    *,
    anchor_text: str,
    candidate_texts: list[str],
    word_scores: list[list[float | None]],
    mode: str,
    strength: float,
) -> list[RoverToken]:
    anchor = tokenize(anchor_text)
    candidates = [tokenize(text) for text in candidate_texts]
    if any(len(candidate) != len(scores) for candidate, scores in zip(candidates, word_scores)):
        raise ValueError("Acoustic word scores do not match selector tokens")

    indexed_anchor = [
        RoverToken(str(index), token.normalized) for index, token in enumerate(anchor)
    ]
    alignments = []
    index_alignments = []
    for candidate in candidates:
        aligned, _gaps = _align_to_anchor(anchor, candidate)
        indexed_candidate = [
            RoverToken(str(index), token.normalized)
            for index, token in enumerate(candidate)
        ]
        indexed, _index_gaps = _align_to_anchor(indexed_anchor, indexed_candidate)
        alignments.append(aligned)
        index_alignments.append(indexed)

    output = []
    for position, current in enumerate(anchor):
        if any(character.isdigit() for character in current.text):
            output.append(current)
            continue
        confidences: list[float | None] = []
        for model_index, indexed in enumerate(index_alignments):
            index = indexed[position]
            confidences.append(
                None
                if index is None
                else word_scores[model_index][int(index.text)]
            )
        finite = [float(value) for value in confidences if value is not None]
        center = statistics.fmean(finite) if finite else 0.0
        spread = statistics.pstdev(finite) if len(finite) > 1 else 0.0
        log_values = [math.log(max(value, 1e-5)) for value in finite]
        log_center = statistics.fmean(log_values) if log_values else 0.0

        scores: dict[str | None, float] = defaultdict(float)
        representatives: dict[str, RoverToken] = {current.normalized: current}
        for model_index, (aligned, confidence, base_weight) in enumerate(
            zip(alignments, confidences, BASE_WEIGHTS)
        ):
            token = aligned[position]
            key = None if token is None else token.normalized
            effective = base_weight
            if confidence is not None:
                if mode == "word_zscore" and spread > 1e-9:
                    quality = (float(confidence) - center) / spread
                    effective *= math.exp(max(-3.0, min(3.0, strength * quality)))
                elif mode == "word_log":
                    quality = math.log(max(float(confidence), 1e-5)) - log_center
                    effective *= math.exp(max(-3.0, min(3.0, strength * quality)))
            scores[key] += effective
            if token is not None:
                representatives.setdefault(key, token)
        scores[current.normalized] += CURRENT_BIAS
        scores[None] += NULL_BIAS
        best_score = max(scores.values())
        winners = {key for key, score in scores.items() if score == best_score}
        if current.normalized in winners:
            winner = current
        elif None in winners:
            winner = None
        else:
            winner = representatives[sorted(str(key) for key in winners)[0]]
        if winner is not None:
            output.append(winner)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate local CTC scores as Gold-held-out selector features"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument("--scores", required=True)
    parser.add_argument("--timing-dir", required=True)
    parser.add_argument("--role-aware-dir", required=True)
    parser.add_argument("--local-dir", required=True)
    parser.add_argument("--owner-reviewer", default="reviewer-a")
    parser.add_argument(
        "--candidate-set", action="append", type=_named_directory, required=True
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if len(args.candidate_set) != len(BASE_WEIGHTS):
        raise ValueError(f"Expected {len(BASE_WEIGHTS)} selector candidates")

    packet = Path(args.packet).resolve()
    timing_root = Path(args.timing_dir).resolve()
    role_root = Path(args.role_aware_dir).resolve()
    local_root = Path(args.local_dir).resolve()
    gold_root = packet / "gold" / "owner-reviewed" / args.owner_reviewer
    tasks = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))["calls"]
    score_report = json.loads(Path(args.scores).read_text(encoding="utf-8"))
    score_rows = {str(row["call_id"]): row["scores"] for row in score_report["calls"]}
    names = [name for name, _directory in args.candidate_set]
    if names != list(score_report["candidate_names"]):
        raise ValueError("Candidate order does not match the acoustic score report")

    configurations = [("none", 0.0)]
    configurations.extend(
        ("zscore", strength)
        for strength in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0)
    )
    configurations.extend(
        ("winner", strength)
        for strength in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)
    )
    configurations.extend(
        ("rank", strength)
        for strength in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)
    )
    configurations.extend(
        ("word_zscore", strength)
        for strength in (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)
    )
    configurations.extend(
        ("word_log", strength)
        for strength in (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)
    )

    references: dict[str, list[str]] = {}
    candidate_errors = Counter()
    direct_ctc_errors = 0
    errors_by_configuration = {configuration: {} for configuration in configurations}
    reference_words = 0
    call_rows = []
    for task in tasks:
        call_id = str(task["call_id"])
        gold = json.loads((gold_root / f"{call_id}.json").read_text(encoding="utf-8"))
        reference = gold_tokens(gold)
        references[call_id] = reference
        reference_words += len(reference)
        candidate_results = []
        candidate_texts = []
        per_candidate_errors = {}
        for name, directory in args.candidate_set:
            candidate = json.loads(
                (directory / f"{call_id}.json").read_text(encoding="utf-8")
            )
            candidate_results.append(candidate)
            text = result_text(candidate)
            candidate_texts.append(text)
            errors = _error_count(reference, text)
            candidate_errors[name] += errors
            per_candidate_errors[name] = errors
        anchor = _anchor_text(candidate_results)

        losses = _resolved_losses(score_rows[call_id], names)
        acoustic_word_scores = [
            list(score_report_row)
            for score_report_row in (
                next(
                    row for row in score_report["calls"] if str(row["call_id"]) == call_id
                )["word_scores"][name]
                for name in names
            )
        ]
        acoustic_winner = min(range(len(losses)), key=losses.__getitem__)
        direct_ctc_errors += per_candidate_errors[names[acoustic_winner]]
        for configuration in configurations:
            mode, strength = configuration
            if mode.startswith("word_"):
                tokens = _select_with_word_scores(
                    anchor_text=anchor,
                    candidate_texts=candidate_texts,
                    word_scores=acoustic_word_scores,
                    mode=mode,
                    strength=strength,
                )
            else:
                tokens = select_aligned_tokens(
                    anchor,
                    candidate_texts,
                    weights=_weights(losses, mode, strength),
                    current_bias=CURRENT_BIAS,
                    null_bias=NULL_BIAS,
                    protect_numeric=True,
                )
            tokens = restore_consensus_clock_tokens(
                tokens, candidate_texts, min_support=4
            )
            hypothesis = _final_text(
                call_id=call_id,
                source_id=str(task["source_id"]),
                text=" ".join(token.text for token in tokens),
                timing_root=timing_root,
                role_root=role_root,
                local_root=local_root,
            )
            errors_by_configuration[configuration][call_id] = _error_count(
                reference, hypothesis
            )
        call_rows.append(
            {
                "call_id": call_id,
                "ctc_winner": names[acoustic_winner],
                "ctc_winner_errors": per_candidate_errors[names[acoustic_winner]],
                "candidate_errors": per_candidate_errors,
            }
        )

    call_ids = list(references)
    preference = {configuration: index for index, configuration in enumerate(configurations)}
    heldout_errors = 0
    heldout_choices = Counter()
    heldout_rows = []
    for heldout in call_ids:
        training_ids = [call_id for call_id in call_ids if call_id != heldout]
        chosen = min(
            configurations,
            key=lambda configuration: (
                sum(
                    errors_by_configuration[configuration][call_id]
                    for call_id in training_ids
                ),
                preference[configuration],
            ),
        )
        errors = errors_by_configuration[chosen][heldout]
        heldout_errors += errors
        heldout_choices[f"{chosen[0]}:{chosen[1]:g}"] += 1
        heldout_rows.append(
            {
                "call_id": heldout,
                "selected_configuration": {
                    "mode": chosen[0],
                    "strength": chosen[1],
                },
                "errors": errors,
            }
        )

    totals = {
        configuration: sum(per_call.values())
        for configuration, per_call in errors_by_configuration.items()
    }
    global_best = min(
        configurations,
        key=lambda configuration: (totals[configuration], preference[configuration]),
    )
    baseline_errors = totals[("none", 0.0)]
    oracle_errors = sum(
        min(errors_by_configuration[configuration][call_id] for configuration in configurations)
        for call_id in call_ids
    )
    report = {
        "schema_version": 1,
        "reference_words": reference_words,
        "baseline": {
            "errors": baseline_errors,
            "micro_word_accuracy": round(1 - baseline_errors / reference_words, 6),
        },
        "candidate_errors": dict(candidate_errors),
        "direct_lowest_ctc": {
            "errors": direct_ctc_errors,
            "micro_word_accuracy": round(1 - direct_ctc_errors / reference_words, 6),
        },
        "leave_one_source_out": {
            "errors": heldout_errors,
            "micro_word_accuracy": round(1 - heldout_errors / reference_words, 6),
            "improvement_errors": baseline_errors - heldout_errors,
            "configuration_counts": dict(heldout_choices),
            "calls": heldout_rows,
        },
        "global_best_diagnostic_only": {
            "mode": global_best[0],
            "strength": global_best[1],
            "errors": totals[global_best],
            "micro_word_accuracy": round(
                1 - totals[global_best] / reference_words, 6
            ),
        },
        "per_call_configuration_oracle_diagnostic_only": {
            "errors": oracle_errors,
            "micro_word_accuracy": round(1 - oracle_errors / reference_words, 6),
        },
        "configuration_totals": [
            {"mode": mode, "strength": strength, "errors": totals[(mode, strength)]}
            for mode, strength in configurations
        ],
        "calls": call_rows,
    }
    destination = Path(args.output).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in report.items() if key != "calls"}, indent=2))


if __name__ == "__main__":
    main()
