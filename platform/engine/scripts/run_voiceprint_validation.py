from __future__ import annotations

import argparse
import json
from pathlib import Path

from azcall.audio import load_pcm16_mono
from azcall.speaker_experiment import _content_id, diarization_from_result
from azcall.voice_roles import (
    LocalSpeakerEmbedder,
    VoiceRoleThresholds,
    clean_speaker_intervals,
    interval_duration,
    match_expected_operator,
    split_intervals,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate local voiceprints with disjoint call intervals"
    )
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--embedding-model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--calls", nargs="+", type=int, default=list(range(1, 10)))
    parser.add_argument("--min-similarity", type=float, default=0.65)
    parser.add_argument("--min-margin", type=float, default=0.12)
    parser.add_argument("--min-side-sec", type=float, default=6.0)
    parser.add_argument("--max-speaker-sec", type=float, default=30.0)
    args = parser.parse_args()

    thresholds = VoiceRoleThresholds(
        min_similarity=args.min_similarity,
        min_margin=args.min_margin,
        min_query_sec=args.min_side_sec,
        min_enrollment_sec=args.min_side_sec,
    )
    embedder = LocalSpeakerEmbedder(args.embedding_model)
    baseline_dir = Path(args.baseline_dir)
    call_reports: list[dict] = []
    all_trials: list[dict] = []
    role_trials: list[dict] = []
    private_voice_data: dict[str, dict] = {}
    skipped_calls = 0
    pipeline_query_eligible_calls = 0

    for call_number in args.calls:
        call_id = f"call_{call_number:02d}"
        prediction = json.loads(
            (baseline_dir / f"{call_id}.json").read_text(encoding="utf-8")
        )
        audio_path = Path(prediction["audio"]["path"])
        if _content_id(audio_path) != prediction.get("source_id"):
            raise ValueError(f"Audio and prediction mismatch for {call_id}")
        diarization = diarization_from_result(prediction)
        pcm16, sample_rate = load_pcm16_mono(audio_path)
        enrollment: dict[int, object] = {}
        queries: dict[int, object] = {}
        query_durations: dict[int, float] = {}
        clean_durations: dict[int, float] = {}
        for speaker in sorted(diarization.speaker_durations_sec):
            clean = clean_speaker_intervals(
                diarization,
                speaker,
                max_duration_sec=args.max_speaker_sec,
            )
            clean_durations[speaker] = interval_duration(clean)
            first, second = split_intervals(clean, min_side_sec=args.min_side_sec)
            if not first or not second:
                continue
            enrollment[speaker] = embedder.embed_pcm16(pcm16, sample_rate, first)
            queries[speaker] = embedder.embed_pcm16(pcm16, sample_rate, second)
            query_durations[speaker] = interval_duration(second)

        pipeline_query_eligible = (
            sum(
                duration >= thresholds.min_query_sec
                for duration in clean_durations.values()
            )
            >= 2
        )
        pipeline_query_eligible_calls += int(pipeline_query_eligible)

        if len(queries) < 2:
            skipped_calls += 1
            call_reports.append(
                {
                    "id": call_id,
                    "status": "insufficient_clean_disjoint_audio",
                    "pipeline_query_eligible": pipeline_query_eligible,
                }
            )
            continue

        private_voice_data[call_id] = {
            "operator_name": prediction.get("operator_name"),
            "queries": queries,
            "query_durations": query_durations,
            "operator_reference": None,
        }

        call_trials: list[dict] = []
        for expected_speaker, reference in enrollment.items():
            result = match_expected_operator(
                reference, queries, query_durations, thresholds
            )
            trial = {
                "expected_same_cluster": expected_speaker,
                "selected_speaker": result.selected_speaker,
                "selection_correct": result.selected_speaker == expected_speaker,
                "decision": result.decision,
                "accepted_correct": (
                    result.decision == "accepted"
                    and result.selected_speaker == expected_speaker
                ),
                "same_similarity": result.similarities.get(expected_speaker),
                "strongest_other_similarity": max(
                    score
                    for speaker, score in result.similarities.items()
                    if speaker != expected_speaker
                ),
                "margin": result.margin,
                "reasons": list(result.reasons),
            }
            call_trials.append(trial)
            all_trials.append(trial)

        mapping = {
            int(speaker): role
            for speaker, role in prediction.get("role_mapping", {}).items()
        }
        operator_speakers = [
            speaker for speaker, role in mapping.items() if role == "operator"
        ]
        role_trial: dict | None = None
        if prediction.get("role_confidence", 0.0) >= 0.75 and operator_speakers:
            expected_operator = operator_speakers[0]
            reference = enrollment.get(expected_operator)
            if reference is not None:
                private_voice_data[call_id]["operator_reference"] = reference
                result = match_expected_operator(
                    reference, queries, query_durations, thresholds
                )
                role_trial = {
                    "eligible": True,
                    "selection_correct": result.selected_speaker == expected_operator,
                    "decision": result.decision,
                    "accepted_correct": (
                        result.decision == "accepted"
                        and result.selected_speaker == expected_operator
                    ),
                    "margin": result.margin,
                    "reasons": list(result.reasons),
                }
                role_trials.append(role_trial)
        call_reports.append(
            {
                "id": call_id,
                "status": "tested",
                "pipeline_query_eligible": pipeline_query_eligible,
                "speaker_trial_count": len(call_trials),
                "speaker_selection_correct": sum(
                    trial["selection_correct"] for trial in call_trials
                ),
                "speaker_accepted_correct": sum(
                    trial["accepted_correct"] for trial in call_trials
                ),
                "role_trial": role_trial or {"eligible": False},
            }
        )

    impostor_trials: list[dict] = []
    for source_id, source in private_voice_data.items():
        reference = source["operator_reference"]
        source_name = source["operator_name"]
        if reference is None or not source_name:
            continue
        for target_id, target in private_voice_data.items():
            target_name = target["operator_name"]
            if source_id == target_id or not target_name or source_name == target_name:
                continue
            result = match_expected_operator(
                reference,
                target["queries"],
                target["query_durations"],
                thresholds,
            )
            impostor_trials.append(
                {
                    "false_accept": result.decision == "accepted",
                    "top_similarity": max(result.similarities.values(), default=0.0),
                    "margin": result.margin,
                }
            )

    def mean(key: str, rows: list[dict]) -> float:
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        return round(sum(values) / max(len(values), 1), 4)

    report = {
        "schema_version": 1,
        "experimental": True,
        "privacy": {
            "contains_audio": False,
            "contains_transcript": False,
            "contains_pii": False,
            "contains_voice_embeddings": False,
        },
        "method": {
            "description": (
                "Each diarized speaker is split into disjoint enrollment/query halves; "
                "overlap audio is excluded before local embedding."
            ),
            "human_role_accuracy_claim": False,
            "thresholds": {
                "min_similarity": thresholds.min_similarity,
                "min_margin": thresholds.min_margin,
                "min_query_sec": thresholds.min_query_sec,
                "min_enrollment_sec": thresholds.min_enrollment_sec,
                "max_speaker_sec": args.max_speaker_sec,
            },
        },
        "aggregate": {
            "requested_calls": len(args.calls),
            "tested_calls": len(args.calls) - skipped_calls,
            "skipped_calls": skipped_calls,
            "pipeline_query_eligible_calls": pipeline_query_eligible_calls,
            "speaker_trials": len(all_trials),
            "speaker_selection_correct": sum(
                trial["selection_correct"] for trial in all_trials
            ),
            "speaker_accepted_correct": sum(
                trial["accepted_correct"] for trial in all_trials
            ),
            "mean_same_similarity": mean("same_similarity", all_trials),
            "mean_strongest_other_similarity": mean(
                "strongest_other_similarity", all_trials
            ),
            "mean_margin": mean("margin", all_trials),
            "min_same_similarity": round(
                min(
                    (trial["same_similarity"] for trial in all_trials),
                    default=0.0,
                ),
                4,
            ),
            "max_same_call_other_similarity": round(
                max(
                    (trial["strongest_other_similarity"] for trial in all_trials),
                    default=0.0,
                ),
                4,
            ),
            "high_confidence_role_trials": len(role_trials),
            "role_selection_correct": sum(
                trial["selection_correct"] for trial in role_trials
            ),
            "role_accepted_correct": sum(
                trial["accepted_correct"] for trial in role_trials
            ),
            "cross_call_impostor_trials": len(impostor_trials),
            "cross_call_false_accepts": sum(
                trial["false_accept"] for trial in impostor_trials
            ),
            "cross_call_false_accept_rate": round(
                sum(trial["false_accept"] for trial in impostor_trials)
                / max(len(impostor_trials), 1),
                4,
            ),
            "max_impostor_similarity": round(
                max(
                    (trial["top_similarity"] for trial in impostor_trials),
                    default=0.0,
                ),
                4,
            ),
        },
        "calls": call_reports,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(output)
    print(json.dumps(report["aggregate"], ensure_ascii=False))


if __name__ == "__main__":
    main()
