from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from azcall.evaluation import character_tokens, edit_counts
from azcall.quality import normalized_words


def _prediction_text(result: dict) -> str:
    direct = str(result.get("text") or "").strip()
    if direct:
        return direct
    transcript = result.get("transcript", {})
    direct = str(transcript.get("text") or "").strip()
    if direct:
        return direct
    return " ".join(
        str(segment.get("text") or "").strip()
        for segment in transcript.get("segments", [])
        if str(segment.get("text") or "").strip()
    )


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _candidate_identity(entries: list[tuple[str, dict]]) -> dict:
    rows = [
        {
            "call_id": call_id,
            "source_id": str(result.get("source_id") or ""),
            "result_sha256": _canonical_sha256(result),
        }
        for call_id, result in sorted(entries, key=lambda item: item[0])
    ]
    configuration_values = [
        str(result.get("configuration_digest") or "").strip()
        for _, result in entries
    ]
    configuration_digests = sorted(
        {value for value in configuration_values if value}
    )
    configuration_digest_count = sum(bool(value) for value in configuration_values)
    return {
        "result_count": len(rows),
        "result_set_sha256": _canonical_sha256(rows),
        "configuration_digests": configuration_digests,
        "configuration_digest_count": configuration_digest_count,
        "configuration_digest_coverage": round(
            configuration_digest_count / max(len(rows), 1), 4
        ),
        "configuration_coherent": (
            not configuration_digests
            or (
                len(configuration_digests) == 1
                and configuration_digest_count == len(rows)
            )
        ),
        "providers": sorted(
            {
                str(result.get("provider"))
                for _, result in entries
                if str(result.get("provider") or "").strip()
            }
        ),
        "models": sorted(
            {
                str(result.get("model"))
                for _, result in entries
                if str(result.get("model") or "").strip()
            }
        ),
    }


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(percentile * len(ordered)) - 1)]


def evaluate(*, packet: Path, predictions: Path, label: str) -> dict:
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    rows: list[dict] = []
    totals = {"substitutions": 0, "deletions": 0, "insertions": 0, "words": 0}
    char_totals = {"errors": 0, "characters": 0}
    missing: list[str] = []
    source_mismatches: list[str] = []
    source_identity_verified_count = 0
    identity_entries: list[tuple[str, dict]] = []
    for call in manifest.get("calls", []):
        call_id = str(call["call_id"])
        prediction_path = predictions / f"{call_id}.json"
        if not prediction_path.is_file():
            missing.append(call_id)
            continue
        result = json.loads(prediction_path.read_text(encoding="utf-8"))
        if result.get("status") == "failed":
            missing.append(call_id)
            continue
        expected_source_id = str(call.get("source_id") or "").strip()
        actual_source_id = str(result.get("source_id") or "").strip()
        if expected_source_id:
            if actual_source_id != expected_source_id:
                source_mismatches.append(call_id)
                continue
            source_identity_verified_count += 1
        identity_entries.append((call_id, result))
        gold = json.loads((packet / call["gold_file"]).read_text(encoding="utf-8"))
        reference = normalized_words(gold["segments"][0]["text"])
        hypothesis = normalized_words(_prediction_text(result))
        edits = edit_counts(reference, hypothesis)
        char_edits = edit_counts(
            character_tokens(reference), character_tokens(hypothesis)
        )
        totals["substitutions"] += edits.substitutions
        totals["deletions"] += edits.deletions
        totals["insertions"] += edits.insertions
        totals["words"] += edits.reference_length
        char_totals["errors"] += (
            char_edits.substitutions + char_edits.deletions + char_edits.insertions
        )
        char_totals["characters"] += char_edits.reference_length
        rows.append(
            {
                "call_id": call_id,
                "duration_bucket": call.get("duration_bucket"),
                "reference_words": edits.reference_length,
                "hypothesis_words": len(hypothesis),
                "wer": round(edits.rate, 4),
                "cer": round(char_edits.rate, 4),
                "substitutions": edits.substitutions,
                "deletions": edits.deletions,
                "insertions": edits.insertions,
                "exact_match": reference == hypothesis,
            }
        )
    if missing:
        raise ValueError(f"Missing or failed predictions: {', '.join(missing)}")
    if source_mismatches:
        raise ValueError(
            "Prediction source_id does not match the benchmark audio: "
            + ", ".join(source_mismatches)
        )

    word_errors = totals["substitutions"] + totals["deletions"] + totals["insertions"]
    denominator = max(totals["words"], 1)
    clip_wers = [row["wer"] for row in rows]
    candidate_identity = _candidate_identity(identity_entries)
    if not candidate_identity["configuration_coherent"]:
        raise ValueError(
            "Prediction set mixes checkpoint configurations or has partial "
            "configuration-digest coverage"
        )
    summary = {
        "schema_version": 1,
        "benchmark_type": "public_human_gold_stt",
        "label": label,
        "dataset": str(manifest.get("dataset") or "google/fleurs"),
        "dataset_revision": manifest.get("dataset_revision"),
        "configuration": str(manifest.get("configuration") or "az_az"),
        "source_split": str(manifest.get("source_split") or "unknown"),
        "source_tsv_sha256": manifest.get("source_tsv_sha256"),
        "selection_strategy": manifest.get("selection_strategy"),
        "packet_manifest_sha256": _canonical_sha256(manifest),
        "audio_transform": str(
            manifest.get("audio_transform") or "8khz_mono_pcm16"
        ),
        "license": str(manifest.get("license") or "CC-BY-4.0"),
        "clip_count": len(rows),
        "audio_duration_sec": round(
            sum(float(call.get("audio_duration_sec") or 0) for call in manifest["calls"]),
            3,
        ),
        "reference_words": totals["words"],
        "source_identity_verified_count": source_identity_verified_count,
        "candidate_identity": candidate_identity,
        "micro_wer": round(word_errors / denominator, 4),
        "micro_cer": round(
            char_totals["errors"] / max(char_totals["characters"], 1), 4
        ),
        "substitution_rate": round(totals["substitutions"] / denominator, 4),
        "deletion_rate": round(totals["deletions"] / denominator, 4),
        "insertion_rate": round(totals["insertions"] / denominator, 4),
        "mean_clip_wer": round(sum(clip_wers) / max(len(clip_wers), 1), 4),
        "p90_clip_wer": round(_percentile(clip_wers, 0.9) or 0.0, 4),
        "exact_match_count": sum(row["exact_match"] for row in rows),
        "accuracy_scope": "public_read_speech_text_only_not_call_center_roles",
        "calls": rows,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate STT against FLEURS gold")
    parser.add_argument("--packet", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = evaluate(
        packet=Path(args.packet).resolve(),
        predictions=Path(args.predictions).resolve(),
        label=args.label,
    )
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in result.items() if key != "calls"}, indent=2))


if __name__ == "__main__":
    main()
