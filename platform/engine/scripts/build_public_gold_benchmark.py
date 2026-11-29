from __future__ import annotations

import argparse
import json
from pathlib import Path


def _spec(value: str) -> tuple[str, str, Path]:
    parts = value.split("=", 2)
    if len(parts) != 3 or not all(parts):
        raise argparse.ArgumentTypeError("model must use id=label=evaluation-json")
    return parts[0], parts[1], Path(parts[2]).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a transcript-free public FLEURS benchmark summary"
    )
    parser.add_argument("--model", action="append", type=_spec, required=True)
    parser.add_argument("--selected", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rows: list[dict] = []
    common: dict | None = None
    for model_id, label, path in args.model:
        evaluation = json.loads(path.read_text(encoding="utf-8"))
        current = {
            "dataset": evaluation["dataset"],
            "configuration": evaluation["configuration"],
            "source_split": evaluation["source_split"],
            "audio_transform": evaluation["audio_transform"],
            "clip_count": evaluation["clip_count"],
            "audio_duration_sec": evaluation["audio_duration_sec"],
            "reference_words": evaluation["reference_words"],
            "license": evaluation["license"],
        }
        if common is not None and current != common:
            raise ValueError("Evaluation files do not describe the same gold packet")
        common = current
        rows.append(
            {
                "id": model_id,
                "label": label,
                "micro_wer": evaluation["micro_wer"],
                "micro_cer": evaluation["micro_cer"],
                "word_accuracy": round(1 - float(evaluation["micro_wer"]), 4),
                "substitution_rate": evaluation["substitution_rate"],
                "deletion_rate": evaluation["deletion_rate"],
                "insertion_rate": evaluation["insertion_rate"],
                "exact_match_count": evaluation["exact_match_count"],
            }
        )
    selected = next((row for row in rows if row["id"] == args.selected), None)
    if selected is None:
        raise ValueError("Selected model is not present in model evaluations")
    rows.sort(key=lambda row: (row["micro_wer"], row["micro_cer"], row["id"]))
    payload = {
        "schema_version": 1,
        "summary": common,
        "selected": selected,
        "models": rows,
        "scope": {
            "metric": "human-reference text WER/CER",
            "covers": "Azerbaijani 8 kHz mono read speech transcription",
            "does_not_cover": "call-center speaker roles, overlap, or private-call SA-WER",
            "private_transcripts_included": False,
        },
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
