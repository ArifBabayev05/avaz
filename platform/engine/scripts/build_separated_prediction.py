from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _words(result: dict, *, source: str, role: str) -> list[dict]:
    speaker = "agent" if role == "operator" else role
    return [
        {
            **copy.deepcopy(word),
            "speaker": speaker,
            "role": role,
            "separated_source": source,
            "attribution": "source_separation_stt",
        }
        for segment in result.get("transcript", {}).get("segments", [])
        for word in segment.get("words", [])
    ]


def _mark_overlap(words: list[dict]) -> None:
    for word in words:
        word["overlap"] = any(
            other["separated_source"] != word["separated_source"]
            and min(float(word["end"]), float(other["end"]))
            - max(float(word["start"]), float(other["start"]))
            >= 0.02
            for other in words
        )


def _segments(words: list[dict]) -> list[dict]:
    segments: list[dict] = []
    for word in words:
        if (
            not segments
            or segments[-1]["role"] != word["role"]
            or segments[-1]["overlap"] != word["overlap"]
            or float(word["start"]) - float(segments[-1]["end"]) > 1.0
        ):
            segments.append(
                {
                    "start": word["start"],
                    "end": word["end"],
                    "text": word["text"],
                    "speaker": word["speaker"],
                    "role": word["role"],
                    "overlap": word["overlap"],
                    "words": [word],
                }
            )
        else:
            segment = segments[-1]
            segment["end"] = max(float(segment["end"]), float(word["end"]))
            segment["text"] = f"{segment['text']} {word['text']}"
            segment["words"].append(word)
    return segments


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge separately transcribed speaker sources into one prediction"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument("--call", required=True)
    parser.add_argument("--operator-result", required=True)
    parser.add_argument("--customer-result", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    packet = Path(args.packet).resolve()
    tasks = _read_json(packet / "tasks.json")
    call = next(
        row for row in tasks.get("calls", []) if str(row.get("call_id")) == args.call
    )
    operator = _read_json(Path(args.operator_result).resolve())
    customer = _read_json(Path(args.customer_result).resolve())
    words = [
        *_words(operator, source="operator", role="operator"),
        *_words(customer, source="customer", role="customer"),
    ]
    _mark_overlap(words)
    words.sort(key=lambda word: (float(word["start"]), float(word["end"])))
    segments = _segments(words)
    result = {
        "schema_version": 1,
        "benchmark_type": "separated_speaker_stt",
        "call_id": args.call,
        "source_id": str(call["source_id"]),
        "provider": "speechbrain+soniox",
        "model": "sepformer-whamr+soniox-stt-async-v5",
        "transcript": {
            "language": "az",
            "text": " ".join(str(word["text"]) for word in words),
            "segments": segments,
        },
        "role_mapping": {"agent": "operator", "customer": "customer"},
        "role_identity": {
            "source": "source_separation_plus_context_mapping",
            "verified": False,
            "requires_human_review": True,
        },
        "summary": {
            "status": "completed",
            "word_count": len(words),
            "overlap_word_count": sum(bool(word["overlap"]) for word in words),
            "accuracy_status": "awaiting_human_reference",
        },
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
