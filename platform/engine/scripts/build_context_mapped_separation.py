from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from azcall.hybrid_stt import map_provider_speaker_roles


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _source_words(result: dict, speaker: str) -> list[dict]:
    return [
        {
            **copy.deepcopy(word),
            "speaker": speaker,
            "role": "unknown",
            "separated_source": speaker,
            "attribution": "source_separation_stt",
        }
        for segment in result.get("transcript", {}).get("segments", [])
        for word in segment.get("words", [])
    ]


def _mark_overlap(words: list[dict]) -> None:
    for word in words:
        word["overlap"] = any(
            other["speaker"] != word["speaker"]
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
            or segments[-1]["speaker"] != word["speaker"]
            or segments[-1]["overlap"] != word["overlap"]
            or float(word["start"]) - float(segments[-1]["end"]) > 1.0
        ):
            segments.append(
                {
                    "start": word["start"],
                    "end": word["end"],
                    "text": str(word["text"]),
                    "speaker": word["speaker"],
                    "role": "unknown",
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
        description="Map separated STT sources to business roles using audio context"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument("--call", required=True)
    parser.add_argument("--source-1", required=True)
    parser.add_argument("--source-2", required=True)
    parser.add_argument("--role-aware-result", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    packet = Path(args.packet).resolve()
    tasks = _read_json(packet / "tasks.json")
    call = next(
        row
        for row in tasks.get("calls", [])
        if str(row.get("call_id")) == args.call
    )
    words = [
        *_source_words(_read_json(Path(args.source_1).resolve()), "source_1"),
        *_source_words(_read_json(Path(args.source_2).resolve()), "source_2"),
    ]
    _mark_overlap(words)
    words.sort(key=lambda word: (float(word["start"]), float(word["end"])))
    provider = {
        "schema_version": 1,
        "source_id": str(call["source_id"]),
        "provider": "speechbrain+soniox",
        "model": "sepformer-libri2mix+soniox-stt-async-v5",
        "transcript": {
            "language": "az",
            "text": " ".join(str(word["text"]) for word in words),
            "segments": _segments(words),
        },
        "summary": {"word_count": len(words)},
    }
    mapped = map_provider_speaker_roles(
        role_aware_result=_read_json(Path(args.role_aware_result).resolve()),
        provider_result=provider,
        use_word_level_roles=False,
    )
    mapped["call_id"] = args.call
    mapped["role_identity"]["source"] = (
        "separated_sources_mapped_by_role_aware_token_alignment"
    )
    destination = Path(args.output).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(mapped, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
