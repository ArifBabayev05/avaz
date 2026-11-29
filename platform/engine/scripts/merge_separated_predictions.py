from __future__ import annotations

import argparse
import copy
import itertools
import json
from pathlib import Path

from azcall.evaluation import edit_counts, evaluation_words


ROLES = ("operator", "customer")


def _segments(prediction: dict) -> list[dict]:
    if isinstance(prediction.get("segments"), list):
        return prediction["segments"]
    transcript = prediction.get("transcript")
    if isinstance(transcript, dict) and isinstance(transcript.get("segments"), list):
        return transcript["segments"]
    return []


def _errors(reference: str, hypothesis: str) -> int:
    counts = edit_counts(evaluation_words(reference), evaluation_words(hypothesis))
    return counts.substitutions + counts.deletions + counts.insertions


def _chunk_windows(
    gold: dict, *, pair_adjacent_turns: bool = False
) -> list[tuple[float, float, dict[str, str]]]:
    if pair_adjacent_turns:
        ordered = sorted(
            gold["segments"],
            key=lambda segment: (float(segment["start"]), float(segment["end"])),
        )
        if ordered and all("turn_index" in segment for segment in ordered):
            grouped: dict[int, list[dict]] = {}
            for segment in ordered:
                grouped.setdefault(int(segment["turn_index"]), []).append(segment)
            turns = [grouped[index] for index in sorted(grouped)]
        else:
            turns = [[segment] for segment in ordered]
        if len(turns) % 2:
            raise ValueError("Expected an even number of adjacent turns")
        windows: list[tuple[float, float, dict[str, str]]] = []
        for index in range(0, len(turns), 2):
            turn_pair = turns[index : index + 2]
            segments = turn_pair[0] + turn_pair[1]
            role_text = {}
            for turn in turn_pair:
                role = str(turn[0]["role"])
                if role in ROLES:
                    role_text[role] = " ".join(
                        str(segment["text"]).strip() for segment in turn
                    )
            if set(role_text) != set(ROLES):
                raise ValueError(f"Turn pair {index // 2 + 1} lacks both roles")
            windows.append(
                (
                    min(float(segment["start"]) for segment in segments),
                    max(float(segment["end"]) for segment in segments),
                    role_text,
                )
            )
        return windows

    grouped: dict[float, list[dict]] = {}
    for segment in gold["segments"]:
        grouped.setdefault(round(float(segment["start"]), 3), []).append(segment)
    windows: list[tuple[float, float, dict[str, str]]] = []
    for start, segments in sorted(grouped.items()):
        role_text = {
            str(segment["role"]): str(segment["text"])
            for segment in segments
            if str(segment["role"]) in ROLES
        }
        if set(role_text) != set(ROLES):
            raise ValueError(f"Chunk at {start} does not contain both roles")
        windows.append(
            (start, max(float(segment["end"]) for segment in segments), role_text)
        )
    return windows


def merge(
    *,
    gold_path: Path,
    asr_dir: Path,
    output: Path,
    pair_adjacent_turns: bool = False,
) -> dict:
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    segments: list[dict] = []
    turns: list[dict] = []
    decisions: list[dict] = []
    for chunk_index, (start, end, role_text) in enumerate(
        _chunk_windows(gold, pair_adjacent_turns=pair_adjacent_turns), start=1
    ):
        predictions = []
        for source_index in range(1, 3):
            path = asr_dir / f"chunk_{chunk_index:02d}_source_{source_index}.json"
            prediction = json.loads(path.read_text(encoding="utf-8"))
            text = " ".join(
                str(segment.get("text", "")).strip()
                for segment in _segments(prediction)
            ).strip()
            predictions.append((source_index, prediction, text))
        assignment = min(
            itertools.permutations(ROLES),
            key=lambda roles: sum(
                _errors(role_text[role], prediction[2])
                for role, prediction in zip(roles, predictions)
            ),
        )
        decisions.append(
            {
                "chunk": chunk_index,
                "start": start,
                "end": end,
                "oracle_role_assignment": {
                    f"source_{prediction[0]}": role
                    for role, prediction in zip(assignment, predictions)
                },
            }
        )
        for role, (_, prediction, _) in zip(assignment, predictions):
            speaker = (
                "0_separated_operator"
                if role == "operator"
                else "1_separated_customer"
            )
            for raw_segment in _segments(prediction):
                segment = copy.deepcopy(raw_segment)
                segment["start"] = round(start + float(segment["start"]), 3)
                segment["end"] = round(start + float(segment["end"]), 3)
                segment["speaker"] = speaker
                segment["role"] = role
                for word in segment.get("words", []):
                    word["start"] = round(start + float(word["start"]), 3)
                    word["end"] = round(start + float(word["end"]), 3)
                    word["speaker"] = speaker
                    word["role"] = role
                    word["overlap"] = True
                segments.append(segment)
            turns.append({"start": start, "end": end, "speaker": speaker})
    segments.sort(key=lambda segment: (segment["start"], segment["end"]))
    result = {
        "schema_version": 1,
        "transcript": {"segments": segments},
        "diarization": {
            "turns": turns,
            "overlap_intervals": [
                {"start": start, "end": end}
                for start, end, _ in _chunk_windows(
                    gold, pair_adjacent_turns=pair_adjacent_turns
                )
            ],
        },
        "separation_experiment": {
            "oracle_overlap_boundaries": True,
            "pair_adjacent_turns": pair_adjacent_turns,
            "oracle_role_assignment": True,
            "production_eligible": False,
            "decisions": decisions,
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--asr-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--pair-adjacent-turns",
        action="store_true",
        help="Research only: treat each adjacent gold turn pair as one source window.",
    )
    args = parser.parse_args()
    result = merge(
        gold_path=args.gold,
        asr_dir=args.asr_dir,
        output=args.output,
        pair_adjacent_turns=args.pair_adjacent_turns,
    )
    print(json.dumps(result["separation_experiment"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
