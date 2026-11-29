from __future__ import annotations

import argparse
import copy
import json
from difflib import SequenceMatcher
from pathlib import Path

from azcall.quality import normalized_words
from azcall.transcript_adjudicator import result_text


def _named_directory(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected MODEL=DIRECTORY")
    return name.strip(), Path(raw_path.strip()).resolve()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _tokens(result: dict) -> list[str]:
    text = result_text(result).strip()
    if not text:
        text = " ".join(
            str(segment.get("text", "")).strip()
            for segment in result.get("transcript", {}).get("segments", [])
            if str(segment.get("text", "")).strip()
        )
    return normalized_words(text)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select the transcript medoid from repeated full-call passes"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument("--candidate-set", action="append", type=_named_directory, required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if len(args.candidate_set) < 3:
        parser.error("At least three candidate sets are required")

    packet = Path(args.packet).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = _read_json(packet / "tasks.json")
    rows: list[dict] = []
    for index, call in enumerate(manifest.get("calls", []), start=1):
        call_id = str(call["call_id"])
        candidates = [
            (name, _read_json(directory / f"{call_id}.json"))
            for name, directory in args.candidate_set
        ]
        token_sets = [_tokens(result) for _name, result in candidates]
        if any(not tokens for tokens in token_sets):
            raise ValueError(f"{call_id} has an empty medoid candidate")
        pairwise = [[1.0] * len(candidates) for _ in candidates]
        for left in range(len(candidates)):
            for right in range(left + 1, len(candidates)):
                ratio = SequenceMatcher(
                    None, token_sets[left], token_sets[right], autojunk=False
                ).ratio()
                pairwise[left][right] = ratio
                pairwise[right][left] = ratio
        scores = [
            sum(row[position] for position in range(len(candidates)) if position != row_index)
            / (len(candidates) - 1)
            for row_index, row in enumerate(pairwise)
        ]
        selected_index = max(range(len(candidates)), key=lambda item: (scores[item], -item))
        selected_name, selected_result = candidates[selected_index]
        result = copy.deepcopy(selected_result)
        result["medoid_selection"] = {
            "strategy": "highest_mean_pairwise_sequence_similarity_v1",
            "selected_candidate": selected_name,
            "selected_score": round(scores[selected_index], 4),
            "candidates": [
                {
                    "name": name,
                    "word_count": len(token_sets[position]),
                    "mean_similarity": round(scores[position], 4),
                }
                for position, (name, _candidate) in enumerate(candidates)
            ],
        }
        destination = output / f"{call_id}.json"
        temporary = destination.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(destination)
        rows.append(
            {
                "call_id": call_id,
                "selected_candidate": selected_name,
                "selected_score": round(scores[selected_index], 4),
            }
        )
        print(
            f"[{index}/{len(manifest['calls'])}] {call_id}: "
            f"selected={selected_name} score={scores[selected_index]:.4f}",
            flush=True,
        )
    (output / "summary.json").write_text(
        json.dumps(
            {"schema_version": 1, "call_count": len(rows), "calls": rows},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
