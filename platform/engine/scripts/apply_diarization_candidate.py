from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path

from azcall.sortformer_diarization import select_equal_turn_recovery_turns


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _speaker_for_word(word: dict, turns: list[dict]) -> tuple[str, bool]:
    start = float(word.get("start", 0.0))
    end = float(word.get("end", start))
    scores: Counter[str] = Counter()
    for turn in turns:
        overlap = max(
            0.0,
            min(end, float(turn["end"])) - max(start, float(turn["start"])),
        )
        if overlap > 0:
            scores[str(turn["speaker"])] += overlap
    if not scores:
        midpoint = (start + end) / 2
        nearby = sorted(
            turns,
            key=lambda turn: min(
                abs(midpoint - float(turn["start"])),
                abs(midpoint - float(turn["end"])),
            ),
        )
        return (str(nearby[0]["speaker"]), True) if nearby else ("unknown", True)
    ranked = scores.most_common()
    ambiguous = len(ranked) > 1 and ranked[0][1] <= ranked[1][1] * 1.2
    return ranked[0][0], ambiguous


def _segments(words: list[dict]) -> list[dict]:
    segments: list[dict] = []
    for word in words:
        speaker = str(word.get("speaker", "unknown"))
        if (
            segments
            and segments[-1]["speaker"] == speaker
            and float(word["start"]) <= float(segments[-1]["end"]) + 0.5
        ):
            segment = segments[-1]
            segment["end"] = max(float(segment["end"]), float(word["end"]))
            segment["words"].append(word)
            segment["text"] = " ".join(item["text"] for item in segment["words"])
            segment["overlap"] = segment["overlap"] or bool(word.get("overlap"))
        else:
            segments.append(
                {
                    "start": word["start"],
                    "end": word["end"],
                    "speaker": speaker,
                    "role": "unknown",
                    "text": str(word.get("text", "")),
                    "words": [word],
                    "overlap": bool(word.get("overlap")),
                }
            )
    return segments


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply candidate diarization turns to fixed timestamped text"
    )
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--text-dir", type=Path, required=True)
    parser.add_argument("--diarization-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--diarization-only",
        action="store_true",
        help=(
            "Preserve transcript speaker attribution and replace only the "
            "independent diarization/overlap evidence."
        ),
    )
    parser.add_argument(
        "--baseline-recovery-only",
        action="store_true",
        help=(
            "Apply only when the production activity guard retained its "
            "baseline diarization. Requires --diarization-only."
        ),
    )
    parser.add_argument(
        "--equal-turn-extension-only",
        action="store_true",
        help=(
            "Apply diarization-only recovery only when the candidate keeps "
            "the existing speaker set and exact turn count while extending "
            "activity. Requires --diarization-only."
        ),
    )
    parser.add_argument(
        "--candidate-recovery-diarization",
        action="store_true",
        help="Read candidate timing from recovery_diarization instead of diarization.",
    )
    args = parser.parse_args()
    if args.baseline_recovery_only and not args.diarization_only:
        parser.error("--baseline-recovery-only requires --diarization-only")
    if args.equal_turn_extension_only and not args.diarization_only:
        parser.error(
            "--equal-turn-extension-only requires --diarization-only"
        )

    packet = args.packet.resolve()
    text_root = args.text_dir.resolve()
    diarization_root = args.diarization_dir.resolve()
    output_root = args.output_dir.resolve()
    manifest = _read(packet / "tasks.json")
    for call in manifest.get("calls", []):
        call_id = str(call["call_id"])
        result = copy.deepcopy(_read(text_root / f"{call_id}.json"))
        candidate = _read(diarization_root / f"{call_id}.json")
        candidate_diarization_key = (
            "recovery_diarization"
            if args.candidate_recovery_diarization
            else "diarization"
        )
        candidate_diarization = candidate.get(candidate_diarization_key, {})
        turns = list(candidate_diarization.get("turns", []))
        overlap_intervals = [
            (float(start), float(end))
            for start, end in candidate_diarization.get(
                "overlap_intervals", []
            )
        ]
        words = [
            word
            for segment in result.get("transcript", {}).get("segments", [])
            for word in segment.get("words", [])
        ]
        if args.diarization_only:
            prior_selection = result.get("ensemble", {}).get(
                "diarization_enhancement", {}
            ).get("selected")
            if prior_selection is None:
                prior_selection = result.get("diarization_selector", {}).get(
                    "selected"
                )
            if args.baseline_recovery_only and prior_selection != "baseline":
                result["experiment"] = {
                    "strategy": "baseline_recovery_candidate_diarization_timing",
                    "candidate_model": candidate.get("model"),
                    "speaker_attribution_preserved": True,
                    "selected": "existing_production_diarization",
                    "rejection_reason": "production_sortformer_already_selected",
                    "promotion_allowed": False,
                }
                _write(output_root / f"{call_id}.json", result)
                print(f"{call_id}: existing-production-diarization", flush=True)
                continue
            if args.equal_turn_extension_only:
                selected_turns, recovery_selection = (
                    select_equal_turn_recovery_turns(
                        turns,
                        list(result.get("diarization", {}).get("turns", [])),
                    )
                )
                if recovery_selection["selected"] != "recovery":
                    result["experiment"] = {
                        "strategy": (
                            "equal_turn_activity_extension_recovery_candidate"
                        ),
                        "candidate_model": candidate.get("model"),
                        "speaker_attribution_preserved": True,
                        "selected": "existing_production_diarization",
                        "guard": recovery_selection,
                        "promotion_allowed": False,
                    }
                    _write(output_root / f"{call_id}.json", result)
                    print(f"{call_id}: equal-turn-guard-retained", flush=True)
                    continue
                candidate = copy.deepcopy(candidate)
                candidate_diarization = copy.deepcopy(candidate_diarization)
                candidate_diarization["turns"] = selected_turns
            result["diarization"] = copy.deepcopy(candidate_diarization)
            result["experiment"] = {
                "strategy": (
                    "equal_turn_activity_extension_recovery_candidate"
                    if args.equal_turn_extension_only
                    else "baseline_recovery_candidate_diarization_timing"
                    if args.baseline_recovery_only
                    else "fixed_transcript_attribution_candidate_diarization_timing"
                ),
                "candidate_model": candidate.get("model"),
                "speaker_attribution_preserved": True,
                "selected": "candidate_diarization",
                "promotion_allowed": False,
            }
            if args.equal_turn_extension_only:
                result["experiment"]["guard"] = recovery_selection
            _write(output_root / f"{call_id}.json", result)
            print(f"{call_id}: diarization-only", flush=True)
            continue
        ambiguous = 0
        for word in words:
            speaker, is_ambiguous = _speaker_for_word(word, turns)
            word["speaker"] = speaker
            word["role"] = "unknown"
            word["speaker_source"] = "candidate_diarization_timing"
            word["speaker_boundary_uncertain"] = is_ambiguous
            ambiguous += int(is_ambiguous)
            start = float(word.get("start", 0.0))
            end = float(word.get("end", start))
            word["overlap"] = any(
                min(end, right) - max(start, left) >= 0.02
                for left, right in overlap_intervals
            )
        result.setdefault("transcript", {})["segments"] = _segments(words)
        result["diarization"] = copy.deepcopy(candidate["diarization"])
        result["role_mapping"] = {}
        result["experiment"] = {
            "strategy": "fixed_text_candidate_diarization_timing",
            "candidate_model": candidate.get("model"),
            "ambiguous_word_count": ambiguous,
            "promotion_allowed": False,
        }
        _write(output_root / f"{call_id}.json", result)
        print(f"{call_id}: assigned={len(words)} ambiguous={ambiguous}", flush=True)


if __name__ == "__main__":
    main()
