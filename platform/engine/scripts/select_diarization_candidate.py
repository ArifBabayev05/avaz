from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _union_duration(intervals: list[tuple[float, float]]) -> float:
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return sum(end - start for start, end in merged)


def _quality_signals(candidate: dict, duration_sec: float) -> dict:
    turns = list(candidate.get("diarization", {}).get("turns", []))
    by_speaker: dict[str, float] = {}
    intervals: list[tuple[float, float]] = []
    for turn in turns:
        start = float(turn.get("start", 0.0))
        end = float(turn.get("end", start))
        if end <= start:
            continue
        speaker = str(turn.get("speaker", "unknown"))
        by_speaker[speaker] = by_speaker.get(speaker, 0.0) + end - start
        intervals.append((start, end))
    ranked = sorted(by_speaker.values(), reverse=True)
    total_activity = sum(ranked)
    speech_coverage = _union_duration(intervals) / max(duration_sec, 1e-9)
    second_speaker_share = (
        ranked[1] / max(total_activity, 1e-9) if len(ranked) >= 2 else 0.0
    )
    return {
        "speaker_count": len(ranked),
        "speech_coverage": round(speech_coverage, 4),
        "second_speaker_activity_share": round(second_speaker_share, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select candidate diarization only when its activity is credible"
    )
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--candidate-raw-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-speech-coverage", type=float, default=0.5)
    parser.add_argument("--min-second-speaker-share", type=float, default=0.15)
    args = parser.parse_args()

    packet = args.packet.resolve()
    baseline_root = args.baseline_dir.resolve()
    candidate_root = args.candidate_dir.resolve()
    raw_root = args.candidate_raw_dir.resolve()
    output_root = args.output_dir.resolve()
    manifest = _read(packet / "tasks.json")
    selected = 0
    rows: list[dict] = []
    for call in manifest.get("calls", []):
        call_id = str(call["call_id"])
        baseline = _read(baseline_root / f"{call_id}.json")
        candidate = _read(candidate_root / f"{call_id}.json")
        raw = _read(raw_root / f"{call_id}.json")
        duration = float(call.get("audio_duration_sec") or 0.0)
        signals = _quality_signals(raw, duration)
        reasons: list[str] = []
        if signals["speaker_count"] < 2:
            reasons.append("fewer_than_two_active_speakers")
        if signals["speech_coverage"] < args.min_speech_coverage:
            reasons.append("insufficient_speech_coverage")
        if (
            signals["second_speaker_activity_share"]
            < args.min_second_speaker_share
        ):
            reasons.append("insufficient_second_speaker_activity")
        use_candidate = not reasons
        result = copy.deepcopy(candidate if use_candidate else baseline)
        result["diarization_selector"] = {
            "strategy": "activity_coverage_guard_v1",
            "selected": "candidate" if use_candidate else "baseline",
            "signals": signals,
            "thresholds": {
                "min_speech_coverage": args.min_speech_coverage,
                "min_second_speaker_activity_share": args.min_second_speaker_share,
            },
            "rejection_reasons": reasons,
            "promotion_allowed": False,
        }
        _write(output_root / f"{call_id}.json", result)
        selected += int(use_candidate)
        rows.append(
            {
                "call_id": call_id,
                "selected": result["diarization_selector"]["selected"],
                "signals": signals,
                "rejection_reasons": reasons,
            }
        )
        print(
            f"{call_id}: {result['diarization_selector']['selected']} {signals}",
            flush=True,
        )
    _write(
        output_root / "summary.json",
        {
            "schema_version": 1,
            "strategy": "activity_coverage_guard_v1",
            "call_count": len(rows),
            "candidate_selected_count": selected,
            "baseline_selected_count": len(rows) - selected,
            "rows": rows,
            "promotion_allowed": False,
        },
    )


if __name__ == "__main__":
    main()
