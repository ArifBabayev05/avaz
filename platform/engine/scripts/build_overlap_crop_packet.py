from __future__ import annotations

import argparse
import hashlib
import json
import wave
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


def _expand_interval(
    start: float,
    end: float,
    *,
    duration: float,
    padding: float,
    minimum_duration: float,
) -> tuple[float, float]:
    start = max(0.0, start - padding)
    end = min(duration, end + padding)
    missing = max(0.0, minimum_duration - (end - start))
    start = max(0.0, start - missing / 2)
    end = min(duration, end + missing / 2)
    if end - start < minimum_duration:
        if start == 0.0:
            end = min(duration, minimum_duration)
        elif end == duration:
            start = max(0.0, duration - minimum_duration)
    return round(start, 3), round(end, 3)


def _merge_intervals(
    intervals: list[tuple[float, float]], *, gap: float
) -> list[tuple[float, float]]:
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1] + gap:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(round(start, 3), round(end, 3)) for start, end in merged]


def _crop_wav(source: Path, destination: Path, start: float, end: float) -> float:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(source), "rb") as input_audio:
        params = input_audio.getparams()
        frame_rate = input_audio.getframerate()
        start_frame = max(0, round(start * frame_rate))
        end_frame = min(input_audio.getnframes(), round(end * frame_rate))
        input_audio.setpos(start_frame)
        frames = input_audio.readframes(max(0, end_frame - start_frame))
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with wave.open(str(temporary), "wb") as output_audio:
        output_audio.setparams(params)
        output_audio.writeframes(frames)
    temporary.replace(destination)
    return round((end_frame - start_frame) / frame_rate, 3)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a Gold-free packet of local-diarization overlap windows"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument("--diarization-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--calls", nargs="*")
    parser.add_argument("--padding-sec", type=float, default=0.75)
    parser.add_argument("--minimum-duration-sec", type=float, default=3.0)
    parser.add_argument("--merge-gap-sec", type=float, default=0.25)
    args = parser.parse_args()
    if args.padding_sec < 0 or args.minimum_duration_sec <= 0:
        parser.error("Padding must be non-negative and minimum duration positive")

    packet = Path(args.packet).resolve()
    diarization_dir = Path(args.diarization_dir).resolve()
    output = Path(args.output_dir).resolve()
    source_calls = _read(packet / "tasks.json").get("calls", [])
    selected = set(args.calls or [])
    crop_calls: list[dict] = []
    for source_call in source_calls:
        call_id = str(source_call["call_id"])
        if selected and call_id not in selected:
            continue
        result = _read(diarization_dir / f"{call_id}.json")
        duration = float(result.get("audio", {}).get("duration_sec") or 0.0)
        raw_intervals = result.get("diarization", {}).get("overlap_intervals", [])
        expanded = [
            _expand_interval(
                float(interval[0]),
                float(interval[1]),
                duration=duration,
                padding=args.padding_sec,
                minimum_duration=args.minimum_duration_sec,
            )
            for interval in raw_intervals
            if len(interval) == 2 and float(interval[1]) > float(interval[0])
        ]
        windows = _merge_intervals(expanded, gap=args.merge_gap_sec)
        source_audio = packet / str(source_call["audio_file"])
        for index, (start, end) in enumerate(windows, start=1):
            crop_id = f"{call_id}_ov{index:02d}"
            relative_audio = Path("audio") / f"{crop_id}.wav"
            crop_duration = _crop_wav(
                source_audio, output / relative_audio, start, end
            )
            digest = hashlib.sha256(
                f"{source_call['source_id']}:{start:.3f}:{end:.3f}".encode("ascii")
            ).hexdigest()[:16]
            crop_calls.append(
                {
                    "call_id": crop_id,
                    "source_id": digest,
                    "audio_file": relative_audio.as_posix(),
                    "audio_duration_sec": crop_duration,
                    "clip_provenance": {
                        "original_call_id": call_id,
                        "original_source_id": str(source_call["source_id"]),
                        "start_sec": start,
                        "end_sec": end,
                        "selection": "local_diarization_overlap",
                    },
                }
            )

    _write(
        output / "tasks.json",
        {
            "schema_version": 1,
            "private": True,
            "targeted": True,
            "contains_audio": True,
            "contains_transcript_pii": True,
            "selection": {
                "strategy": "local_diarization_overlap_windows_v1",
                "padding_sec": args.padding_sec,
                "minimum_duration_sec": args.minimum_duration_sec,
                "merge_gap_sec": args.merge_gap_sec,
            },
            "call_count": len(crop_calls),
            "audio_duration_sec": round(
                sum(call["audio_duration_sec"] for call in crop_calls), 3
            ),
            "calls": crop_calls,
        },
    )
    print(
        json.dumps(
            {
                "call_count": len(crop_calls),
                "audio_duration_sec": round(
                    sum(call["audio_duration_sec"] for call in crop_calls), 3
                ),
                "output": str(output),
            }
        )
    )


if __name__ == "__main__":
    main()
