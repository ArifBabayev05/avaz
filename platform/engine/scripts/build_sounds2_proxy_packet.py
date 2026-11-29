from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def _source_id(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def build(
    *,
    benchmark_path: Path,
    audio_dir: Path,
    output: Path,
    selected_calls: set[str],
) -> dict:
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    rows = {
        str(call["id"]): call for call in benchmark.get("calls", [])
    }
    if not selected_calls:
        selected_calls = set(rows)
    missing = sorted(selected_calls - rows.keys())
    if missing:
        raise ValueError(f"Unknown sounds_2 calls: {', '.join(missing)}")

    calls: list[dict] = []
    for call_id in sorted(selected_calls):
        call = rows[call_id]
        source_audio = audio_dir / str(call["filename"])
        if not source_audio.is_file():
            raise FileNotFoundError(source_audio)
        audio_relative = Path("audio") / f"{call_id}.wav"
        target_audio = output / audio_relative
        target_audio.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_audio, target_audio)
        source_id = _source_id(target_audio)

        segments = []
        for raw in call.get("transcript_segments", []):
            text = str(raw.get("text", "")).strip()
            role = str(raw.get("role", "unknown")).strip().lower()
            start = float(raw.get("start", 0.0))
            end = float(raw.get("end", start))
            if not text or end <= start or role not in {"operator", "customer"}:
                continue
            segments.append(
                {
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "role": role,
                    "text": text,
                    # Supplied draft segments are not valid human overlap labels.
                    "overlap": False,
                    "unintelligible": False,
                }
            )
        if not segments:
            raise ValueError(f"No usable proxy transcript for {call_id}")

        gold_relative = Path("gold") / f"{call_id}.json"
        gold_path = output / gold_relative
        gold_path.parent.mkdir(parents=True, exist_ok=True)
        gold_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "source_id": source_id,
                    "annotator": "supplied-ai-draft-proxy-not-human-gold",
                    "segments": segments,
                    "source": {
                        "dataset": "sounds_2",
                        "metric_status": "proxy_reference_not_human_gold",
                        "promotion_eligible": False,
                    },
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        calls.append(
            {
                "call_id": call_id,
                "source_id": source_id,
                "audio_file": audio_relative.as_posix(),
                "audio_duration_sec": float(call.get("duration_sec", 0.0)),
                "gold_file": gold_relative.as_posix(),
                "condition": "real_call_center_proxy_reference",
            }
        )

    manifest = {
        "schema_version": 1,
        "benchmark_type": "real_call_center_ai_draft_proxy_only",
        "private": True,
        "metric_status": "proxy_reference_not_human_gold",
        "promotion_eligible": False,
        "call_count": len(calls),
        "calls": calls,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "tasks.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a non-promotable sounds_2 AI-draft proxy packet"
    )
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--calls",
        nargs="*",
        default=[],
        help="Call ids to include; omit to include every benchmark call",
    )
    args = parser.parse_args()
    result = build(
        benchmark_path=args.benchmark.resolve(),
        audio_dir=args.audio_dir.resolve(),
        output=args.output.resolve(),
        selected_calls=set(args.calls),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
