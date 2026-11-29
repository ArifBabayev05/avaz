from __future__ import annotations

import argparse
import json
from pathlib import Path

from azcall.sortformer_diarization import SortformerDiarizer


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run the exact production Sortformer primary, conservative and "
            "recovery guards on a conversation packet"
        )
    )
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--onset", type=float, default=0.45)
    parser.add_argument("--offset", type=float, default=0.45)
    parser.add_argument("--conservative-onset", type=float, default=0.55)
    parser.add_argument("--conservative-offset", type=float, default=0.45)
    parser.add_argument("--recovery-onset", type=float, default=0.35)
    parser.add_argument("--recovery-offset", type=float, default=0.25)
    parser.add_argument("--max-speakers", type=int, default=4)
    args = parser.parse_args()

    packet = args.packet.resolve()
    output = args.output_dir.resolve()
    manifest = json.loads((packet / "tasks.json").read_text(encoding="utf-8"))
    diarizer = SortformerDiarizer(
        args.model.resolve(),
        onset=args.onset,
        offset=args.offset,
        conservative_onset=args.conservative_onset,
        conservative_offset=args.conservative_offset,
        recovery_onset=args.recovery_onset,
        recovery_offset=args.recovery_offset,
        max_speakers=args.max_speakers,
    )
    rows: list[dict] = []
    for index, call in enumerate(manifest.get("calls", []), start=1):
        call_id = str(call["call_id"])
        result = diarizer(packet / call["audio_file"])
        result.update(
            {
                "benchmark_type": "guarded_sortformer_diarization_candidate",
                "call_id": call_id,
                "source_id": call["source_id"],
                "audio_duration_sec": call.get("audio_duration_sec"),
            }
        )
        _write(output / f"{call_id}.json", result)
        rows.append(result)
        print(
            f"[{index}/{len(manifest.get('calls', []))}] {call_id}: "
            f"primary={len(result['diarization']['turns'])} "
            f"recovery={result['recovery_postprocessing_selection']['selected']}",
            flush=True,
        )

    _write(
        output / "summary.json",
        {
            "schema_version": 1,
            "strategy": "exact_production_sortformer_guard_candidate",
            "call_count": len(rows),
            "source_identity_recorded_count": sum(
                bool(row.get("source_id")) for row in rows
            ),
            "total_inference_sec": round(
                sum(float(row.get("inference_sec") or 0.0) for row in rows), 3
            ),
            "configuration": {
                "onset": args.onset,
                "offset": args.offset,
                "conservative_onset": args.conservative_onset,
                "conservative_offset": args.conservative_offset,
                "recovery_onset": args.recovery_onset,
                "recovery_offset": args.recovery_offset,
                "max_speakers": args.max_speakers,
            },
        },
    )


if __name__ == "__main__":
    main()
