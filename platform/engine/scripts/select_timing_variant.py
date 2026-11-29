from __future__ import annotations

import argparse
import json
from difflib import SequenceMatcher
from pathlib import Path
from statistics import median

from azcall.quality import normalized_words
from azcall.transcript_adjudicator import result_text


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _agreement(candidate: dict, peers: list[dict]) -> float:
    tokens = normalized_words(result_text(candidate))
    if not tokens:
        return 0.0
    scores = [
        SequenceMatcher(
            None,
            tokens,
            normalized_words(result_text(peer)),
            autojunk=False,
        ).ratio()
        for peer in peers
        if normalized_words(result_text(peer))
    ]
    return float(median(scores)) if scores else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select a timing/speaker variant by independent text agreement"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument("--text-dir", action="append", required=True)
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--variant-dir", required=True)
    parser.add_argument("--variant-margin", type=float, default=0.0)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    packet = Path(args.packet).resolve()
    text_dirs = [Path(value).resolve() for value in args.text_dir]
    base_dir = Path(args.base_dir).resolve()
    variant_dir = Path(args.variant_dir).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    calls = _read(packet / "tasks.json").get("calls", [])
    rows: list[dict] = []
    for call in calls:
        call_id = str(call["call_id"])
        peers = [_read(root / f"{call_id}.json") for root in text_dirs]
        base = _read(base_dir / f"{call_id}.json")
        variant = _read(variant_dir / f"{call_id}.json")
        base_score = _agreement(base, peers)
        variant_score = _agreement(variant, peers)
        use_variant = variant_score > base_score + args.variant_margin
        chosen = variant if use_variant else base
        destination = output / f"{call_id}.json"
        destination.write_text(
            json.dumps(chosen, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        rows.append(
            {
                "call_id": call_id,
                "selected": "variant" if use_variant else "base",
                "base_agreement": round(base_score, 4),
                "variant_agreement": round(variant_score, 4),
            }
        )
    (output / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "variant_margin": args.variant_margin,
                "variant_selected_count": sum(
                    row["selected"] == "variant" for row in rows
                ),
                "calls": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
