from __future__ import annotations

import argparse
import json

from .ensemble_stt import run


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select healthy STT candidates, adjudicate text, and transfer roles"
    )
    parser.add_argument("--text-result", action="append", required=True)
    parser.add_argument("--role-result", required=True)
    parser.add_argument("--adjudicated-output", required=True)
    parser.add_argument("--hybrid-output", required=True)
    parser.add_argument("--min-confidence", type=float, default=0.82)
    parser.add_argument("--packet")
    parser.add_argument("--call-id")
    parser.add_argument(
        "--label", default="Consensus / adaptive 3-STT text + Scribe roles"
    )
    args = parser.parse_args()
    result = run(
        text_result_paths=args.text_result,
        role_result_path=args.role_result,
        adjudicated_output_path=args.adjudicated_output,
        hybrid_output_path=args.hybrid_output,
        min_confidence=args.min_confidence,
        packet_dir=args.packet,
        call_id=args.call_id,
        label=args.label,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
