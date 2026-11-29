from __future__ import annotations

import argparse
import json

from .hybrid_stt import add_result_to_review_packet, run


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Align a text-first STT result to verified provider-native roles"
    )
    parser.add_argument("--text-result", required=True)
    parser.add_argument("--role-result", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--packet")
    parser.add_argument("--call-id")
    parser.add_argument("--label", default="Hybrid / GPT Transcribe text + Scribe v2 roles")
    args = parser.parse_args()
    result = run(
        text_result_path=args.text_result,
        role_result_path=args.role_result,
        output_path=args.output,
    )
    exported = None
    if args.packet or args.call_id:
        if not args.packet or not args.call_id:
            raise SystemExit("--packet and --call-id must be provided together")
        exported = add_result_to_review_packet(
            result_path=args.output,
            packet_dir=args.packet,
            call_id=args.call_id,
            label=args.label,
        )
    print(
        json.dumps(
            {"summary": result["summary"], "alignment": result["alignment"], "exported": exported},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
