from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .elevenlabs_tts_training import build_tts_source_manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a research-only Azerbaijani call-center TTS source manifest"
    )
    parser.add_argument("--dialogues", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--operator-voice", action="append", required=True)
    parser.add_argument("--customer-voice", action="append", required=True)
    parser.add_argument("--model-id", default="eleven_v3")
    args = parser.parse_args()
    api_key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
    provenance = build_tts_source_manifest(
        dialogues_path=args.dialogues,
        output_dir=args.output,
        api_key=api_key,
        operator_voices=args.operator_voice,
        customer_voices=args.customer_voice,
        model_id=args.model_id,
    )
    print(json.dumps(provenance, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
