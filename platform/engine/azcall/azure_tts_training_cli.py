from __future__ import annotations

import argparse
import json
from pathlib import Path

from .azure_tts_training import (
    author_dialogues,
    build_azure_tts_source_manifest,
    list_azerbaijani_voices,
)
from .openrouter_stt import load_env_value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Author and voice synthetic Azerbaijani call dialogues on Azure credits"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    author = commands.add_parser("author", help="Write dialogues with an Azure OpenAI model")
    author.add_argument("--output", required=True)
    author.add_argument("--count", type=int, required=True)
    author.add_argument("--deployment", default="gpt-5.4-mini")
    author.add_argument("--seed", type=int, default=0)

    voice = commands.add_parser("voice", help="Render dialogues with Azure Speech TTS")
    voice.add_argument("--dialogues", required=True)
    voice.add_argument("--output-dir", required=True)
    voice.add_argument("--seed", type=int, default=0)
    voice.add_argument("--native-share", type=float, default=0.35)

    for sub in (author, voice):
        sub.add_argument("--env-file", default=".env")
    args = parser.parse_args()

    if args.command == "author":
        endpoint = load_env_value("AZURE_OPENAI_ENDPOINT", args.env_file)
        api_key = load_env_value("AZURE_OPENAI_API_KEY", args.env_file)
        if not endpoint or not api_key:
            raise SystemExit("AZURE_OPENAI_ENDPOINT / AZURE_OPENAI_API_KEY are missing")
        output = Path(args.output)
        if output.exists():
            raise SystemExit(f"Refusing to overwrite {output}")
        payload = author_dialogues(
            endpoint=endpoint,
            api_key=api_key,
            deployment=args.deployment,
            count=args.count,
            seed=args.seed,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"dialogues": len(payload["dialogues"]), "output": str(output)}))
        return

    region = load_env_value("AZURE_SPEECH_REGION", args.env_file)
    api_key = load_env_value("AZURE_SPEECH_KEY", args.env_file)
    if not region or not api_key:
        raise SystemExit("AZURE_SPEECH_REGION / AZURE_SPEECH_KEY are missing")
    voices = list_azerbaijani_voices(region=region, api_key=api_key)
    provenance = build_azure_tts_source_manifest(
        dialogues_path=args.dialogues,
        output_dir=args.output_dir,
        region=region,
        api_key=api_key,
        voices=voices,
        seed=args.seed,
        native_share=args.native_share,
    )
    print(
        json.dumps(
            {k: provenance[k] for k in ("dialogue_count", "source_record_count", "generated_character_count")}
            | {"voice_count": len(provenance["voices"])}
        )
    )


if __name__ == "__main__":
    main()
