from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def normalize_tokenizer_config(config: dict) -> dict:
    """Normalize Transformers 5 Whisper metadata for 4.x/CT2 converters."""
    normalized = dict(config)
    extra = normalized.get("extra_special_tokens")
    if isinstance(extra, list):
        normalized.pop("extra_special_tokens")
        normalized["additional_special_tokens"] = extra
    return normalized


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a pinned local Whisper checkpoint for CT2 conversion"
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--preprocessor-template", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()

    source = Path(args.source).resolve()
    output = Path(args.output).resolve()
    preprocessor = Path(args.preprocessor_template).resolve()
    required = {
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    }
    missing = sorted(name for name in required if not (source / name).is_file())
    if missing:
        raise ValueError(f"Checkpoint is missing required files: {missing}")
    if not preprocessor.is_file():
        raise ValueError("Preprocessor template does not exist")

    output.mkdir(parents=True, exist_ok=True)
    for name in sorted(required - {"tokenizer_config.json"}):
        shutil.copy2(source / name, output / name)

    tokenizer_config = json.loads(
        (source / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    (output / "tokenizer_config.json").write_text(
        json.dumps(
            normalize_tokenizer_config(tokenizer_config),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    shutil.copy2(preprocessor, output / "preprocessor_config.json")
    (output / "checkpoint_metadata.json").write_text(
        json.dumps(
            {
                "model_id": args.model_id,
                "revision": args.revision,
                "tokenizer_metadata_normalized": True,
                "audio_uploaded": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
