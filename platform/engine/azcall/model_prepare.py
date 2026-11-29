from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


DEFAULT_MODEL = "LocalDoc/azerbaijani-whisper-turbo"
REQUIRED_MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
)
OPTIONAL_MODEL_FILES = (
    "generation_config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
)


def normalized_tokenizer_config(config: dict) -> dict:
    normalized = dict(config)
    if isinstance(normalized.get("extra_special_tokens"), list):
        normalized.pop("extra_special_tokens")
    return normalized


def faster_whisper_preprocessor_config(processor_config: dict) -> dict:
    feature_extractor = dict(processor_config.get("feature_extractor", {}))
    if not feature_extractor:
        raise ValueError("processor_config.json has no feature_extractor block")
    feature_extractor["processor_class"] = processor_config.get(
        "processor_class", "WhisperProcessor"
    )
    return feature_extractor


def _materialize(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    if source.name == "model.safetensors":
        try:
            os.link(source.resolve(), destination)
            return
        except OSError:
            pass
    shutil.copy2(source, destination)


def prepare_model(
    model_id: str,
    source_dir: Path,
    output_dir: Path,
    quantization: str,
    force: bool,
) -> Path:
    from ctranslate2.converters import TransformersConverter
    from huggingface_hub import snapshot_download

    snapshot = Path(
        snapshot_download(
            repo_id=model_id,
            allow_patterns=list(REQUIRED_MODEL_FILES + OPTIONAL_MODEL_FILES),
        )
    )
    source_dir.mkdir(parents=True, exist_ok=True)
    for filename in REQUIRED_MODEL_FILES:
        source = snapshot / filename
        if not source.is_file():
            raise FileNotFoundError(f"Model repository is missing {filename}")
        _materialize(source, source_dir / filename)
    for filename in OPTIONAL_MODEL_FILES:
        source = snapshot / filename
        if source.is_file():
            _materialize(source, source_dir / filename)

    tokenizer_path = source_dir / "tokenizer_config.json"
    if tokenizer_path.is_file():
        tokenizer_config = normalized_tokenizer_config(
            json.loads(tokenizer_path.read_text(encoding="utf-8"))
        )
        tokenizer_path.write_text(
            json.dumps(tokenizer_config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    processor_path = source_dir / "processor_config.json"
    preprocessor_path = source_dir / "preprocessor_config.json"
    if processor_path.is_file():
        preprocessor_config = faster_whisper_preprocessor_config(
            json.loads(processor_path.read_text(encoding="utf-8"))
        )
    elif preprocessor_path.is_file():
        preprocessor_config = json.loads(
            preprocessor_path.read_text(encoding="utf-8")
        )
    else:
        raise FileNotFoundError(
            "Model repository has neither processor_config.json nor "
            "preprocessor_config.json"
        )

    converter = TransformersConverter(
        str(source_dir),
        copy_files=["tokenizer.json"],
    )
    converted = Path(
        converter.convert(
            str(output_dir),
            quantization=quantization,
            force=force,
        )
    )
    (converted / "preprocessor_config.json").write_text(
        json.dumps(
            preprocessor_config,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return converted.resolve()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare the audited Azerbaijani Whisper model for faster-whisper"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--quantization", default="float16")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    output = prepare_model(
        args.model,
        Path(args.source_dir).resolve(),
        Path(args.output_dir).resolve(),
        args.quantization,
        args.force,
    )
    print(json.dumps({"model": args.model, "output": str(output)}))


if __name__ == "__main__":
    main()
