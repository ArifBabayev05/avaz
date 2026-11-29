from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tarfile
import urllib.request
from pathlib import Path


SEGMENTATION_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-segmentation-models/"
    "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
)
SEGMENTATION_SHA256 = (
    "24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488"
)
SEGMENTATION_MEMBER = "sherpa-onnx-pyannote-segmentation-3-0/model.onnx"

EMBEDDING_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/"
    "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
)
EMBEDDING_SHA256 = (
    "1a331345f04805badbb495c775a6ddffcdd1a732567d5ec8b3d5749e3c7a5e4b"
)

DEFAULT_ASR_MODEL = "deepdml/faster-whisper-large-v3-turbo-ct2"
ASR_FILES = (
    "config.json",
    "model.bin",
    "preprocessor_config.json",
    "tokenizer.json",
    "vocabulary.json",
)

SORTFORMER_URL = (
    "https://huggingface.co/nvidia/"
    "diar_streaming_sortformer_4spk-v2.1/resolve/main/"
    "diar_streaming_sortformer_4spk-v2.1.nemo"
)
SORTFORMER_SHA256 = (
    "8abd32832159c6ac1148c926b7276f35ba34582c444e559dce1f1253fea42ef8"
)
SORTFORMER_FILENAME = "sortformer-v2.1.nemo"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_verified(url: str, destination: Path, expected_sha256: str) -> Path:
    if destination.is_file() and file_sha256(destination) == expected_sha256:
        print(f"ready: {destination.name}")
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(f"{destination.suffix}.part")
    partial.unlink(missing_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "AzCall/0.5"})
    digest = hashlib.sha256()
    downloaded = 0
    print(f"downloading: {destination.name}")
    with urllib.request.urlopen(request, timeout=60) as response, partial.open(
        "wb"
    ) as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
            digest.update(chunk)
            downloaded += len(chunk)
    actual_sha256 = digest.hexdigest()
    if actual_sha256 != expected_sha256:
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            f"Checksum mismatch for {destination.name}: {actual_sha256}"
        )
    partial.replace(destination)
    print(f"downloaded: {destination.name} ({downloaded / 1024 / 1024:.1f} MiB)")
    return destination


def extract_segmentation(archive: Path, destination: Path) -> Path:
    if destination.is_file():
        print(f"ready: {destination.name}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(f"{destination.suffix}.part")
    partial.unlink(missing_ok=True)
    with tarfile.open(archive, mode="r:bz2") as bundle:
        member = bundle.getmember(SEGMENTATION_MEMBER)
        source = bundle.extractfile(member)
        if source is None:
            raise RuntimeError("Segmentation archive does not contain model.onnx")
        with source, partial.open("wb") as output:
            shutil.copyfileobj(source, output)
    partial.replace(destination)
    print(f"prepared: {destination.name}")
    return destination


def prepare_diarization_models(destination: Path) -> None:
    cache_dir = destination / ".downloads"
    archive = download_verified(
        SEGMENTATION_URL,
        cache_dir / "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
        SEGMENTATION_SHA256,
    )
    extract_segmentation(archive, destination / "segmentation.onnx")
    download_verified(
        EMBEDDING_URL,
        destination / "speaker-embedding.onnx",
        EMBEDDING_SHA256,
    )


def prepare_sortformer_model(destination: Path) -> Path:
    return download_verified(
        SORTFORMER_URL,
        destination / SORTFORMER_FILENAME,
        SORTFORMER_SHA256,
    )


def prepare_asr_model(model_id: str, destination: Path) -> None:
    if all((destination / filename).is_file() for filename in ASR_FILES):
        print(f"ready: ASR model {model_id}")
        return
    from huggingface_hub import snapshot_download

    destination.mkdir(parents=True, exist_ok=True)
    print(f"downloading: ASR model {model_id}")
    snapshot_download(
        repo_id=model_id,
        local_dir=destination,
        allow_patterns=list(ASR_FILES),
    )
    missing = [
        filename for filename in ASR_FILES if not (destination / filename).is_file()
    ]
    if missing:
        raise RuntimeError(
            f"ASR repository {model_id} is not a CTranslate2 model; "
            f"missing: {', '.join(missing)}"
        )
    (destination / "azcall-model.json").write_text(
        json.dumps(
            {"model_id": model_id, "format": "ctranslate2", "files": ASR_FILES},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"prepared: ASR model {model_id}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and verify the runtime models required by AzCall"
    )
    parser.add_argument(
        "--diarization-dir",
        default=os.environ.get(
            "AZCALL_DIARIZATION_DIR", "/models/diarization"
        ),
    )
    parser.add_argument(
        "--asr-dir",
        default=os.environ.get("AZCALL_ASR_DIR", "/models/asr/primary"),
    )
    parser.add_argument(
        "--asr-model",
        default=os.environ.get("AZCALL_ASR_MODEL_ID", DEFAULT_ASR_MODEL),
    )
    parser.add_argument("--skip-asr", action="store_true")
    parser.add_argument(
        "--with-sortformer",
        action="store_true",
        default=os.environ.get("AZCALL_SORTFORMER_ENABLED", "false").lower()
        == "true",
    )
    args = parser.parse_args()

    diarization_dir = Path(args.diarization_dir).resolve()
    asr_dir = Path(args.asr_dir).resolve()
    prepare_diarization_models(diarization_dir)
    sortformer_path = (
        prepare_sortformer_model(diarization_dir)
        if args.with_sortformer
        else None
    )
    if not args.skip_asr:
        prepare_asr_model(args.asr_model, asr_dir)
    print(
        json.dumps(
            {
                "status": "ready",
                "diarization_dir": str(diarization_dir),
                "asr_dir": str(asr_dir),
                "asr_model": args.asr_model,
                "sortformer_model": (
                    str(sortformer_path) if sortformer_path is not None else None
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
