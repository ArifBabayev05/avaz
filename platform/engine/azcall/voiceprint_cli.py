from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .result_vault import parse_tenant_keyrings
from .voice_roles import (
    LocalSpeakerEmbedder,
    VoiceRoleThresholds,
    validate_enrollment_audio,
)
from .voiceprint_store import (
    VoiceprintStore,
    speaker_embedding_model_id,
    validate_operator_id,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="azcall-voiceprint",
        description="Manage tenant-encrypted operator voiceprints locally",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    enroll = subparsers.add_parser("enroll")
    enroll.add_argument("--storage-dir", required=True)
    enroll.add_argument("--tenant-id", required=True)
    enroll.add_argument("--operator-id", required=True)
    enroll.add_argument("--audio", required=True)
    enroll.add_argument("--embedding-model", required=True)
    enroll.add_argument("--consent-reference", required=True)
    enroll.add_argument("--min-speech-sec", type=float, default=6.0)
    enroll.add_argument("--threads", type=int, default=4)

    show = subparsers.add_parser("show")
    show.add_argument("--storage-dir", required=True)
    show.add_argument("--tenant-id", required=True)
    show.add_argument("--operator-id", required=True)
    return parser


def _keyrings_from_env():
    raw = os.environ.get("AZCALL_TENANT_DATA_KEYS_JSON")
    if not raw:
        raise RuntimeError("AZCALL_TENANT_DATA_KEYS_JSON is required")
    try:
        return parse_tenant_keyrings(raw)
    except ValueError as error:
        raise RuntimeError("AZCALL_TENANT_DATA_KEYS_JSON is invalid") from error


def main() -> None:
    args = _parser().parse_args()
    operator_id = validate_operator_id(args.operator_id)
    keyrings = _keyrings_from_env()
    if args.tenant_id not in keyrings:
        raise RuntimeError("No data-encryption key exists for this tenant")
    store = VoiceprintStore(Path(args.storage_dir) / "voiceprints", keyrings)

    if args.command == "show":
        print(json.dumps(store.read(args.tenant_id, operator_id).public_metadata()))
        return

    thresholds = VoiceRoleThresholds(min_enrollment_sec=args.min_speech_sec)
    profile = validate_enrollment_audio(args.audio, thresholds)
    embedder = LocalSpeakerEmbedder(
        args.embedding_model,
        num_threads=args.threads,
    )
    embedding = embedder.embed_audio(
        args.audio,
        min_duration_sec=args.min_speech_sec,
    )
    record = store.write(
        tenant_id=args.tenant_id,
        operator_id=operator_id,
        embedding=embedding,
        model_id=speaker_embedding_model_id(args.embedding_model),
        enrollment_speech_sec=profile.vad_speech_sec,
        consent_reference=args.consent_reference,
    )
    print(json.dumps(record.public_metadata()))


if __name__ == "__main__":
    main()
