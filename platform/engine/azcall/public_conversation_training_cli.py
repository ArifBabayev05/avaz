from __future__ import annotations

import argparse
import json

from .public_telephony_training import (
    SUPPORTED_VARIANTS,
    build_public_conversation_training_set,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build source-isolated two-speaker Azerbaijani telephony mixtures from "
            "a public human-transcribed JSONL manifest"
        )
    )
    parser.add_argument("--input-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--dataset-license", required=True)
    parser.add_argument("--dataset-url", required=True)
    parser.add_argument("--protect-packet", action="append", required=True)
    parser.add_argument("--protect-source-id", action="append", default=[])
    parser.add_argument("--split-seed", type=int, default=20260831)
    parser.add_argument(
        "--train-conversation-variant",
        action="append",
        choices=SUPPORTED_VARIANTS,
        default=None,
    )
    parser.add_argument(
        "--validation-conversation-variant",
        action="append",
        choices=SUPPORTED_VARIANTS,
        default=None,
    )
    parser.add_argument("--no-single-bandlimited", action="store_true")
    parser.add_argument("--noise-snr-db", type=float, default=18.0)
    parser.add_argument("--maximum-duration-sec", type=float, default=29.5)
    args = parser.parse_args()

    report = build_public_conversation_training_set(
        input_manifest=args.input_manifest,
        output_dir=args.output_dir,
        dataset_name=args.dataset_name,
        dataset_version=args.dataset_version,
        dataset_license=args.dataset_license,
        dataset_url=args.dataset_url,
        protected_packet_paths=args.protect_packet,
        extra_protected_source_ids=args.protect_source_id,
        split_seed=args.split_seed,
        train_conversation_variants=(
            args.train_conversation_variant or SUPPORTED_VARIANTS
        ),
        validation_conversation_variants=(
            args.validation_conversation_variant or ("bandlimited",)
        ),
        include_single_bandlimited=not args.no_single_bandlimited,
        noise_snr_db=args.noise_snr_db,
        maximum_duration_sec=args.maximum_duration_sec,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
