from __future__ import annotations

import argparse
import json

from .public_telephony_training import (
    SUPPORTED_VARIANTS,
    build_public_telephony_training_set,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build a source-group-isolated Azerbaijani telephony adaptation set from "
            "a public JSONL manifest"
        )
    )
    parser.add_argument("--input-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--dataset-license", required=True)
    parser.add_argument("--dataset-url", required=True)
    parser.add_argument(
        "--protect-packet",
        action="append",
        required=True,
        help="Annotation packet whose source IDs and audio hashes must never enter training",
    )
    parser.add_argument("--protect-source-id", action="append", default=[])
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=20260830)
    parser.add_argument(
        "--train-variant",
        action="append",
        choices=SUPPORTED_VARIANTS,
        default=None,
    )
    parser.add_argument(
        "--validation-variant",
        action="append",
        choices=SUPPORTED_VARIANTS,
        default=None,
    )
    parser.add_argument("--noise-snr-db", type=float, default=18.0)
    parser.add_argument("--minimum-duration-sec", type=float, default=0.25)
    parser.add_argument("--maximum-duration-sec", type=float, default=30.0)
    args = parser.parse_args()

    report = build_public_telephony_training_set(
        input_manifest=args.input_manifest,
        output_dir=args.output_dir,
        dataset_name=args.dataset_name,
        dataset_version=args.dataset_version,
        dataset_license=args.dataset_license,
        dataset_url=args.dataset_url,
        protected_packet_paths=args.protect_packet,
        extra_protected_source_ids=args.protect_source_id,
        validation_fraction=args.validation_fraction,
        split_seed=args.split_seed,
        train_variants=args.train_variant or SUPPORTED_VARIANTS,
        validation_variants=args.validation_variant or ("bandlimited",),
        noise_snr_db=args.noise_snr_db,
        minimum_duration_sec=args.minimum_duration_sec,
        maximum_duration_sec=args.maximum_duration_sec,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
