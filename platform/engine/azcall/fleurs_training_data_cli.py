from __future__ import annotations

import argparse
import json

from .fleurs_training_data import prepare_fleurs_training_data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download, verify and prepare pinned Azerbaijani FLEURS training data"
    )
    parser.add_argument("--dataset-root", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            prepare_fleurs_training_data(args.dataset_root),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

