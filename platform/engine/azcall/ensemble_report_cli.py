from __future__ import annotations

import argparse
import json

from .ensemble_stt import build_corpus_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate adaptive ensemble results without claiming WER"
    )
    parser.add_argument("--hybrid-result", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = build_corpus_report(
        hybrid_result_paths=args.hybrid_result,
        output_path=args.output,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
