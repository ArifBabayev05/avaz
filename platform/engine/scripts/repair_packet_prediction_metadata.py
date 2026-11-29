from __future__ import annotations

import argparse
import json
from pathlib import Path

from azcall.packet_audio_audit import synchronize_prediction_directory


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Synchronize cached prediction metadata with clipped packet WAVs"
    )
    parser.add_argument("packet")
    parser.add_argument("prediction_directory")
    parser.add_argument("--report-output")
    args = parser.parse_args()

    report = synchronize_prediction_directory(
        args.packet, args.prediction_directory
    )
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report_output:
        output = Path(args.report_output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized, encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
