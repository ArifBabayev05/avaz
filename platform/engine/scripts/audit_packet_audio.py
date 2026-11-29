from __future__ import annotations

import argparse
import json
from pathlib import Path

from azcall.packet_audio_audit import audit_packet_audio


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit clipped packet audio and prediction metadata"
    )
    parser.add_argument("packet")
    parser.add_argument("--output")
    args = parser.parse_args()

    report = audit_packet_audio(args.packet)
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized, encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
