from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .gold_quality import audit_saved_gold


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit saved Gold drafts before training or evaluation"
    )
    parser.add_argument("packet", type=Path)
    parser.add_argument("--annotator", default="owner")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = audit_saved_gold(args.packet, annotator=args.annotator)
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(rendered, encoding="utf-8")
        os.replace(temporary, output)
    print(rendered, end="")


if __name__ == "__main__":
    main()
