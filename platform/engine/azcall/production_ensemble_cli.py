from __future__ import annotations

import argparse
import json
from pathlib import Path

from .production_ensemble import (
    ProductionEnsembleEnhancer,
    production_ensemble_config_from_env,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the guarded production STT/role ensemble"
    )
    parser.add_argument("--audio", required=True)
    parser.add_argument("--local-result", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--env-file", default=".env")
    args = parser.parse_args()

    config = production_ensemble_config_from_env(args.env_file)
    if config is None:
        raise SystemExit(
            "AZCALL_CLOUD_ENSEMBLE_ENABLED=true is required for this command"
        )
    local_result = json.loads(
        Path(args.local_result).read_text(encoding="utf-8")
    )
    result = ProductionEnsembleEnhancer(config)(
        Path(args.audio).resolve(), local_result
    )
    destination = Path(args.output).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(destination)
    print(
        json.dumps(
            {
                "source_id": result.get("source_id"),
                "selected_pass": result.get("selected_pass"),
                "quality": result.get("quality"),
                "ensemble": result.get("ensemble"),
                "transcript_word_count": sum(
                    len(segment.get("words", []))
                    for segment in result.get("transcript", {}).get("segments", [])
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
