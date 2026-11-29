from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from .hybrid_stt import add_result_to_review_packet
from .openrouter_stt import load_env_value
from .role_audit import _segment_digest, apply_consensus, audit_roles, write_json


def _filename(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "__", model) + ".json"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit transcript roles with independent text models (OpenRouter or azure/<deployment>)"
    )
    parser.add_argument("--result", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--consensus-output", required=True)
    parser.add_argument("--minimum-confidence", type=float, default=0.8)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--timeout-sec", type=float, default=180.0)
    parser.add_argument("--packet")
    parser.add_argument("--call-id")
    parser.add_argument(
        "--label", default="Role consensus / 3 LLM + GPT text + Scribe timing"
    )
    args = parser.parse_args()
    if len(set(args.models)) < 3:
        raise SystemExit("Provide at least three distinct role-audit models")
    for name in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY"):
        value = load_env_value(name, args.env_file)
        if value:
            os.environ[name] = value
    api_key = load_env_value("OPENROUTER_API_KEY", args.env_file) or ""
    if not api_key and not all(model.startswith("azure/") for model in args.models):
        raise SystemExit("OPENROUTER_API_KEY is missing from the local env file")
    result = json.loads(Path(args.result).read_text(encoding="utf-8"))
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    audits: list[dict] = []
    segment_digest = _segment_digest(result)
    for model in args.models:
        path = output_dir / _filename(model)
        cached = False
        if path.is_file():
            audit = json.loads(path.read_text(encoding="utf-8"))
            cached = bool(
                audit.get("source_id") == result.get("source_id")
                and audit.get("segment_digest") == segment_digest
                and audit.get("model") == model
            )
        if not cached:
            audit = audit_roles(
                result=result,
                api_key=api_key,
                model=model,
                timeout_sec=args.timeout_sec,
            )
            write_json(path, audit)
        audits.append(audit)
        print(
            json.dumps(
                {
                    "model": model,
                    "cached": cached,
                    "elapsed_sec": audit["elapsed_sec"],
                    "usage": audit["usage"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    consensus = apply_consensus(
        result=result,
        audits=audits,
        minimum_confidence=args.minimum_confidence,
    )
    write_json(args.consensus_output, consensus)
    exported = None
    if args.packet or args.call_id:
        if not args.packet or not args.call_id:
            raise SystemExit("--packet and --call-id must be provided together")
        exported = add_result_to_review_packet(
            result_path=args.consensus_output,
            packet_dir=args.packet,
            call_id=args.call_id,
            label=args.label,
        )
    print(
        json.dumps(
            {"role_audit": consensus["role_audit"], "exported": exported},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
