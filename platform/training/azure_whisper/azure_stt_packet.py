"""Transcribe a benchmark packet with an Azure OpenAI STT deployment (gpt-4o-transcribe family).

Optionally each clip is primed with a prompt taken from another hypothesis dump (--prompt-dump soup.json:
the clip's own soup transcript), which the non-diarizing deployments accept as recognition context.
Output: {call_id: {"text": ..., "sec": ...}} dump, cached per --out, scored with dev_score.py.
Usage: azure_stt_packet.py --packet <dir> --out dump.json [--deployment gpt-4o-transcribe] [--prompt-dump soup.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine"))
from azcall.azure_openai_stt import transcribe  # noqa: E402
from azcall.openrouter_stt import load_env_value  # noqa: E402
from azcall.stt_benchmark import packet_audio  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--deployment", default="gpt-4o-transcribe")
    parser.add_argument("--prompt-dump", help="Dump whose per-clip text is sent as the STT prompt")
    parser.add_argument("--prompt-prefix", default="", help="Fixed text put before the per-clip prompt")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    endpoint = load_env_value("AZURE_OPENAI_ENDPOINT", str(ROOT / ".env"))
    key = load_env_value("AZURE_OPENAI_API_KEY", str(ROOT / ".env"))
    prompts = json.loads(Path(args.prompt_dump).read_text()) if args.prompt_dump else {}
    tasks = packet_audio(args.packet)
    out = Path(args.out)
    done = json.loads(out.read_text()) if out.is_file() else {}

    def work(task: dict) -> tuple[str, dict]:
        call_id = task["call_id"]
        if call_id in done:
            return call_id, done[call_id]
        prompt = (args.prompt_prefix + prompts[call_id]["text"]) if prompts else (args.prompt_prefix or None)
        response, elapsed = transcribe(audio_path=task["audio_path"], endpoint=endpoint, api_key=key,
                                       deployment=args.deployment, prompt=prompt, timeout_sec=120)
        return call_id, {"text": response["text"].strip(), "sec": round(elapsed, 2)}

    with ThreadPoolExecutor(args.workers) as pool:
        for call_id, item in pool.map(work, tasks):
            done[call_id] = item
            out.write_text(json.dumps(done, ensure_ascii=False, indent=1))
    print(json.dumps({"calls": len(done), "out": str(out)}))


if __name__ == "__main__":
    main()
