"""Score {call_id: {"text": ...}} transcription dumps against owner Gold.

Each dump becomes a prediction directory (provider-adapter schema) under work/provider-candidates,
then azcall-review-eval scores all of them together with the production ensemble baseline.
Usage: score_text_predictions.py <dump.json> [<dump.json> ...]
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine"))
from azcall.azure_openai_stt import normalize_response  # noqa: E402
from azcall.stt_benchmark import packet_audio  # noqa: E402

PACKET = ROOT / "work" / "gold-review-targeted-v05-private"
BASELINE = "Production targeted / gold-calibrated ensemble v3"


def main() -> None:
    tasks = {task["call_id"]: task for task in packet_audio(PACKET)}
    sets: list[tuple[str, Path]] = []
    for dump_path in map(Path, sys.argv[1:]):
        label = dump_path.stem
        dump = json.loads(dump_path.read_text(encoding="utf-8"))
        out = ROOT / "work" / "provider-candidates" / f"hf-{label}-v05"
        out.mkdir(parents=True, exist_ok=True)
        for call_id, task in tasks.items():
            item = dump[call_id]
            result = normalize_response(response={"text": item["text"]}, audio_path=task["audio_path"],
                                        elapsed_sec=float(item.get("sec", 0)), deployment=label)
            result["provider"] = "huggingface-whisper"
            result["source_id"] = task["source_id"]
            (out / f"{call_id}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        sets.append((label, out))
    command = [str(ROOT / ".venv/bin/azcall-review-eval"), str(PACKET), "--owner-reviewer", "reviewer-a",
               "--model", BASELINE]
    for label, out in sets:
        command += ["--model", label, "--prediction-set", f"{label}={out}"]
    report = json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)
    rows = []
    for name, value in report["models"].items():
        aggregate = value["aggregate"]
        rows.append((aggregate["micro_word_accuracy"], aggregate["micro_numeric_entity_accuracy"], name))
    for accuracy, numeric, name in sorted(rows, reverse=True):
        print(f"{accuracy * 100:6.2f}%  numbers {numeric * 100:6.2f}%  {name}")


if __name__ == "__main__":
    main()
