from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from azcall.audio import AudioInspector
from azcall.openrouter_audio_chat import parse_role_aware_response, transcribe
from azcall.openrouter_stt import load_env_value
from azcall.quality import normalized_words


def _named_directory(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected MODEL=DIRECTORY")
    return name.strip(), Path(raw_path.strip()).resolve()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _candidate_text(result: dict) -> str:
    segments = result.get("transcript", {}).get("segments", [])
    rendered: list[str] = []
    for segment in segments:
        text = str(segment.get("text", "")).strip()
        if not text and segment.get("words"):
            text = " ".join(
                str(word.get("text", "")).strip()
                for word in segment["words"]
                if str(word.get("text", "")).strip()
            )
        if not text:
            continue
        role = str(segment.get("role", "unknown"))
        rendered.append(f"{role}: {text}")
    if rendered:
        return "\n".join(rendered)
    return str(result.get("transcript", {}).get("text", "")).strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Re-listen to packet audio with untrusted STT drafts"
    )
    parser.add_argument("--packet", required=True)
    parser.add_argument("--candidate-set", action="append", type=_named_directory, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--env-file", default="../.env")
    parser.add_argument("--model", default="google/gemini-3.7-flash")
    parser.add_argument("--calls", nargs="*")
    parser.add_argument("--timeout-sec", type=float, default=240.0)
    parser.add_argument("--attempts", type=int, default=3)
    args = parser.parse_args()

    api_key = (
        load_env_value("OPENROUTER_API_KEY", Path(args.env_file).resolve()) or ""
    ).strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is required")
    packet = Path(args.packet).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = _read_json(packet / "tasks.json")
    selected = set(args.calls or [])
    calls = [
        call
        for call in manifest.get("calls", [])
        if not selected or str(call["call_id"]) in selected
    ]
    rows: list[dict] = []
    for position, call in enumerate(calls, start=1):
        call_id = str(call["call_id"])
        source_id = str(call["source_id"])
        destination = output / f"{call_id}.json"
        if destination.exists():
            stored = _read_json(destination)
            if (
                stored.get("source_id") == source_id
                and stored.get("model") == args.model
                and stored.get("summary", {}).get("status") == "completed"
            ):
                rows.append(stored["summary"])
                print(f"[{position}/{len(calls)}] {call_id}: cached", flush=True)
                continue
        candidates = []
        for name, directory in args.candidate_set:
            result = _read_json(directory / f"{call_id}.json")
            text = _candidate_text(result)
            if text:
                candidates.append({"model": name, "text": text})
        if len(candidates) < 2:
            raise RuntimeError(f"{call_id} has fewer than two usable drafts")
        audio_path = packet / "audio" / f"{call_id}.wav"
        profile = AudioInspector().inspect(audio_path)
        error: Exception | None = None
        for attempt in range(1, args.attempts + 1):
            try:
                response, raw_text, elapsed = transcribe(
                    audio_path=audio_path,
                    model=args.model,
                    api_key=api_key,
                    timeout_sec=args.timeout_sec,
                    max_tokens=8192,
                    role_aware=True,
                    candidate_transcripts=candidates,
                )
                break
            except Exception as caught:
                error = caught
                if attempt == args.attempts:
                    raise
                time.sleep(2.0 * attempt)
        else:
            raise error or RuntimeError("Audio adjudication failed")
        segments = parse_role_aware_response(
            raw_text, duration_sec=float(profile.duration_sec)
        )
        text = " ".join(segment["text"] for segment in segments)
        usage = response.get("usage", {})
        summary = {
            "call_id": call_id,
            "status": "completed",
            "model": args.model,
            "word_count": len(normalized_words(text)),
            "draft_count": len(candidates),
            "elapsed_sec": round(elapsed, 3),
            "cost": usage.get("cost"),
        }
        result = {
            "schema_version": 1,
            "benchmark_type": "audio_aware_multi_stt_adjudication",
            "source_id": source_id,
            "provider": "openrouter_audio_adjudicator",
            "model": args.model,
            "transcript": {
                "language": "aze",
                "text": text,
                "segments": segments,
            },
            "candidate_models": [candidate["model"] for candidate in candidates],
            "usage": usage,
            "summary": summary,
        }
        temporary = destination.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(destination)
        rows.append(summary)
        print(
            f"[{position}/{len(calls)}] {call_id}: completed "
            f"words={summary['word_count']} cost={summary['cost']}",
            flush=True,
        )

    report = {
        "schema_version": 1,
        "model": args.model,
        "call_count": len(rows),
        "total_reported_cost": round(
            sum(float(row.get("cost") or 0.0) for row in rows), 8
        ),
        "calls": rows,
    }
    (output / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
