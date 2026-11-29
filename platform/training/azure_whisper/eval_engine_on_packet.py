"""Run every clip of a Gold packet through a live AzCall engine and score transcript + roles.

The engine (own ASR + diarization + Azure sentence-level role judges) is reached through the
same API the dashboard uses. Each result becomes a prediction file with role-labelled
segments, scored by azcall-review-eval next to the packet's built-in baselines.
Usage: eval_engine_on_packet.py <packet_dir> <label> [--api http://127.0.0.1:8080]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine"))
from azcall.azure_role_resolver import sentence_units  # noqa: E402
from azcall.stt_benchmark import packet_audio  # noqa: E402


def test_key(name: str) -> str:
    for line in (ROOT / ".env.app-test").read_text().splitlines():
        if line.startswith(f"{name}="):
            return next(iter(json.loads(line.split("=", 1)[1].strip("'")).values()))
    raise SystemExit(f"{name} not found in .env.app-test")


def submit(api: str, key: str, path: Path) -> str:
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"audio\"; filename=\"{path.name}\"\r\n"
            f"Content-Type: audio/wav\r\n\r\n").encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(f"{api}/v1/jobs", data=body, method="POST", headers={
        "X-API-Key": key, "X-Idempotency-Key": uuid.uuid4().hex,
        "Content-Type": f"multipart/form-data; boundary={boundary}"})
    return json.loads(urllib.request.urlopen(request, timeout=120).read())["id"]


def wait(api: str, key: str, job: str, pii_key: str) -> dict:
    headers = {"X-API-Key": key}
    while True:
        status = json.loads(urllib.request.urlopen(urllib.request.Request(f"{api}/v1/jobs/{job}", headers=headers), timeout=60).read())
        if status["status"] not in {"queued", "processing"}:
            break
        time.sleep(5)
    if status["status"] != "succeeded":
        raise RuntimeError(f"job {job} {status['status']}")
    # Word-level detail is only in the unredacted result (test tenant PII key).
    request = urllib.request.Request(f"{api}/v1/jobs/{job}/result?include_pii=true",
                                     headers={**headers, "X-PII-API-Key": pii_key})
    return json.loads(urllib.request.urlopen(request, timeout=60).read())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet")
    parser.add_argument("label")
    parser.add_argument("--api", default="http://127.0.0.1:8080")
    parser.add_argument("--reviewer", default="reviewer-a")
    args = parser.parse_args()
    key = test_key("AZCALL_TENANT_KEYS_JSON")
    pii_key = test_key("AZCALL_TENANT_PII_KEYS_JSON")
    out = ROOT / "work" / "provider-candidates" / f"engine-{args.label}-{Path(args.packet).name}"
    out.mkdir(parents=True, exist_ok=True)
    tasks = packet_audio(args.packet)
    for task in tasks:
        target = out / f"{task['call_id']}.json"
        if target.is_file():
            continue
        result = wait(args.api, key, submit(args.api, key, Path(task["audio_path"])), pii_key)
        segments = [{"start": u["start"], "end": u["end"], "text": u["text"], "role": u["role"],
                     "speaker": str(u["speaker"])} for u in sentence_units(result)]
        result["transcript"]["segments"] = segments
        result["source_id"] = task["source_id"]
        target.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        print(task["call_id"], len(segments), "segments", flush=True)
    command = [str(ROOT / ".venv/bin/azcall-review-eval"), args.packet, "--owner-reviewer", args.reviewer]
    manifest = json.loads((Path(args.packet) / "tasks.json").read_text())
    for name in manifest.get("model_names", []):
        if "ensemble" in name.lower() or "production" in name.lower():
            command += ["--model", name]
    command += ["--model", args.label, "--prediction-set", f"{args.label}={out}"]
    report = json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)
    for name, value in report["models"].items():
        a = value["aggregate"]
        print(f"{name:55s} words {a['micro_word_accuracy']*100:6.2f}%  numbers {a['micro_numeric_entity_accuracy']*100:6.2f}%  "
              f"words+roles {a.get('micro_speaker_attributed_word_accuracy', float('nan'))*100:6.2f}%")


if __name__ == "__main__":
    main()
