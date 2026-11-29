"""Generative error correction: fuse several ASR hypotheses into one transcript with an Azure LLM.

Each input dump is {call_id: {"text": ...}} from a different model. For every call the LLM sees all
hypotheses (anonymised as A, B, C, ...) and returns the most likely verbatim Azerbaijani transcript.
Optionally the clip audio is attached for deployments that accept audio input (--with-audio <dir> or
--audio-packet <packet>); with --no-hyps such a deployment acts as a plain transcriber of the audio.
Output: a dump in the same format, scored with score_text_predictions.py.
Usage: llm_correct.py --deployment gpt-6.1-sol --out fused.json --cand soup=a.json --cand v1=b.json ...
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import certifi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine"))
from azcall.openrouter_stt import load_env_value  # noqa: E402
from azcall.stt_benchmark import packet_audio  # noqa: E402

TLS = ssl.create_default_context(cafile=certifi.where())
SYSTEM = (
    "You fix speech-recognition output for Azerbaijani (North Azerbaijani, Latin script) phone calls "
    "to a call center (operator and customer, 8 kHz phone line, overlapping speech, Baku colloquial "
    "speech, Russian loanwords). You receive several independent recognizer hypotheses of the SAME "
    "audio clip. Write the single most likely exact verbatim transcript of what was said.\n"
    "Rules:\n"
    "- Base every word on the hypotheses. Prefer words that several hypotheses agree on. Where they "
    "disagree, choose the variant that is a real Azerbaijani word and fits the dialogue; you may fix an "
    "obvious misspelling of a real word (e.g. 'naranat' -> 'narahat') only if hypotheses support that word.\n"
    "- Never add content that no hypothesis contains, never summarise, never translate, never drop "
    "repetitions, fillers or false starts (bəli bəli, hə, alo, e...).\n"
    "- Keep colloquial forms as spoken (eləyirəm, deyirəm, bilmirəm) instead of normalising to literary forms.\n"
    "- Numbers: write them as digits (050 123 45 67, 45 manat 25 qəpik) when a hypothesis spells them out.\n"
    "- If the clip starts or ends mid-word, keep only what is audible in the hypotheses.\n"
    "Return only the transcript text, no labels or commentary."
)
AUDIO_NOTE = "The audio clip itself is attached; listen to it and write the exact verbatim transcript."
AUDIO_ONLY = "Write the exact verbatim Azerbaijani transcript of the attached call-center audio clip."


LOCAL_BASE: str | None = None


def call(endpoint: str, key: str, deployment: str, messages: list, effort: str | None) -> str:
    body = {"messages": messages}
    if effort:
        body["reasoning_effort"] = effort
    if isinstance(messages[-1]["content"], list):  # audio attached: ask for a text answer only
        body["modalities"] = ["text"]
    if LOCAL_BASE:
        # Local OpenAI-compatible server (e.g. mlx_lm.server): the deployment is the model id.
        body.update({"model": deployment, "max_tokens": int(os.environ.get("LOCAL_MAX_TOKENS", "600")), "temperature": 0.0})
        body.pop("reasoning_effort", None)
        url = f"{LOCAL_BASE.rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json"}
    else:
        url = f"{endpoint.rstrip('/')}/openai/deployments/{deployment}/chat/completions?api-version=2025-04-01-preview"
        headers = {"api-key": key, "Content-Type": "application/json"}
    request = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode(), method="POST",
                                     headers=headers)
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=600, context=None if LOCAL_BASE else TLS) as response:
                text = json.loads(response.read())["choices"][0]["message"]["content"].strip()
                # Reasoning-capable local models may emit a <think> block before the answer.
                return re.sub(r"(?s)<think>.*?</think>", "", text).strip()
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:300]
            if error.code in (429, 500, 502, 503, 504) and attempt < 5:
                time.sleep(3 * (attempt + 1))
                continue
            raise RuntimeError(f"HTTP {error.code}: {detail}") from error
        except (urllib.error.URLError, TimeoutError):
            if attempt < 5:
                time.sleep(3 * (attempt + 1))
                continue
            raise
    raise RuntimeError("exhausted")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", required=True)
    parser.add_argument("--cand", action="append", default=[], help="name=dump.json (optional with --no-hyps)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--effort", default=None, help="reasoning_effort for reasoning models (low|medium|high)")
    parser.add_argument("--with-audio", help="Directory with <call_id>.wav to attach as input_audio")
    parser.add_argument("--audio-packet", help="Benchmark packet whose clips (tasks.json) are attached as input_audio")
    parser.add_argument("--no-hyps", action="store_true",
                        help="Audio only: no hypotheses in the prompt, the deployment transcribes the attached clip")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--local-base", help="OpenAI-compatible base URL of a local server (e.g. http://127.0.0.1:8181/v1); "
                                             "--deployment is then the local model id and no Azure key is needed")
    parser.add_argument("--system-file", help="Replace the built-in system prompt with this file's text")
    parser.add_argument("--fewshot-packet", help="Packet whose gold drafts supply worked examples (never the test packet)")
    parser.add_argument("--fewshot-cand", action="append", default=[],
                        help="name=dump.json for the few-shot packet, same order as --cand")
    parser.add_argument("--fewshot-n", type=int, default=3)
    parser.add_argument("--stream-cand", action="append", default=[],
                        help="name=dump.json with <call_id>_s0/_s1 keys: transcripts of speaker-separated streams")
    parser.add_argument("--leave-one-out", action="store_true",
                        help="Few-shot packet IS the evaluated set: never show a clip its own gold")
    parser.add_argument("--rank-hint", action="store_true",
                        help="Tell the LLM that hypotheses are ordered from most to least reliable")
    args = parser.parse_args()
    global SYSTEM
    if args.system_file:
        SYSTEM = Path(args.system_file).read_text(encoding="utf-8")
    global LOCAL_BASE
    LOCAL_BASE = args.local_base
    endpoint = "" if LOCAL_BASE else load_env_value("AZURE_OPENAI_ENDPOINT", str(ROOT / ".env"))
    key = "" if LOCAL_BASE else load_env_value("AZURE_OPENAI_API_KEY", str(ROOT / ".env"))
    dumps = [json.loads(Path(p.split("=", 1)[1]).read_text()) for p in args.cand]
    stream_dumps = {spec: json.loads(Path(spec.split("=", 1)[1]).read_text()) for spec in args.stream_cand}
    audio_paths: dict[str, Path] = {}
    if args.with_audio:
        audio_paths = {p.stem: p for p in Path(args.with_audio).glob("*.wav")}
    if args.audio_packet:
        audio_paths = {t["call_id"]: t["audio_path"] for t in packet_audio(args.audio_packet)}
    if args.no_hyps and not audio_paths:
        parser.error("--no-hyps needs --with-audio or --audio-packet")
    calls = sorted(set.intersection(*(set(d) for d in dumps))) if dumps else sorted(audio_paths)
    if audio_paths:
        calls = [c for c in calls if c in audio_paths]
    out = Path(args.out)
    done = json.loads(out.read_text()) if out.is_file() else {}

    examples = []
    if args.fewshot_packet:
        gold_dir = next((Path(args.fewshot_packet) / "gold" / "drafts").iterdir())
        shot_dumps = [json.loads(Path(p.split("=", 1)[1]).read_text()) for p in args.fewshot_cand]
        for gold in sorted(gold_dir.glob("call_*.json")):
            segments = json.loads(gold.read_text())["segments"]
            reference = " ".join(s["text"] for s in sorted(segments, key=lambda s: s["start"])
                                 if s.get("text") and not s.get("unintelligible"))
            if len(reference.split()) >= 12 and all(gold.stem in d for d in shot_dumps):
                examples.append((gold.stem, "\n".join(f"{chr(65 + i)}: {d[gold.stem]['text']}"
                                                     for i, d in enumerate(shot_dumps)), reference))
        examples = examples[: args.fewshot_n + (1 if args.leave_one_out else 0)]
    hint = ("Hypotheses are ordered from the most to the least reliable recognizer, but every one can be "
            "right where the others fail.\n") if args.rank_hint else ""

    def work(call_id: str) -> tuple[str, dict]:
        if call_id in done:
            return call_id, done[call_id]
        hyps = "\n".join(f"{chr(65 + i)}: {d[call_id]['text']}" for i, d in enumerate(dumps))
        streams = []
        for spec in args.stream_cand:
            sdump = stream_dumps[spec]
            for n in (0, 1):
                if f"{call_id}_s{n}" in sdump and sdump[f"{call_id}_s{n}"]["text"].strip():
                    streams.append(f"Stream {n + 1}: {sdump[f'{call_id}_s{n}']['text']}")
        stream_note = ("\nThe audio was also split by a speech-separation model into two single-speaker streams. "
                       "Each stream transcript is partial (one speaker, possibly with separation artefacts), but it can "
                       "reveal words hidden in overlapping speech. Use them only to recover words that are plausibly "
                       "present; keep the merged transcript in spoken order.\n" + "\n".join(streams)) if streams else ""
        shots = "".join(f"Example hypotheses:\n{h}\nCorrect transcript:\n{r}\n\n"
                        for stem, h, r in examples if not (args.leave_one_out and stem == call_id))
        user: list | str = AUDIO_ONLY if args.no_hyps else f"{hint}{shots}Hypotheses:\n{hyps}{stream_note}"
        if audio_paths:
            audio = base64.b64encode(Path(audio_paths[call_id]).read_bytes()).decode()
            user = [{"type": "text", "text": user if args.no_hyps else f"{user}\n\n{AUDIO_NOTE}"},
                    {"type": "input_audio", "input_audio": {"data": audio, "format": "wav"}}]
        started = time.monotonic()
        text = call(endpoint, key, args.deployment, [{"role": "system", "content": SYSTEM},
                                                      {"role": "user", "content": user}], args.effort)
        return call_id, {"text": text, "sec": round(time.monotonic() - started, 2)}

    with ThreadPoolExecutor(args.workers) as pool:
        for call_id, item in pool.map(work, calls):
            done[call_id] = item
            out.write_text(json.dumps(done, ensure_ascii=False, indent=1))
    print(json.dumps({"calls": len(done), "out": str(out)}))


if __name__ == "__main__":
    main()
