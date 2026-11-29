"""Teacher labeling for unlabelled Azerbaijani speech with the full fusion system.

For each media file: decode to 16 kHz, cut into <=25 s chunks at silences (faster-whisper VAD), then
per chunk run several local CTranslate2 checkpoints + Azure OpenAI transcription deployments and fuse
them with an Azure chat LLM (same prompt as engine/azcall/llm_fusion.py). A chunk is kept only when the
fused text agrees with the hypotheses (mean word-overlap with the two closest hypotheses >= --min-agree),
so the student never trains on the teacher's guesses.
Output: <out>/<dataset>/audio/*.flac + manifest.shard<N>.<host>.jsonl (source=<dataset>, label_origin=fusion_teacher).
Several machines share the work: a file is skipped when ANY shard manifest in <out>/<dataset>/ (own or pulled
from --remote-manifests every 10 min) already lists it, re-checked before every file; --reverse lets an extra
machine eat the same shard from the other end.
Usage: pseudo_label_fusion.py --inputs 'raw/*.webm' --out /mnt/pl --dataset youtube-az-v1 --shard 0 --shards 4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
from azcall.azure_openai_stt import transcribe as azure_transcribe  # noqa: E402
from azcall.llm_fusion import SYSTEM, _chat  # noqa: E402

SR = 16000


def decode(path: Path, cache: Path) -> np.ndarray | None:
    cache.mkdir(parents=True, exist_ok=True)
    wav = cache / (hashlib.sha1(str(path).encode()).hexdigest()[:16] + ".wav")
    if not wav.is_file():
        done = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR), str(wav)],
                              capture_output=True)
        if done.returncode != 0:
            return None
    audio, _ = sf.read(wav, dtype="float32")
    return audio


def chunks_by_vad(audio: np.ndarray, max_sec: float = 25.0, min_sec: float = 3.0) -> list[tuple[int, int]]:
    from faster_whisper.vad import VadOptions, get_speech_timestamps  # noqa: PLC0415

    speech = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=400, speech_pad_ms=150))
    out: list[tuple[int, int]] = []
    start = end = None
    for seg in speech:
        s, e = seg["start"], seg["end"]
        if start is None:
            start, end = s, e
        elif (e - start) / SR <= max_sec:
            end = e
        else:
            out.append((start, end))
            start, end = s, e
    if start is not None:
        out.append((start, end))
    return [(s, e) for s, e in out if (e - s) / SR >= min_sec]


def words(text: str) -> list[str]:
    return [re.sub(r"[^\w]", "", w.lower()) for w in text.split() if re.sub(r"[^\w]", "", w)]


def overlap(a: str, b: str) -> float:
    wa, wb = words(a), words(b)
    if not wa or not wb:
        return 0.0
    from difflib import SequenceMatcher  # noqa: PLC0415

    matches = sum(block.size for block in SequenceMatcher(None, wa, wb, autojunk=False).get_matching_blocks())
    return 2 * matches / (len(wa) + len(wb))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, help="glob of media files")
    parser.add_argument("--out", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--models", default="/mnt/pl/models/soup,/mnt/pl/models/v1,/mnt/pl/models/v2,/mnt/pl/models/base")
    parser.add_argument("--azure-stt", default="gpt-4o-transcribe-diarize,gpt-4o-mini-transcribe")
    parser.add_argument("--llm", default="gpt-5.6-sol")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--min-agree", type=float, default=0.72)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--reverse", action="store_true", help="process the shard's files in reverse order")
    parser.add_argument("--remote-manifests", default="",
                        help="blob dir URL whose manifest.shard*.jsonl are pulled (azcopy) to share progress")
    args = parser.parse_args()
    import glob  # noqa: PLC0415

    from faster_whisper import WhisperModel  # noqa: PLC0415

    files = sorted(glob.glob(args.inputs))
    # Shard by a hash of the media id so several machines can split the work consistently even
    # when they see slightly different file lists.
    files = [f for f in files if int(hashlib.sha1(Path(f).stem.encode()).hexdigest()[:8], 16) % args.shards == args.shard]
    out = Path(args.out) / args.dataset
    (out / "audio").mkdir(parents=True, exist_ok=True)
    # One manifest per shard AND machine: several VMs sync into the same blob folder, so a shared
    # filename would silently overwrite another machine's rows.
    import socket  # noqa: PLC0415

    manifest = out / f"manifest.shard{args.shard}.{socket.gethostname()}.jsonl"
    if args.reverse:
        files.reverse()
    remote_dir = out / "remote"
    remote_dir.mkdir(exist_ok=True)
    pulled_at = 0.0

    def done_media() -> set[str]:
        nonlocal pulled_at
        if args.remote_manifests and time.time() - pulled_at > 600:
            pulled_at = time.time()
            subprocess.run(["azcopy", "copy", args.remote_manifests.rstrip("/") + "/", str(remote_dir) + "/",
                            "--include-pattern", "manifest.shard*.jsonl", "--recursive", "--log-level", "ERROR"],
                           capture_output=True, timeout=300)
        seen: set[str] = set()
        for path in list(out.glob("manifest.shard*.jsonl")) + list(remote_dir.rglob("manifest.shard*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    seen.add(json.loads(line)["media"])
                except (ValueError, KeyError):
                    pass
        return seen
    models = [WhisperModel(m, device="cpu", compute_type="int8_float32", cpu_threads=args.threads) for m in args.models.split(",") if m]
    azure = [d for d in args.azure_stt.split(",") if d]
    endpoint, key = os.environ["AZURE_OPENAI_ENDPOINT"], os.environ["AZURE_OPENAI_API_KEY"]

    def hypotheses(clip: np.ndarray, clip_path: Path) -> list[str]:
        def local(model) -> str:
            segments, _ = model.transcribe(clip, language="az", beam_size=5, compression_ratio_threshold=2.2,
                                           condition_on_previous_text=False)
            return " ".join(s.text.strip() for s in segments)

        def remote(deployment: str) -> str:
            response, _ = azure_transcribe(audio_path=clip_path, endpoint=endpoint, api_key=key, deployment=deployment, timeout_sec=180)
            return str(response.get("text", ""))

        with ThreadPoolExecutor(len(models) + len(azure)) as pool:
            futures = [pool.submit(local, m) for m in models] + [pool.submit(remote, d) for d in azure]
            texts = []
            for future in futures:
                try:
                    texts.append(future.result())
                except Exception:
                    pass
        return [t for t in texts if t.strip()]

    stats = {"files": 0, "chunks": 0, "kept": 0, "kept_sec": 0.0}
    for media in files:
        media_id = Path(media).stem
        if media_id in done_media():
            continue
        audio = decode(Path(media), Path(args.out) / "_cache")
        rows = []
        if audio is not None and len(audio) > SR * 10:
            lang, prob, _ = models[0].detect_language(audio[: SR * 30])
            if lang == "az" and prob >= 0.5:
                for index, (s, e) in enumerate(chunks_by_vad(audio)):
                    clip = audio[s:e]
                    clip_id = f"{media_id}-{index:04d}"
                    clip_path = out / "audio" / f"{clip_id}.flac"
                    sf.write(clip_path, clip, SR, format="FLAC", subtype="PCM_16")
                    hyps = hypotheses(clip, clip_path)
                    stats["chunks"] += 1
                    if len(hyps) < 3:
                        clip_path.unlink(missing_ok=True)
                        continue
                    user = "Hypotheses:\n" + "\n".join(f"{chr(65 + i)}: {h}" for i, h in enumerate(hyps))
                    try:
                        fused = _chat(args.llm, user, args.effort)
                    except Exception:
                        clip_path.unlink(missing_ok=True)
                        continue
                    agree = sorted((overlap(fused, h) for h in hyps), reverse=True)[:2]
                    score = sum(agree) / len(agree)
                    if score < args.min_agree or len(words(fused)) < 3:
                        clip_path.unlink(missing_ok=True)
                        continue
                    rows.append({"audio": f"{args.dataset}/audio/{clip_id}.flac", "text": fused, "source": args.dataset,
                                 "split": "validation" if int(hashlib.sha1(media_id.encode()).hexdigest()[:6], 16) % 40 == 0 else "train",
                                 "duration": round((e - s) / SR, 3), "media": media_id, "agreement": round(score, 3),
                                 "label_origin": "fusion_teacher"})
                    stats["kept"] += 1
                    stats["kept_sec"] += (e - s) / SR
        with manifest.open("a", encoding="utf-8") as handle:
            handle.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows) or json.dumps({"media": media_id, "skipped": True}) + "\n")
        stats["files"] += 1
        (Path(args.out) / "_cache" / (hashlib.sha1(str(media).encode()).hexdigest()[:16] + ".wav")).unlink(missing_ok=True)
        print(json.dumps({**stats, "kept_hours": round(stats["kept_sec"] / 3600, 2), "last": media_id}), flush=True)


if __name__ == "__main__":
    main()
