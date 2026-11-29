"""Self-training data from Voice of America Azerbaijani (public domain US-government works).

1. Read VOA Azerbaijani podcast RSS feeds and download each episode's media once.
2. Decode to 16 kHz mono, run faster-whisper (LocalDoc Azerbaijani turbo, CTranslate2 int8)
   with VAD and word timestamps.
3. Keep only confident segments (avg log-prob, no-speech prob, compression ratio limits)
   and cut them to <=20 s clips with their pseudo-label text.
Output: <out>/voa-pseudo-v1/audio/*.flac and manifest.jsonl (rows marked label_origin=pseudo).
Run as several workers with --shard i --shards n so many VMs can split the episode list.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

FEEDS = [
    "https://www.amerikaninsesi.org/podcast/?zoneId=2453",
    "https://www.amerikaninsesi.org/podcast/?zoneId=2455",
    "https://www.amerikaninsesi.org/podcast/video.aspx?zoneId=2457",
    "https://www.amerikaninsesi.org/podcast/video.aspx?zoneId=2458",
    "https://www.amerikaninsesi.org/podcast/video.aspx?zoneId=2479",
    "https://www.amerikaninsesi.org/podcast/video.aspx?zoneId=3508",
    "https://www.amerikaninsesi.org/podcast/video.aspx?zoneId=3581",
]
UA = {"User-Agent": "AzCall-research/0.1 (speech dataset; contact via the project GitHub page)"}
SAMPLE_RATE = 16000


def episodes() -> list[str]:
    urls: list[str] = []
    for feed in FEEDS:
        request = urllib.request.Request(feed, headers=UA)
        with urllib.request.urlopen(request, timeout=60) as response:
            xml = response.read().decode("utf-8", errors="replace")
        urls += re.findall(r'enclosure url="([^"]+)"', xml)
        time.sleep(1)
    return sorted(set(urls))


def decode(url: str, cache: Path) -> np.ndarray | None:
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / (hashlib.sha1(url.encode()).hexdigest()[:16] + ".wav")
    if not target.is_file():
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-user_agent", UA["User-Agent"], "-i", url,
             "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), str(target)],
            capture_output=True,
        )
        if result.returncode != 0:
            target.unlink(missing_ok=True)
            return None
        time.sleep(0.5)  # be polite to the media server
    audio, _ = sf.read(target, dtype="float32")
    return audio


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="CTranslate2 model dir")
    parser.add_argument("--out", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--min-avg-logprob", type=float, default=-0.45)
    parser.add_argument("--max-no-speech", type=float, default=0.3)
    parser.add_argument("--max-compression", type=float, default=2.2)
    parser.add_argument("--urls-file", help="Media index JSONL from crawl_voa_media.py instead of the RSS feeds")
    parser.add_argument("--dataset", default="voa-pseudo-v1")
    parser.add_argument("--reverse", action="store_true",
                        help="Walk the media list from the end so extra machines start far from the first one")
    parser.add_argument("--min-az-probability", type=float, default=0.5,
                        help="Skip media whose detected language is not Azerbaijani")
    args = parser.parse_args()

    from faster_whisper import WhisperModel  # noqa: PLC0415

    model = WhisperModel(args.model, device="cpu", compute_type="int8", cpu_threads=args.threads)
    out = Path(args.out) / args.dataset
    (out / "audio").mkdir(parents=True, exist_ok=True)
    manifest = out / f"manifest.shard{args.shard}.jsonl"
    done = {json.loads(line)["episode"] for line in manifest.read_text().splitlines()} if manifest.is_file() else set()
    if args.urls_file:
        rows = [json.loads(line) for line in Path(args.urls_file).read_text().splitlines() if line.strip()]
        all_urls = sorted({row["media"] for row in rows if row.get("media")})
    else:
        all_urls = episodes()
    if args.reverse:
        all_urls = all_urls[::-1]
    mine = [u for i, u in enumerate(all_urls) if i % args.shards == args.shard]
    print(json.dumps({"episodes_total": len(all_urls), "this_shard": len(mine)}), flush=True)
    for index, url in enumerate(mine):
        episode = hashlib.sha1(url.encode()).hexdigest()[:16]
        if episode in done:
            continue
        audio = decode(url, Path(args.out) / "_media")
        if audio is None or len(audio) < SAMPLE_RATE * 5:
            continue
        # VOA also carries English and other-language clips; keep Azerbaijani only.
        language, probability, _ = model.detect_language(audio[: SAMPLE_RATE * 30])
        if language != "az" or probability < args.min_az_probability:
            with manifest.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"episode": episode, "skipped": True, "language": language}) + "\n")
            (Path(args.out) / "_media" / (hashlib.sha1(url.encode()).hexdigest()[:16] + ".wav")).unlink(missing_ok=True)
            continue
        segments, _ = model.transcribe(audio, language="az", beam_size=5, vad_filter=True,
                                       condition_on_previous_text=False, word_timestamps=False)
        rows = []
        for number, segment in enumerate(segments):
            text = " ".join(segment.text.split())
            duration = segment.end - segment.start
            if (not text or duration < 1.0 or duration > 20.0
                    or segment.avg_logprob < args.min_avg_logprob
                    or segment.no_speech_prob > args.max_no_speech
                    or segment.compression_ratio > args.max_compression):
                continue
            clip = audio[int(max(0, segment.start - 0.1) * SAMPLE_RATE): int((segment.end + 0.1) * SAMPLE_RATE)]
            name = f"{episode[:2]}/{episode}-{number:04d}.flac"
            (out / "audio" / episode[:2]).mkdir(exist_ok=True)
            sf.write(out / "audio" / name, clip, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
            rows.append({"audio": f"{args.dataset}/audio/{name}", "text": text, "source": args.dataset,
                         "split": "validation" if int(episode, 16) % 50 == 0 else "train",
                         "duration": round(len(clip) / SAMPLE_RATE, 3), "episode": episode,
                         "avg_logprob": round(segment.avg_logprob, 4), "label_origin": "pseudo_localdoc_turbo"})
        if not rows:
            rows = [{"episode": episode, "skipped": True}]
        with manifest.open("a", encoding="utf-8") as handle:
            handle.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        (Path(args.out) / "_media" / (hashlib.sha1(url.encode()).hexdigest()[:16] + ".wav")).unlink(missing_ok=True)
        kept = sum(r.get("duration", 0) for r in rows)
        print(json.dumps({"episode": index + 1, "of": len(mine), "kept_min": round(kept / 60, 1)}), flush=True)


if __name__ == "__main__":
    main()
