"""Collect Azerbaijani conversational speech from YouTube (runs on a residential connection).

1. Search many Azerbaijani queries (podcasts, talk shows, call-in radio, customer-service topics),
   keep videos 8-150 min long, de-duplicate by id.
2. Download audio only (bestaudio, no re-encoding) with a polite rate limit; record title, channel,
   duration and license (Creative Commons videos are marked `cc: true` so commercial use can be limited
   to them later).
3. Upload each file to blob raw/youtube-az/ as it finishes and append to index.jsonl.
Usage: youtube_collect.py --out work/yt --hours 200
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

QUERIES = [
    "azərbaycanca podcast", "podcast azərbaycan dilində söhbət", "söhbətgah", "azərbaycan dilində müsahibə",
    "canlı efir zəng azərbaycan", "radio azərbaycan canlı efir dinləyici zəngi", "tok şou azərbaycan",
    "azərbaycan dilində debat", "müzakirə verilişi azərbaycan", "telefon zarafatı azərbaycanca",
    "telefonla zəng azərbaycan dili", "çağrı mərkəzi azərbaycan", "müştəri xidməti zəng azərbaycanca",
    "operatorla söhbət azərbaycanca", "azərbaycan podkast texnologiya", "azərbaycan podkast biznes",
    "azərbaycan podkast psixologiya", "azərbaycanca intervyu bloger", "azərbaycan dilində vlog söhbət",
    "qonaq müsahibə azərbaycan youtube", "azərbaycan radio verilişi", "xəbər müsahibə azərbaycan dili canlı",
    "azərbaycan dilində dərs izahı", "azərbaycanca söhbət proqramı", "bank müştəri zəng azərbaycan",
    "azərbaycanca kənd söhbəti", "azərbaycanca region ləhcə söhbət", "stand up azərbaycanca",
    # Round 2 (2026-10-11): more conversational / telephone-like speech.
    "azərbaycan radio efir zəng dinləyici sual", "azərbaycanca canlı yayım suallara cavab", "azərbaycanca telefon müsahibəsi",
    "azərbaycanca zəng etdi efirə", "azərbaycanca məsləhət verilişi zəng", "azərbaycanca hüquqşünas sual cavab",
    "azərbaycanca həkim sual cavab veriliş", "azərbaycanca psixoloq efir sual", "azərbaycanca emlak söhbət",
    "azərbaycanca avtomobil söhbət veriliş", "azərbaycanca texnologiya icmal söhbət", "azərbaycanca iş müsahibəsi nümunə",
    "azərbaycanca satıcı alıcı danışıq", "azərbaycanca bank xidmətləri izah", "azərbaycanca sığorta izah veriliş",
    "azərbaycanca kommunal xidmət zəng", "azərbaycanca mobil operator müştəri", "azərbaycanca internet provayder şikayət",
    "azərbaycanca canlı stream söhbət", "azərbaycanca tviç yayım", "azərbaycanca oyun yayımı söhbət",
    "azərbaycanca gənclər söhbət podkast", "azərbaycanca qadın söhbəti veriliş", "azərbaycanca ailə məsləhət efir",
    "azərbaycanca səhər verilişi qonaq", "azərbaycanca axşam şou qonaq", "azərbaycanca idman şərh söhbət",
    "azərbaycanca futbol müzakirə veriliş", "azərbaycanca tarix söhbət podkast", "azərbaycanca kitab müzakirə",
    "azərbaycanca tələbə söhbət", "azərbaycanca müəllim izah dərs", "azərbaycanca dini sual cavab",
    "azərbaycanca sürücü söhbət", "azərbaycanca taksi söhbət", "azərbaycanca bazar söhbət",
]
UA = "AzCall-research/0.1"


def run(args: list[str], timeout: int = 1800) -> str:
    env = dict(os.environ)
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout, env=env).stdout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--hours", type=float, default=200)
    parser.add_argument("--per-query", type=int, default=40)
    parser.add_argument("--min-minutes", type=float, default=8)
    parser.add_argument("--max-minutes", type=float, default=150)
    parser.add_argument("--rate-limit", default="2M")
    parser.add_argument("--blob", default="https://azcallmlstorage13197c0ed.blob.core.windows.net/azcall-data/raw/youtube-az")
    args = parser.parse_args()
    out = Path(args.out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    ytdlp = str(out / "venv" / "bin" / "yt-dlp")
    index_path = out / "index.jsonl"
    done = {json.loads(l)["id"] for l in index_path.read_text().splitlines()} if index_path.is_file() else set()
    seen_hours = sum(json.loads(l)["duration"] for l in index_path.read_text().splitlines()) / 3600 if index_path.is_file() else 0

    # Phase 1: candidate list.
    cand_path = out / "candidates.jsonl"
    if not cand_path.is_file():
        candidates: dict[str, dict] = {}
        for query in QUERIES:
            lines = run([ytdlp, "--flat-playlist", "--print", "%(id)s\t%(duration)s\t%(channel)s\t%(title)s",
                         f"ytsearch{args.per_query}:{query}"], timeout=600).splitlines()
            for line in lines:
                parts = line.split("\t")
                if len(parts) < 4 or not parts[1].replace(".", "").isdigit():
                    continue
                vid, duration = parts[0], float(parts[1])
                if args.min_minutes * 60 <= duration <= args.max_minutes * 60 and vid not in candidates:
                    candidates[vid] = {"id": vid, "duration": duration, "channel": parts[2], "title": parts[3], "query": query}
            print(json.dumps({"query": query, "candidates": len(candidates)}), flush=True)
            time.sleep(2)
        cand_path.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in candidates.values()))
    candidates = [json.loads(l) for l in cand_path.read_text().splitlines()]
    # Prefer shorter videos first so many channels/speakers are covered early.
    candidates.sort(key=lambda c: c["duration"])

    # Phase 2: download + upload.
    for cand in candidates:
        if seen_hours >= args.hours:
            break
        if cand["id"] in done:
            continue
        info_json = run([ytdlp, "-f", "bestaudio", "--no-progress", "--print-json", "--no-playlist",
                         "--limit-rate", args.rate_limit, "--retries", "3", "--user-agent", UA,
                         "-o", str(out / "audio" / "%(id)s.%(ext)s"), f"https://www.youtube.com/watch?v={cand['id']}"])
        meta = None
        for line in info_json.splitlines():
            if line.startswith("{"):
                meta = json.loads(line)
        if not meta:
            done.add(cand["id"])
            continue
        path = Path(meta.get("filepath") or meta.get("_filename") or "")
        if not path.is_file():
            matches = list((out / "audio").glob(f"{cand['id']}.*"))
            if not matches:
                continue
            path = matches[0]
        row = {"id": cand["id"], "file": path.name, "duration": float(meta.get("duration") or cand["duration"]),
               "title": meta.get("title"), "channel": meta.get("channel"), "license": meta.get("license"),
               "cc": bool(meta.get("license") and "Creative Commons" in str(meta.get("license"))),
               "language": meta.get("language"), "upload_date": meta.get("upload_date"), "query": cand["query"]}
        up = subprocess.run(["azcopy", "copy", str(path), f"{args.blob}/audio/{path.name}", "--log-level", "ERROR"],
                            capture_output=True, text=True, env={**os.environ, "AZCOPY_AUTO_LOGIN_TYPE": "AZCLI"})
        row["uploaded"] = up.returncode == 0
        with index_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        subprocess.run(["azcopy", "copy", str(index_path), f"{args.blob}/index.jsonl", "--log-level", "ERROR"],
                       capture_output=True, env={**os.environ, "AZCOPY_AUTO_LOGIN_TYPE": "AZCLI"})
        if row["uploaded"]:
            path.unlink()  # keep the Mac disk free; the copy lives in blob
        done.add(cand["id"])
        seen_hours += row["duration"] / 3600
        print(json.dumps({"id": cand["id"], "min": round(row["duration"] / 60, 1), "cc": row["cc"],
                          "hours_total": round(seen_hours, 1), "uploaded": row["uploaded"]}), flush=True)
        time.sleep(3)
    print(json.dumps({"done": True, "hours": round(seen_hours, 1)}))


if __name__ == "__main__":
    main()
