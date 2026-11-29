"""Index every audio/video file on VOA Azerbaijani (amerikaninsesi.org) via its sitemaps.

Robots.txt allows /a/ article pages. Requests are rate limited (--rps) with a descriptive
User-Agent. For each article the smallest usable media file is kept (mp3, else the lowest
quality mp4), and one JSON line {article, media, kind} is appended to --out. Re-running resumes.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

UA = {"User-Agent": "AzCall-research/0.1 (Azerbaijani speech dataset; contact via the project GitHub page)"}
MEDIA = re.compile(r"https://[a-z0-9.-]+/[^\"' &]+?\.(?:mp3|mp4)")


def fetch(url: str, timeout: float = 30) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as response:
        return response.read()


def sitemap_urls() -> list[str]:
    urls: list[str] = []
    for index in range(1, 50):
        try:
            data = gzip.decompress(fetch(f"https://www.amerikaninsesi.org/sitemap_406_{index}.xml.gz"))
        except Exception:
            break
        urls += re.findall(r"<loc>([^<]+/a/[^<]+)</loc>", data.decode("utf-8", "replace"))
    return urls


def pick(media: list[str]) -> tuple[str, str] | None:
    media = sorted(set(m.split("?")[0] for m in media))
    audio = [m for m in media if m.endswith(".mp3")]
    if audio:
        return audio[0], "audio"
    video = [m for m in media if m.endswith(".mp4")]
    for tag in ("_mobile.mp4", "_hq.mp4", ".mp4"):
        for m in video:
            if m.endswith(tag):
                return m, "video"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--rps", type=float, default=4.0)
    args = parser.parse_args()

    out = Path(args.out)
    seen = set()
    if out.is_file():
        seen = {json.loads(line)["article"] for line in out.read_text(encoding="utf-8").splitlines()}
    articles = [u for u in sitemap_urls() if u not in seen]
    print(json.dumps({"to_scan": len(articles), "already": len(seen)}), flush=True)
    lock = threading.Lock()
    interval = 1.0 / args.rps
    next_slot = [time.monotonic()]
    stats = {"scanned": 0, "media": 0}

    def work(url: str) -> None:
        with lock:
            wait = next_slot[0] - time.monotonic()
            next_slot[0] = max(next_slot[0], time.monotonic()) + interval
        if wait > 0:
            time.sleep(wait)
        try:
            html = fetch(url).decode("utf-8", "replace").replace("&quot;", '"')
        except Exception:
            html = ""
        chosen = pick(MEDIA.findall(html))
        row = {"article": url, "media": chosen[0] if chosen else None, "kind": chosen[1] if chosen else None}
        with lock:
            with out.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            stats["scanned"] += 1
            stats["media"] += bool(chosen)
            if stats["scanned"] % 1000 == 0:
                print(json.dumps(stats), flush=True)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(work, articles))
    print(json.dumps({"done": True, **stats}), flush=True)


if __name__ == "__main__":
    main()
