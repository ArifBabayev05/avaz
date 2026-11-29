#!/usr/bin/env python3
"""Latency benchmark for tools/tts-server: time-to-first-chunk (TTFC), real-time factor and playback stalls for the
dialogue sentences (training/tts/chatterbox/dialogue_sentences.txt, 10 call-centre turns; a built-in copy is used when
that file is missing, e.g. on a bare Colab runtime), one request per sentence over one persistent WebSocket, cache
bypassed so every chunk is really synthesised. It waits until the server is ready AND its prewarm is finished, so the
numbers are for a quiet GPU (--no-wait-prewarm to skip). The token comes from --token or $AZCALL_TTS_TOKEN.

Stall model: playback of a reply starts when its first chunk arrives (+ --jitter-ms buffer) and plays continuously;
a chunk that arrives after the audio before it has finished playing is a stall (the caller hears a gap).
Usage: bench.py --url ws://127.0.0.1:8000/ws [--limit 10] [--out work/tts-eval/tts-server-bench-<device>]
       bench.py --spawn [--server-args "--fake"] ...   start server.py on a free port, wait for /health, bench, stop it
       (on this Mac wrap it: scripts/local/with_mps_lock.sh work/venvs/local-ai/bin/python tools/tts-server/bench.py --spawn)
       --cached-pass repeats the set with the cache on (fixed phrases: TTFC without GPU work).
       --parallel N runs N simulated calls at once (each its own socket, sentences rotated per call): TTFC and stalls
       under contention, i.e. how many simultaneous calls one GPU carries.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from client import SR, TTSClient, save_wav  # noqa: E402

DEFAULT_SENTENCES = ROOT / "training/tts/chatterbox/dialogue_sentences.txt"
DIALOGUE = [  # copy of dialogue_sentences.txt (2026-10-14), used when that file is not there
    "Salam, Kontakt çağrı mərkəzinə xoş gəlmisiniz, mən Ayseləm. Sizə necə kömək edə bilərəm?",
    "Bəli, başa düşdüm. Zəhmət olmasa, adınızı və soyadınızı deyin, mən sistemdə yoxlayım.",
    "Bir saniyə gözləyin, məlumatlarınıza baxıram... Hə, tapdım. Sifarişiniz artıq yola çıxıb.",
    "Kuryer sabah saat on birdən on dördə qədər ünvanınıza çatacaq. Bu vaxt sizə uyğundur?",
    "Narahat olmayın, bu problemi indi birlikdə həll edəcəyik. Əvvəlcə telefonu bir dəfə söndürüb yandırın.",
    "Qalıq borcunuz qırx beş manat iyirmi beş qəpikdir. Ödənişi kartla və ya nağd edə bilərsiniz.",
    "Üzr istəyirəm, bu gün zənglər çoxdur, bir az gözlətdim. İndi sizinləyəm, buyurun.",
    "Düz başa düşdümmü: siz kartı itirmisiniz və onu dərhal bloklamaq istəyirsiniz?",
    "Kartınız bloklandı. Yeni kart üç iş günü ərzində hazır olacaq, hazır olanda sizə mesaj gələcək.",
    "Başqa sualınız varmı? Yoxdursa, bizə zəng etdiyiniz üçün təşəkkür edirəm, sağ olun, xoş gün arzulayıram!",
]


def load_sentences(path: str | None) -> list[str]:
    if path:
        return [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    if DEFAULT_SENTENCES.exists():
        return [l.strip() for l in DEFAULT_SENTENCES.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[bench] {DEFAULT_SENTENCES} not found: using the built-in copy of the 10 dialogue sentences",
          file=sys.stderr, flush=True)
    return list(DIALOGUE)


def health(base: str, token: str | None = None, timeout: float = 5.0) -> tuple[int, dict]:
    req = urllib.request.Request(base.rstrip("/") + "/health",
                                 headers={"Authorization": f"Bearer {token}"} if token else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except json.JSONDecodeError:
            return e.code, {}


def wait_ready(base: str, timeout: float, proc: subprocess.Popen | None = None, token: str | None = None,
               wait_prewarm: bool = True) -> dict:
    """Poll /health until the model is ready (and, with wait_prewarm, the prewarm phrases are cached); returns the
    health body (the full one when the token is right)."""
    t0, last = time.time(), None
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode}")
        try:
            code, body = health(base, token)
        except (urllib.error.URLError, ConnectionError, OSError):
            code, body = 0, {}
        prewarm = body.get("prewarm") or {}
        if code == 200 and not (wait_prewarm and prewarm.get("running")):
            return body
        if body.get("status") == "error":
            raise RuntimeError(f"server failed to load: {body.get('error')}")
        status = body.get("status")
        if code == 200 and prewarm.get("running"):
            status = f"prewarm {prewarm.get('done')}/{prewarm.get('chunks')} chunks"
        if status != last:
            last = status
            print(f"[bench] server status: {last} ({time.time() - t0:.0f} s)", file=sys.stderr, flush=True)
        time.sleep(1.0)
    raise TimeoutError(f"server not ready after {timeout:.0f} s")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def stalls(arrivals: list[tuple[float, float]], jitter_s: float) -> tuple[float, int]:
    """arrivals: (arrival time from request start, chunk audio seconds). Returns (total stall seconds, stall count)."""
    if not arrivals:
        return 0.0, 0
    clock = arrivals[0][0] + jitter_s  # playback start
    total, count = 0.0, 0
    for arrived, audio_s in arrivals:
        if arrived > clock:
            total += arrived - clock
            count += 1
            clock = arrived
        clock += audio_s
    return total, count


def run_set(client: TTSClient, sentences: list[str], args, cache: bool, save_dir: Path | None,
            worker: int | None = None) -> list[dict]:
    rows = []
    for index, text in enumerate(sentences):
        if worker is not None:  # rotate so parallel calls do not ask for the same sentence (no cache sharing)
            index = (index + worker * 3) % len(sentences)
            text = sentences[index]
        t0 = time.time()
        arrivals, parts = [], []
        for pcm in client.stream(text, seed=args.seed, cache=cache):
            arrivals.append((time.time() - t0, len(pcm) / 2 / SR))
            parts.append(pcm)
        wall = time.time() - t0
        done = next((e for e in client.events if e.get("type") == "done"), {})
        chunk_events = [e for e in client.events if e.get("type") == "chunk"]
        audio_s = sum(a for _, a in arrivals)
        stall_s, stall_n = stalls(arrivals, args.jitter_ms / 1000)
        row = {"index": index, "text": text, "chunks": len(arrivals), "ttfc_s": round(arrivals[0][0], 3) if arrivals else None,
               "wall_s": round(wall, 3), "audio_s": round(audio_s, 3), "rtf": round(wall / max(audio_s, 1e-3), 3),
               "server_synth_s": done.get("synth_s"), "attempts": [e.get("attempts") for e in chunk_events],
               "verdicts": [e.get("verdict") for e in chunk_events], "cached": all(e.get("cached") for e in chunk_events),
               "stall_s": round(stall_s, 3), "stalls": stall_n}
        if worker is not None:
            row["worker"] = worker
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if save_dir is not None and worker is None:
            save_wav(str(save_dir / f"{index:02d}{'-cached' if cache else ''}.wav"), b"".join(parts))
    return rows


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {}
    ttfc = [r["ttfc_s"] for r in rows if r["ttfc_s"] is not None]
    audio = sum(r["audio_s"] for r in rows)
    wall = sum(r["wall_s"] for r in rows)
    attempts = [a for r in rows for a in r["attempts"] if a]
    return {"sentences": len(rows), "chunks": sum(r["chunks"] for r in rows), "audio_s": round(audio, 2),
            "ttfc_median_s": round(statistics.median(ttfc), 3), "ttfc_mean_s": round(statistics.mean(ttfc), 3),
            "ttfc_max_s": round(max(ttfc), 3), "rtf_overall": round(wall / max(audio, 1e-3), 3),
            "rtf_median": round(statistics.median(r["rtf"] for r in rows), 3),
            "stall_total_s": round(sum(r["stall_s"] for r in rows), 3), "replies_with_stall": sum(r["stalls"] > 0 for r in rows),
            "retried_chunks": sum(a > 1 for a in attempts), "failed_chunks": sum(v != "ok" for r in rows for v in r["verdicts"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default=os.environ.get("AZCALL_LIVE_TTS_URL", "ws://127.0.0.1:8000/ws"))
    parser.add_argument("--token", default=None, help="default: $AZCALL_TTS_TOKEN")
    parser.add_argument("--sentences", default=None,
                        help=f"one sentence per line (default {DEFAULT_SENTENCES.relative_to(ROOT)}, else a built-in copy)")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jitter-ms", type=float, default=0.0, help="client playback buffer before the first chunk plays")
    parser.add_argument("--cached-pass", action="store_true")
    parser.add_argument("--out", help="directory for results.jsonl + summary.json (+ wavs with --save-wavs)")
    parser.add_argument("--save-wavs", action="store_true")
    parser.add_argument("--spawn", action="store_true", help="start server.py on a free local port for the run")
    parser.add_argument("--server-args", default="", help="extra server.py arguments with --spawn (e.g. --fake)")
    parser.add_argument("--ready-timeout", type=float, default=1200.0)
    parser.add_argument("--parallel", type=int, default=1, help="simultaneous simulated calls")
    parser.add_argument("--no-wait-prewarm", action="store_true", help="start while the server is still prewarming")
    args = parser.parse_args()
    args.token = args.token or os.environ.get("AZCALL_TTS_TOKEN") or None
    sentences = load_sentences(args.sentences)[:args.limit]  # before starting a server: a bad path fails fast

    proc = None
    if args.spawn:
        port = free_port()
        args.url = f"ws://127.0.0.1:{port}/ws"
        cmd = [sys.executable, str(HERE / "server.py"), "--port", str(port), "--log-level", "warning",
               "--exit-with-parent", *shlex.split(args.server_args)]
        print(f"[bench] starting {' '.join(cmd)}", file=sys.stderr, flush=True)
        proc = subprocess.Popen(cmd)
    parts = urllib.parse.urlsplit(args.url)
    base = urllib.parse.urlunsplit(("https" if parts.scheme == "wss" else "http", parts.netloc, "", "", ""))
    try:
        t0 = time.time()
        info = wait_ready(base, args.ready_timeout, proc, args.token, wait_prewarm=not args.no_wait_prewarm)
        ready_s = time.time() - t0
        out = Path(args.out) if args.out else None
        save_dir = None
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            if args.save_wavs:
                save_dir = out / "wavs"
                save_dir.mkdir(exist_ok=True)
        client = TTSClient(args.url, token=args.token, timeout=300)
        if args.parallel > 1:
            results: dict[int, list] = {}

            def call(worker: int) -> None:
                c = TTSClient(args.url, token=args.token, timeout=600)
                results[worker] = run_set(c, sentences, args, cache=False, save_dir=None, worker=worker)
                c.close()

            threads = [threading.Thread(target=call, args=(w,)) for w in range(args.parallel)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            rows = [r for w in sorted(results) for r in results[w]]
        else:
            rows = run_set(client, sentences, args, cache=False, save_dir=save_dir)
        cached = run_set(client, sentences, args, cache=True, save_dir=save_dir) if args.cached_pass else []
        client.close()
        _, after = health(base, args.token)
        if "model" not in info:
            print("[bench] /health returned no details: wrong or missing token (--token / $AZCALL_TTS_TOKEN)",
                  file=sys.stderr, flush=True)
        summary = {"url": args.url, "device": info.get("device"), "gpu": info.get("gpu"), "model": info.get("model"),
                   "repetition_guard": info.get("repetition_guard"), "load_s": info.get("load_s"),
                   "ready_wait_s": round(ready_s, 1), "warmup": info.get("warmup"), "prewarm": info.get("prewarm"),
                   "jitter_ms": args.jitter_ms, "parallel": args.parallel, "fresh": summarize(rows), "cached": summarize(cached),
                   "server_recent_rtf_median": after.get("recent_rtf_median"), "server_counters": after.get("counters")}
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        if out is not None:
            with (out / "results.jsonl").open("w", encoding="utf-8") as f:
                for r in rows + [dict(r, pass_="cached") for r in cached]:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
