"""Pre-synthesise and STT-verify the live agent's fixed clips with the native Azerbaijani Chatterbox product voice.

The agent plays fixed clips (CLIP_SETS in server.py: greetings, acknowledgements, "didn't hear you", resume) from
tools/live-agent/cache/. Native clips are keyed by server.clip_cache_path(): '<voice tag>-<hash>.pcm' with the tag built
from the checkpoint's run/step, reference and settings (default 'cb-az-t3-v4.s10000-arif-ex0.5-cfg0.5'), so the v4
product voice never overwrites the older v1/v2 clips, and the chatterbox agent (AZCALL_LIVE_TTS=chatterbox) and an
MMS/Azure agent with AZCALL_LIVE_NATIVE_CLIPS=1 use the same files from any venv. Voice settings come from the same
env/defaults as the server (AZCALL_LIVE_CB_CKPT / _REF / _EXAGGERATION / _CFG / _TEMPERATURE / _TEMPO /
_REPETITION_GUARD / _CLAUSE_COMMA).

Every clip is read back by our STT model (faster-whisper CT2, CPU) and re-synthesised with another seed while its WER
is above --max-wer (0.15); the most readable take is kept. The accepted take of every clip is recorded (md5 of its
audio, WER, takes) in cache/native-clips.json, so a re-run is idempotent: a clip that was kept above the threshold as
the best of its takes (e.g. the greetings, where the STT always hears the name "Ayseləm" as "Ayselam") is not retaken
unless --retake-kept. A JSON report (per-clip WER, hypothesis, seed, duration) is written next to the listening copies
(wav) in ~/AzCallLocal/liveagent/clips-<tag>/.

Usage (synthesis loads the TTS model -> hold the Apple-GPU lock):
  scripts/local/with_mps_lock.sh work/venvs/local-ai/bin/python tools/live-agent/native_clips.py [--force] [--no-verify]
      [--retake-kept] [--max-wer 0.15] [--seeds 5] [--only REGEX]
Never loads the TTS model (no lock needed):
  work/venvs/local-ai/bin/python tools/live-agent/native_clips.py --dry-run   # what a run would (re)synthesise
  work/venvs/local-ai/bin/python tools/live-agent/native_clips.py --adopt     # accept the cached clips as they are
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

if __name__ == "__main__":  # before server is imported; tests import this module without touching the env
    os.environ.setdefault("AZCALL_LIVE_TTS", "mms")
    os.environ["AZCALL_LIVE_NATIVE_CLIPS"] = "1"  # write under the native-clip cache key
sys.path.insert(0, str(Path(__file__).resolve().parent))
import server  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "native-clips.json"


def words(text: str) -> str:
    """Lower-cased word string for WER: the TTS normaliser's casing (İ -> i, I -> ı), punctuation dropped."""
    return " ".join(re.sub(r"[^\w\s]", " ", server.cb_normalize(text)).split())


def wer(ref: str, hyp: str) -> float:
    """Word error rate (Levenshtein over words) of hyp against ref; 1.0 for an empty hypothesis."""
    r, h = ref.split(), hyp.split()
    if not h:
        return 1.0
    if not r:
        return float(len(h))
    row = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, row[0] = row[0], i
        for j, hw in enumerate(h, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (rw != hw))
    return row[-1] / len(r)


def to16k(pcm: bytes):
    import numpy as np  # noqa: PLC0415

    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768
    n = int(len(x) * 16000 / server.OUT_SR)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def stt_wer(stt, pcm: bytes, text: str) -> tuple[float, str]:
    """(WER, hypothesis) of our STT model on the clip; WER 1.0 when nothing is recognised."""
    hyp = " ".join(s.text for s in stt.transcribe(to16k(pcm), language="az", beam_size=5)[0]).strip()
    return round(wer(words(text), words(hyp) if hyp else ""), 4), hyp


def load_stt(model: str, compute: str):
    from faster_whisper import WhisperModel  # noqa: PLC0415

    return WhisperModel(model, device="cpu", compute_type=compute, cpu_threads=8)


def pcm_md5(pcm: bytes) -> str:
    return hashlib.md5(pcm).hexdigest()


def load_manifest() -> dict:
    try:
        return json.loads((server.CACHE_DIR / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_manifest(manifest: dict) -> None:
    path = server.CACHE_DIR / MANIFEST
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def unique_clips() -> list[tuple[str, str, str, str]]:
    """[(set name, kind, text, ssml)] with one entry per cache file (the same text in two sets shares a file)."""
    seen: set[Path] = set()
    out = []
    for name, (kind, texts) in server.CLIP_SETS.items():
        for i, text in enumerate(texts):
            ssml = server.clip_ssml(kind, text, i)
            path = server.clip_cache_path(ssml, native=True)
            if path not in seen:
                seen.add(path)
                out.append((name, kind, text, ssml))
    return out


def cached_status(wer_value: float | None, accepted: bool, args) -> str | None:
    """What to do with a cached clip: a status string (keep it, no new takes) or None (retake it)."""
    if wer_value is None or wer_value <= args.max_wer:
        return "cached"
    if accepted and not args.retake_kept:
        return "cached-kept"  # accepted earlier as the best of its takes: no new GPU takes
    if args.adopt:
        return "adopted"
    if args.dry_run:
        return "would-retake"
    return None


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="re-synthesise clips that are already cached")
    parser.add_argument("--no-verify", action="store_true", help="skip the STT read-back (one take per clip)")
    parser.add_argument("--max-wer", type=float, default=0.15, help="re-synthesise (new seed) while the STT WER is above this")
    parser.add_argument("--seeds", type=int, default=5, help="takes per clip at most")
    parser.add_argument("--retake-kept", action="store_true",
                        help="also retake cached clips that an earlier run kept above --max-wer as the best of its takes")
    parser.add_argument("--dry-run", action="store_true",
                        help="only report what a run would (re)synthesise; never loads the TTS model, writes nothing")
    parser.add_argument("--adopt", action="store_true",
                        help="accept every cached clip as it is (record it in the manifest); never loads the TTS model")
    parser.add_argument("--stt-model", default=str(ROOT / "work/azure-mirror/models/azcall-asr-soup-v124-ct2-float16"))
    parser.add_argument("--stt-compute", default="int8", help="faster-whisper compute_type on CPU (int8 | float32)")
    parser.add_argument("--only", help="regex: only clips whose text matches")
    parser.add_argument("--out", help="listening copies + report.json (default ~/AzCallLocal/liveagent/clips-<tag>)")
    args = parser.parse_args(argv)
    server.NATIVE_CLIPS = True

    tag = server.cb_tag()
    out_dir = Path(args.out).expanduser() if args.out else Path.home() / "AzCallLocal" / "liveagent" / f"clips-{tag}"
    synth_allowed = not (args.dry_run or args.adopt)
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        server.CACHE_DIR.mkdir(exist_ok=True)
    stt = None if args.no_verify else load_stt(args.stt_model, args.stt_compute)
    manifest = load_manifest()
    clips = [c for c in unique_clips() if not args.only or re.search(args.only, c[2])]
    mode = " (dry run)" if args.dry_run else " (adopt)" if args.adopt else ""
    print(f"voice {tag}: {len(clips)} unique clips -> {server.CACHE_DIR}{mode}", flush=True)
    rows = []
    started_all = time.time()
    for n, (name, kind, text, ssml) in enumerate(clips):
        path = server.clip_cache_path(ssml, native=True)
        row = {"set": name, "text": text, "file": path.name}
        entry = manifest.get(path.name) or {}
        best: dict | None = None
        if path.exists() and not args.force:
            pcm = path.read_bytes()
            best = {"pcm": pcm, "seed": entry.get("seed"), "synth_s": 0.0}
            if stt is not None:
                best["wer"], best["hyp"] = stt_wer(stt, pcm, text)
            status = cached_status(best.get("wer"), entry.get("pcm_md5") == pcm_md5(pcm), args)
            if status:
                row["status"] = status
        elif not synth_allowed:
            row["status"] = "would-synthesise" if args.dry_run else "missing"
        takes = 0
        if "status" not in row:
            for k in range(args.seeds if stt is not None else 1):
                seed = 100 * k  # the early-stop retry inside uses seed+1..seed+3
                t0 = time.time()
                pcm = server._chatterbox_tts(ssml, seed=seed, use_cache=False)  # noqa: SLF001
                take = {"pcm": pcm, "seed": seed, "synth_s": round(time.time() - t0, 2)}
                takes += 1
                if stt is not None:
                    take["wer"], take["hyp"] = stt_wer(stt, pcm, text)
                    print(f"   take seed={seed}: WER {take['wer']:.2f} hyp={take['hyp']!r} ({take['synth_s']}s)", flush=True)
                if best is None or take.get("wer", 0.0) < best.get("wer", 1e9):
                    best = take
                if stt is None or take["wer"] <= args.max_wer:
                    break
            assert best is not None
            path.write_bytes(best["pcm"])
            row["status"] = "written" if best.get("wer", 0.0) <= args.max_wer else "written-above-threshold"
        if best is None:  # dry run / adopt of a missing clip
            row.update(wer=None, hyp=None, seed=None, takes=0, audio_s=None, synth_s=None)
            rows.append(row)
            print(f"{n:02d} {name:12s} {row['status']} {text!r}", flush=True)
            continue
        audio_s = len(best["pcm"]) / 2 / server.OUT_SR
        row.update(wer=best.get("wer"), hyp=best.get("hyp"), seed=best["seed"], takes=takes, audio_s=round(audio_s, 2),
                   synth_s=best["synth_s"])
        if not args.dry_run:
            md5 = pcm_md5(best["pcm"])
            if row["status"] in ("written", "written-above-threshold", "adopted") or entry.get("pcm_md5") != md5:
                entry = {"text": text, "set": name, "pcm_md5": md5, "seed": best["seed"], "takes": takes or None,
                         "status": row["status"], "max_wer": args.max_wer, "when": time.strftime("%Y-%m-%d %H:%M")}
            entry.update(wer=best.get("wer"), hyp=best.get("hyp"))
            manifest[path.name] = entry
            save_manifest(manifest)
            import numpy as np  # noqa: PLC0415
            import soundfile as sf  # noqa: PLC0415

            pcm = server.postprocess_pcm(best["pcm"], "CLIP", text, fade_in_ms=server.CB_FADE_MS)  # as the agent plays it
            sf.write(out_dir / f"{n:02d}-{name}.wav", np.frombuffer(pcm, dtype=np.int16), server.OUT_SR)
        rows.append(row)
        w = f"{row['wer']:.2f}" if row["wer"] is not None else "-"
        print(f"{n:02d} {name:12s} WER {w:>4s} takes {takes} {row['status']:8s} {audio_s:4.2f}s {text!r} -> {row['hyp']!r}",
              flush=True)
    scored = [r["wer"] for r in rows if r["wer"] is not None]
    s = server.cb_settings()
    summary = {"voice": tag, "settings": server._cb_voice(s), "ckpt": s["ckpt"],  # noqa: SLF001
               "repetition_guard": s["repetition_guard"], "clips": len(rows), "max_wer": args.max_wer,
               "wer_mean": round(sum(scored) / len(scored), 3) if scored else None,
               "above_threshold": sum(1 for w in scored if w > args.max_wer),
               "synthesised": sum(r["takes"] for r in rows),
               "minutes": round((time.time() - started_all) / 60, 1), "rows": rows}
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False))
    if not args.dry_run:
        (out_dir / "report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"listening copies + report: {out_dir}")
    return summary


if __name__ == "__main__":
    main()
