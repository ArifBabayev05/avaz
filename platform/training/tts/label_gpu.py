"""Label unlabelled Azerbaijani audio for TTS/ASR training with our own CTranslate2 models only (no Azure).

Per media file: decode to 16 kHz, VAD-chunk at silences (<= max-sec), transcribe every chunk with each model,
keep a chunk only when the models agree (mean word-overlap of the best hypothesis with the others >= --min-agree)
and write the best hypothesis as the label. Designed for a GPU session (Colab/Kaggle: --device cuda, float16),
but runs on CPU too. Output mirrors pseudo_label_fusion.py: <out>/<dataset>/audio/*.flac + manifest.<host>.jsonl.
Usage: label_gpu.py --inputs '/content/raw/*.webm' --out /content/labels --dataset youtube-az-v2 \\
         --models /content/models/soup-v124,/content/models/soup-v1v2,/content/models/v1 --device cuda
Re-segmenting over-long clips (a pause-less speech run stays ONE VAD chunk of any length, which the TTS builder
drops): --min-silence-ms 200 ends speech segments at shorter pauses, --force-split cuts every chunk still longer
than --max-sec at its quietest 20 ms frame (middle 40 %) recursively, --input-list gives the files explicitly and
--media-regex '^(.*)-\\d{4}$' maps piece files <video>-<nnnn>.flac back to media=<video> (clip ids stay unique:
<file stem>-<piece>). Such rows carry label_origin "ct2_agreement_resplit", "input" (file stem, used to resume)
and "forced_split" (whether the piece came from an energy cut rather than a VAD pause).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
import socket
import time
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000
FRAME = SR * 20 // 1000  # 20 ms energy frames for forced splits


def decode(path: Path) -> np.ndarray | None:
    """Any container/codec -> 16 kHz mono float32 through PyAV (no ffmpeg binary needed)."""
    from faster_whisper.audio import decode_audio  # noqa: PLC0415

    try:
        return np.asarray(decode_audio(str(path), sampling_rate=SR), dtype=np.float32)
    except Exception as error:  # noqa: BLE001 - unreadable media is reported and retried on the next run
        print(json.dumps({"decode_failed": path.name, "error": f"{type(error).__name__}: {str(error)[:200]}"}), flush=True)
        return None


def chunks_by_vad(audio: np.ndarray, max_sec: float, min_sec: float, min_silence_ms: int = 400) -> list[tuple[int, int]]:
    from faster_whisper.vad import VadOptions, get_speech_timestamps  # noqa: PLC0415

    speech = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=min_silence_ms, speech_pad_ms=150))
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


def quietest_cut(clip: np.ndarray) -> int:
    """Sample offset of the centre of the lowest-RMS 20 ms frame within the middle 40 % of the clip."""
    lo, hi = int(len(clip) * 0.3), int(len(clip) * 0.7)
    n = (hi - lo) // FRAME
    if n < 1:
        return len(clip) // 2
    frames = clip[lo : lo + n * FRAME].reshape(n, FRAME).astype(np.float64)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    return lo + int(np.argmin(rms)) * FRAME + FRAME // 2


def force_split(audio: np.ndarray, chunks: list[tuple[int, int]], max_sec: float, min_sec: float) -> tuple[list[tuple[int, int, bool]], int]:
    """Cut every chunk longer than max_sec at the quietest frame of its middle 40 %, recursively, until each piece is
    <= max_sec. Pieces shorter than min_sec are merged into the shorter neighbour (dropped only when no neighbour can
    take them without exceeding max_sec). Returns [(start, end, forced)] in time order and the number of cuts made."""
    out: list[tuple[int, int, bool]] = []
    cuts = 0
    for s, e in chunks:
        if (e - s) / SR <= max_sec:
            out.append((s, e, False))
            continue
        pieces: list[tuple[int, int]] = []
        stack = [(s, e)]
        while stack:
            a, b = stack.pop()
            if (b - a) / SR <= max_sec:
                pieces.append((a, b))
                continue
            cut = a + quietest_cut(audio[a:b])
            cuts += 1
            stack.extend([(cut, b), (a, cut)])  # the left piece is popped next, so pieces come out in time order
        pieces.sort()
        i = 0
        while i < len(pieces):
            a, b = pieces[i]
            if (b - a) / SR >= min_sec:
                i += 1
                continue
            neighbours = [j for j in (i - 1, i + 1) if 0 <= j < len(pieces)
                          and (max(b, pieces[j][1]) - min(a, pieces[j][0])) / SR <= max_sec]
            if not neighbours:
                pieces.pop(i)  # same fate as a too-short VAD chunk
                continue
            j = min(neighbours, key=lambda k: pieces[k][1] - pieces[k][0])
            lo, hi = sorted((i, j))
            pieces[lo] = (pieces[lo][0], pieces[hi][1])
            pieces.pop(hi)
            i = lo
        out.extend((a, b, True) for a, b in pieces)
    return out, cuts


def words(text: str) -> list[str]:
    return [w.strip(".,!?;:\"'()").lower() for w in text.split() if w.strip(".,!?;:\"'()")]


def overlap(a: str, b: str) -> float:
    wa, wb = words(a), words(b)
    if not wa or not wb:
        return 0.0
    matches = sum(block.size for block in SequenceMatcher(None, wa, wb, autojunk=False).get_matching_blocks())
    return 2 * matches / (len(wa) + len(wb))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", default=None, help="glob of media files")
    parser.add_argument("--input-list", default=None, help="file with one media path per line (instead of / in addition to --inputs)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--models", required=True, help="comma-separated CTranslate2 model dirs; the first is the label source")
    parser.add_argument("--device", default="auto", help="cuda | cpu | auto")
    parser.add_argument("--compute-type", default=None, help="default float16 on cuda, int8_float32 on cpu")
    parser.add_argument("--min-agree", type=float, default=0.80)
    parser.add_argument("--max-sec", type=float, default=25.0)
    parser.add_argument("--min-sec", type=float, default=2.0)
    parser.add_argument("--min-silence-ms", type=int, default=400, help="VAD: a pause must last this long to end a speech segment")
    parser.add_argument("--force-split", action="store_true",
                        help="cut chunks still longer than --max-sec at the quietest 20 ms frame of their middle 40 %%, recursively")
    parser.add_argument("--media-regex", default=None,
                        help="regex on the input file stem; group(1) becomes the manifest media field, e.g. '^(.*)-\\d{4}$'")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if not args.inputs and not args.input_list:
        parser.error("give --inputs and/or --input-list")
    from faster_whisper import WhisperModel  # noqa: PLC0415

    device = args.device
    if device == "auto":
        import ctranslate2  # noqa: PLC0415

        device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    compute = args.compute_type or ("float16" if device == "cuda" else "int8_float32")
    models = [WhisperModel(m, device=device, compute_type=compute, cpu_threads=args.threads) for m in args.models.split(",") if m]
    files = sorted(glob.glob(args.inputs)) if args.inputs else []
    if args.input_list:
        listed = [line.strip() for line in Path(args.input_list).read_text(encoding="utf-8").splitlines()]
        files = sorted(set(files) | {line for line in listed if line and not line.startswith("#")})
    files = [f for f in files if int(hashlib.sha1(Path(f).stem.encode()).hexdigest()[:8], 16) % args.shards == args.shard]
    media_re = re.compile(args.media_regex) if args.media_regex else None

    def media_of(stem: str) -> str:
        match = media_re.search(stem) if media_re else None
        return match.group(1) if match and match.group(1) else stem

    if args.limit:
        files = files[: args.limit]
    out = Path(args.out) / args.dataset
    (out / "audio").mkdir(parents=True, exist_ok=True)
    manifest = out / f"manifest.shard{args.shard}.{socket.gethostname()}.jsonl"
    done = set()
    for path in out.glob("manifest.*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                done.add(row.get("input") or row["media"])  # "input" = file stem when --media-regex folds pieces into one media
            except (ValueError, KeyError, AttributeError):
                pass

    def transcribe(model, clip: np.ndarray) -> str:
        segments, _ = model.transcribe(clip, language="az", beam_size=5, temperature=0.0, compression_ratio_threshold=2.2,
                                       condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segments)

    stats = {"files": 0, "chunks": 0, "kept": 0, "kept_sec": 0.0, "forced_splits": 0}
    extra = {"label_origin": "ct2_agreement_resplit"} if args.force_split else {"label_origin": "ct2_agreement"}
    t0 = time.time()
    for media in files:
        stem = Path(media).stem
        if stem in done:
            continue
        media_id = media_of(stem)
        tag = {"input": stem} if media_re else {}
        audio = decode(Path(media))
        if audio is None:
            # No manifest row: a broken decoder (e.g. an incompatible PyAV) must not mark every file as done.
            continue
        rows: list[dict] = []
        reason = "too_short"
        if len(audio) > SR * 10:
            lang, prob, _ = models[0].detect_language(audio[: SR * 30])
            reason = f"lang={lang}:{prob:.2f}"
            if lang == "az" and prob >= 0.5:
                reason = "no_agreeing_chunks"
                chunks = [(s, e, False) for s, e in chunks_by_vad(audio, args.max_sec, args.min_sec, args.min_silence_ms)]
                if args.force_split:
                    chunks, cuts = force_split(audio, [(s, e) for s, e, _ in chunks], args.max_sec, args.min_sec)
                    stats["forced_splits"] += cuts
                for index, (s, e, forced) in enumerate(chunks):
                    clip = audio[s:e]
                    hyps = [transcribe(m, clip) for m in models]
                    stats["chunks"] += 1
                    if not hyps[0].strip() or len(words(hyps[0])) < 3:
                        continue
                    others = [h for h in hyps[1:] if h.strip()]
                    agree = float(np.mean([overlap(hyps[0], h) for h in others])) if others else 1.0
                    if agree < args.min_agree:
                        continue
                    clip_id = f"{stem}-{index:04d}"
                    sf.write(out / "audio" / f"{clip_id}.flac", clip, SR, format="FLAC", subtype="PCM_16")
                    rows.append({"audio": f"{args.dataset}/audio/{clip_id}.flac", "text": hyps[0], "source": args.dataset,
                                 "split": "validation" if int(hashlib.sha1(media_id.encode()).hexdigest()[:6], 16) % 40 == 0 else "train",
                                 "duration": round((e - s) / SR, 3), "media": media_id, "agreement": round(agree, 3),
                                 **extra, **tag, **({"forced_split": forced} if args.force_split else {})})
                    stats["kept"] += 1
                    stats["kept_sec"] += (e - s) / SR
        with manifest.open("a", encoding="utf-8") as handle:
            handle.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
                         or json.dumps({"media": media_id, "skipped": True, "reason": reason, **tag}) + "\n")
        stats["files"] += 1
        print(json.dumps({**stats, "kept_hours": round(stats["kept_sec"] / 3600, 2), "elapsed_min": round((time.time() - t0) / 60, 1),
                          "last": stem}), flush=True)


if __name__ == "__main__":
    main()
