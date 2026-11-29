"""Build a Chatterbox T3 fine-tuning dataset from AzCall TTS manifests (JSONL rows: audio, text, speaker, duration).

Writes <out>/wavs/<id>.wav (16 kHz mono PCM16, silence-trimmed, peak-normalised), <out>/manifest.jsonl (id, audio,
text = TTS-normalised, text_raw, speaker, duration, split), <out>/metadata.csv (chatterbox-finetuning's LJSpeech
"id|raw|normalised" file), <out>/refs/<speaker>.wav (one 5-10 s reference clip per speaker) and <out>/stats.json.
Rows are dropped when too short/long, text too long for T3 (>1000 text tokens), foreign script, or unknown tokenizer
chars. A speaker above --max-speaker-share of the total hours is subsampled (except --keep-all speakers).
--pack also writes <out>.tar holding the dataset plus this directory's scripts under <name>/code/, ready for Google Drive.
Speech tokens / speaker embeddings are the next step: precompute_tokens.py (needs chatterbox-tts; Mac or Colab).
Usage: prepare_data.py --manifest work/tts-data/tts-v1/manifest.jsonl --manifest work/tts-data/owner-voice-v1/manifest.jsonl \
         --root work/tts-data --out work/tts-data/chatterbox-v1 --keep-all arif --pack
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
import tarfile
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from az_tts_text import az_lower, has_foreign_script, normalize  # noqa: E402

SR = 16_000
PAD_SEC = 0.1
VAL_SPLITS = {"validation", "val", "dev", "test"}


def resolve_audio(rel: str, root: Path, manifest: Path) -> Path | None:
    for base in (root, manifest.parent, manifest.parent.parent):
        if (base / rel).is_file():
            return base / rel
    return None


def process_audio(src: str, dst: str) -> float:
    """Mono 16 kHz, trim leading/trailing silence (keep 100 ms), peak 0.9, PCM16. Returns the new duration."""
    import librosa  # noqa: PLC0415

    x, sr = sf.read(src, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    _, (start, end) = librosa.effects.trim(x, top_db=40)
    pad = int(PAD_SEC * SR)
    x = x[max(0, start - pad): min(len(x), end + pad)]
    peak = float(np.abs(x).max()) if len(x) else 0.0
    if peak > 0:
        x = x * (0.9 / peak)
    sf.write(dst, x, SR, subtype="PCM_16")
    return len(x) / SR


class TokenCheck:
    """Counts text tokens exactly like MTLTokenizer.encode (lower, NFKD, [lang] prefix, [SPACE])."""

    def __init__(self, path: Path, language_token: str):
        from tokenizers import Tokenizer  # noqa: PLC0415

        self.tok = Tokenizer.from_file(str(path))
        self.unk = self.tok.token_to_id("[UNK]")
        self.tag = f"[{language_token}]"

    def count(self, text: str) -> tuple[int, bool]:
        ids = self.tok.encode(self.tag + unicodedata.normalize("NFKD", text.lower()).replace(" ", "[SPACE]")).ids
        return len(ids), self.unk in ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", action="append", required=True)
    parser.add_argument("--root", default="work/tts-data", help="dir that contains <source>/audio/...")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0, help="rows per manifest (0 = all)")
    parser.add_argument("--speaker-from", default="media", help="row field used as speaker when 'speaker' is missing")
    parser.add_argument("--min-dur", type=float, default=1.0)
    parser.add_argument("--max-dur", type=float, default=20.0)
    parser.add_argument("--max-cps", type=float, default=0.0,
                        help="drop clips whose raw text has more than this many chars per second (speaking-rate cap; 17 ≈ 7 syl/s for Azerbaijani, 0 = off)")
    parser.add_argument("--max-text-tokens", type=int, default=1000,
                        help="T3Config.multilingual().max_text_tokens is 2048; speech is capped at 850 tokens (34 s) anyway")
    parser.add_argument("--val-frac", type=float, default=0.02)
    parser.add_argument("--val-max", type=int, default=400)
    parser.add_argument("--max-speaker-share", type=float, default=0.15)
    parser.add_argument("--keep-all", action="append", default=[], help="speakers exempt from the share cap (owner voice)")
    parser.add_argument("--language-token", default="tr")
    parser.add_argument("--tokenizer", help="grapheme_mtl_merged_expanded_v1.json (default: download from ResembleAI/chatterbox)")
    parser.add_argument("--no-token-check", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    (out / "wavs").mkdir(parents=True, exist_ok=True)
    (out / "refs").mkdir(exist_ok=True)

    checker = None
    if not args.no_token_check:
        path = args.tokenizer
        if not path:
            from huggingface_hub import hf_hub_download  # noqa: PLC0415

            path = hf_hub_download("ResembleAI/chatterbox", "grapheme_mtl_merged_expanded_v1.json")
        checker = TokenCheck(Path(path), args.language_token)

    reasons: Counter = Counter()
    rows: list[dict] = []
    seen: set[str] = set()
    for manifest_path in args.manifest:
        manifest = Path(manifest_path)
        lines = manifest.read_text(encoding="utf-8").splitlines()
        if args.limit:
            lines = lines[: args.limit]
        for line in lines:
            row = json.loads(line)
            speaker = str(row.get("speaker") or row.get(args.speaker_from) or "unknown")
            src = resolve_audio(row["audio"], Path(args.root), manifest)
            if src is None:
                reasons["missing_audio"] += 1
                continue
            if not (args.min_dur <= float(row.get("duration", 0)) <= args.max_dur):
                reasons["duration"] += 1
                continue
            raw = " ".join(str(row["text"]).split())
            if args.max_cps and len(raw) / max(float(row.get("duration", 0)), 0.1) > args.max_cps:
                reasons["too_fast"] += 1
                continue
            if has_foreign_script(raw):
                reasons["foreign_script"] += 1
                continue
            text = normalize(raw)
            if len(text) < 3 or not re.search(r"[a-zəğıöüçş]", text):
                reasons["empty_text"] += 1
                continue
            if checker is not None:
                n_tokens, has_unk = checker.count(text)
                if has_unk:
                    reasons["unk_token"] += 1
                    continue
                if n_tokens > args.max_text_tokens:
                    reasons["text_too_long"] += 1
                    continue
            clip_id = re.sub(r"[^A-Za-z0-9_-]", "_", f"{speaker}_{Path(row['audio']).stem}")
            if clip_id in seen:
                reasons["duplicate_id"] += 1
                continue
            seen.add(clip_id)
            split = "val" if str(row.get("split", "")).lower() in VAL_SPLITS else None
            rows.append({"id": clip_id, "src": str(src), "text": text, "text_raw": raw, "speaker": speaker,
                         "duration": float(row["duration"]), "split": split, "role": row.get("role"),
                         "snr_db": row.get("snr_db"), "source": row.get("source") or manifest.parent.name})

    # Cap any speaker's share of the hours (the model should not collapse onto one podcast host).
    hours = defaultdict(float)
    for r in rows:
        hours[r["speaker"]] += r["duration"] / 3600
    total = sum(hours.values())
    kept: list[dict] = []
    for speaker, group in _by(rows, "speaker").items():
        if speaker not in args.keep_all and hours[speaker] > args.max_speaker_share * total:
            rng.shuffle(group)
            budget = args.max_speaker_share * total * 3600
            acc, cut = 0.0, []
            for r in group:
                if acc + r["duration"] > budget:
                    break
                acc += r["duration"]
                cut.append(r)
            reasons["speaker_cap"] += len(group) - len(cut)
            group = cut
        kept.extend(group)
    rows = kept

    # Validation split: honour the manifest's own split, else a per-speaker fraction.
    n_val = sum(r["split"] == "val" for r in rows)
    for speaker, group in _by([r for r in rows if r["split"] is None], "speaker").items():
        if len(group) < 20:
            continue
        rng.shuffle(group)
        for r in group[: max(1, round(len(group) * args.val_frac))]:
            if n_val < args.val_max:
                r["split"] = "val"
                n_val += 1
    for r in rows:
        r["split"] = r["split"] or "train"

    jobs = [(r["src"], str(out / "wavs" / f"{r['id']}.wav")) for r in rows]
    with ProcessPoolExecutor(args.workers) as pool:
        for r, duration in zip(rows, pool.map(process_audio, *zip(*jobs), chunksize=16) if jobs else []):
            r["duration"] = round(duration, 3)
    rows = [r for r in rows if r["duration"] >= args.min_dur]

    # One reference clip per speaker: 5-10 s, operator turns preferred, best SNR.
    for speaker, group in _by(rows, "speaker").items():
        def score(r: dict) -> tuple:
            return (5 <= r["duration"] <= 10, r.get("role") == "operator", r.get("snr_db") or 0, -abs(r["duration"] - 7))
        best = max(group, key=score)
        shutil.copy(out / "wavs" / f"{best['id']}.wav", out / "refs" / f"{speaker}.wav")

    with (out / "manifest.jsonl").open("w", encoding="utf-8") as man, (out / "metadata.csv").open("w", encoding="utf-8") as csv:
        for r in rows:
            man.write(json.dumps({"id": r["id"], "audio": f"wavs/{r['id']}.wav", "text": r["text"], "text_raw": r["text_raw"],
                                  "speaker": r["speaker"], "duration": r["duration"], "split": r["split"],
                                  "source": r["source"]}, ensure_ascii=False) + "\n")
            csv.write(f"{r['id']}|{r['text_raw'].replace('|', ' ')}|{r['text']}\n")
    stats = {"rows": len(rows), "hours": round(sum(r["duration"] for r in rows) / 3600, 2), "dropped": dict(reasons),
             "speakers": len({r["speaker"] for r in rows}), "val_rows": sum(r["split"] == "val" for r in rows),
             "hours_per_speaker": {s: round(sum(r["duration"] for r in g) / 3600, 2) for s, g in
                                   sorted(_by(rows, "speaker").items(), key=lambda kv: -sum(r["duration"] for r in kv[1]))},
             "language_token": args.language_token, "sample_rate": SR}
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "hours_per_speaker"}, ensure_ascii=False))
    print(json.dumps({"top_speakers": dict(list(stats["hours_per_speaker"].items())[:10])}, ensure_ascii=False))

    if args.pack:
        tar_path = out.with_suffix(".tar")
        code_dir = Path(__file__).resolve().parent
        with tarfile.open(tar_path, "w") as tar:
            tar.add(out, arcname=out.name)
            for f in sorted(code_dir.iterdir()):
                if f.suffix in {".py", ".txt", ".md", ".ipynb"}:
                    tar.add(f, arcname=f"{out.name}/code/{f.name}")  # inside the dataset dir: <name>/code/
        print(json.dumps({"tar": str(tar_path), "size_gb": round(tar_path.stat().st_size / 1e9, 2)}))


def _by(rows: list[dict], key: str) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    return groups


if __name__ == "__main__":
    main()
