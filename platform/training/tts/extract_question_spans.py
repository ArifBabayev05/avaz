"""Recover standalone question spans from longer real-speech clips using exact ASR word alignment.

Never cut by text-length ratios. Require a unique exact word match, monotonic
timestamps and a real gap from adjacent words. Crops remain pending human review.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from mine_question_data import lexical
from question_lab import digest, read_jsonl, write_json
from question_prosody import classify


def questions(text):
    result = []
    for span in re.findall(r"[^.!?]+[.!?]", text):
        span = span.strip()
        kind = classify(span)["kind"]
        if span.endswith("?") and 3 <= len(lexical(span).split()) <= 16 and kind in {"Q_YN", "Q_WH", "Q_ALT", "Q_TAG"}:
            result.append((span, kind))
    return result


def align_span(text, word_times, duration):
    tokens = []
    for word, start, end in word_times:
        if not (0 <= start < end <= duration+.05):
            return None, "invalid_timestamps"
        for token in lexical(word).split():
            tokens.append((token, start, min(end, duration)))
    if any(b[1] < a[1] or b[2] < a[2] for a, b in zip(tokens, tokens[1:])):
        return None, "nonmonotonic_timestamps"
    target = lexical(text).split()
    matches = [i for i in range(len(tokens)-len(target)+1)
               if [r[0] for r in tokens[i:i+len(target)]] == target]
    if len(matches) != 1:
        return None, "missing_or_ambiguous_word_match"
    i, n = matches[0], len(target)
    begin, end = tokens[i][1], tokens[i+n-1][2]
    if i:
        gap = begin-tokens[i-1][2]
        if gap < .06:
            return None, "no_onset_gap"
        start = max(begin-.15, tokens[i-1][2]+gap/2)
    else:
        start = max(0, begin-.15)
    if i+n < len(tokens):
        gap = tokens[i+n][1]-end
        if gap < .06:
            return None, "no_end_gap"
        stop = min(end+.2, end+gap/2)
    else:
        stop = min(duration, end+.2)
    if not 1.5 <= stop-start <= 10:
        return None, "crop_duration"
    return (round(start, 4), round(stop, 4)), None


def plan(manifest, punctuation, metrics, heldout, limit):
    overlay = {r["audio"]: r["text"] for r in read_jsonl(punctuation)}
    evidence = {r["audio"]: r for path in metrics for r in read_jsonl(path)}
    blocked = {lexical(r["text"]) for r in read_jsonl(heldout)}
    selected = []
    for row in read_jsonl(manifest):
        m = evidence.get(row["audio"], {})
        if not (m.get("agreement", 0) >= .9 and m.get("snr_db", 0) >= 20 and
                m.get("ovrl_mos", 0) >= 3 and m.get("clip_ratio", 1) <= .001):
            continue
        text = overlay.get(row["audio"], row["text"])
        if lexical(text) != lexical(row["text"]):
            continue
        spans = [(t, k) for t, k in questions(text) if lexical(t) not in blocked]
        # Focus on questions inside mixed clips, not the already mined whole-clip questions.
        if spans and classify(text)["kind"] == "UNKNOWN":
            selected.append({**row, "punctuated_text": text, "question_spans": spans,
                             "quality_evidence": m})
    selected.sort(key=lambda r: hashlib.sha256(r["audio"].encode()).hexdigest())
    speakers, result = Counter(), []
    for row in selected:
        if speakers[row["speaker"]] < 2 and len(result) < limit:
            result.append(row)
            speakers[row["speaker"]] += 1
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--punctuation", type=Path, required=True)
    p.add_argument("--metrics", type=Path, nargs="+", required=True)
    p.add_argument("--heldout", type=Path, required=True)
    p.add_argument("--audio-root", type=Path, required=True)
    p.add_argument("--stt-model", type=Path)
    p.add_argument("--limit", type=int, default=24)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rows = plan(a.manifest, a.punctuation, a.metrics, a.heldout, a.limit)
    a.out.mkdir(parents=True, exist_ok=True)
    identity = {"manifest_sha256": digest(a.manifest), "punctuation_sha256": digest(a.punctuation),
                "metrics_sha256": {str(f): digest(f) for f in a.metrics}, "heldout_sha256": digest(a.heldout),
                "audio_files": [r["audio"] for r in rows], "script_sha256": digest(Path(__file__)),
                "classifier_sha256": digest(Path(__file__).with_name("question_prosody.py")),
                "lexical_code_sha256": digest(Path(__file__).with_name("mine_question_data.py")),
                "source_audio_sha256": {r["audio"]: digest(a.audio_root/r["audio"]) for r in rows},
                "stt_model_sha256": digest(a.stt_model/"model.bin") if a.stt_model else None,
                "training_ready": 0}
    config = a.out/"config.json"
    if config.exists() and json.loads(config.read_text()) != identity:
        raise ValueError("span extraction identity changed")
    write_json(config, identity)
    write_json(a.out/"source_plan.json", rows)
    print(json.dumps({"source_clips": len(rows), "question_spans": sum(len(r["question_spans"]) for r in rows),
                      "mode": "extract" if a.stt_model else "plan_only"}), flush=True)
    if not a.stt_model:
        return
    import soundfile as sf
    from faster_whisper import WhisperModel
    from librosa import resample

    stt = WhisperModel(str(a.stt_model), device="cpu", compute_type="int8", cpu_threads=a.threads)
    journal = a.out/"crops.jsonl"
    completed = a.out/"sources.jsonl"
    done = {r["audio"] for r in read_jsonl(completed)} if completed.exists() else set()
    all_crops = read_jsonl(journal) if journal.exists() else []
    crop_by_id = {r["id"]: r for r in all_crops}
    if len(crop_by_id) != len(all_crops):
        raise ValueError("duplicate existing crop IDs")
    for row in all_crops:
        if digest(a.out/row["audio"]) != row["audio_sha256"]:
            raise ValueError("previously extracted audio changed")
    for row in rows:
        if row["audio"] in done:
            continue
        path = a.audio_root/row["audio"]
        y, sr = sf.read(path, dtype="float32")
        if y.ndim != 1:
            raise ValueError("source is not mono; don't silently mix speakers")
        audio = resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
        segments, _ = stt.transcribe(audio, language="az", beam_size=5, word_timestamps=True)
        segments = list(segments)
        word_times = [(w.word, w.start, w.end) for s in segments for w in s.words or []]
        reasons, new = Counter(), []
        for text, kind in row["question_spans"]:
            bounds, reason = align_span(text, word_times, len(y)/sr)
            if bounds is None:
                reasons[reason] += 1
                continue
            item_id = "qs-"+hashlib.sha256((row["audio"]+text+str(bounds)).encode()).hexdigest()[:16]
            filename = item_id+".flac"
            crop = y[round(bounds[0]*sr):round(bounds[1]*sr)]
            if item_id in crop_by_id:
                # A prior attempt may have committed the crop journal before its
                # source completion record. Never duplicate that crop on resume.
                continue
            sf.write(a.out/filename, crop, sr, subtype="PCM_16")
            record = {"id": item_id, "text": text, "question_type": kind, "audio": filename,
                      "audio_sha256": digest(a.out/filename), "speaker": row["speaker"],
                      "duration": round(len(crop)/sr, 4), "sample_rate": sr,
                      "source_audio": str(path), "source_sha256": digest(path), "crop_s": bounds,
                      "quality_evidence": row["quality_evidence"], "review_status": "pending",
                      "eligible_for_training": False}
            new.append(record)
            crop_by_id[item_id] = record
        with journal.open("a") as f:
            for r in new:
                f.write(json.dumps(r, ensure_ascii=False)+"\n")
        all_crops.extend(new)
        with completed.open("a") as f:
            f.write(json.dumps({"audio": row["audio"], "source_sha256": digest(path),
                                "word_times": word_times, "accepted_for_review": len(new),
                                "rejected": dict(reasons)}, ensure_ascii=False)+"\n")
        print(json.dumps({"source": row["audio"], "crops": len(new), "rejected": dict(reasons)}), flush=True)
    write_json(a.out/"complete.json", {**identity, "pending_review_crops": len(all_crops)})


if __name__ == "__main__":
    main()
