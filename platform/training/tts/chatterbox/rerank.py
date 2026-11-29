"""Best-of-N reranking for the Chatterbox [az] voice: generate several takes per chunk, keep the best one.

The T3 decoder samples speech tokens (temperature 0.8), so every seed gives a different take: some slur a word, some are
flat or start rushed, and with chatterbox's stock repetition guard many stop early (az-t3-v4, 10 dialogue lines x seeds
0-3: 26/40 raw early stops; 0/40 with cb_models.set_repetition_guard("relaxed")). synthesize() generates takes with
consecutive seeds (seed, seed+1, ...) until it has `best_of` complete takes or has made `best_of + retries` attempts,
scores them and returns the best (lower score = better):

  score = WER                      CT2 STT proxy vs the normalised text (0..1, capped at 1)
        + 1.0 x early stop         < MIN_S_PER_CHAR s of audio per character (a truncated take)
        + duration term            10 x the distance of s/char outside GOOD_S_PER_CHAR (0.046-0.090, +0.5 s slack
                                   for very short chunks), capped at 0.5
        + prosody tie-breaker      pause ratio near 0.20, syllables/s within 6.2-7.0, F0 range >= 12 st, an onset no
                                   faster than the rest of the take (owner: "start a bit slower"); scaled into
                                   [0, 0.5 / n_words), i.e. always less than ONE word error, so prosody only chooses
                                   between takes with the same WER - never at the cost of intelligibility.

best_of=1 is exactly the old synth_local --retries behaviour (first complete take; the last take when all stop early)
and costs no extra STT. Without an STT model the WER term is skipped (duration + prosody only).

early_accept (opt-in, deterministic): before each further take, the scores of the complete takes except the newest one
(so the STT still overlaps the GPU) are checked; once one is word-perfect (STT WER 0), has a plausible duration
and a prosody penalty <= early_accept (ACCEPT_PROSODY = 0.2), no more takes are generated and the best of the takes
made so far is returned (always >= 2 takes compared). Simulated on the relaxed dialogue pool (best-of-3, 2026-10-14):
same 10 picks, 2.8 instead of 3.0 takes per sentence.

plan_chunks(): the say-anything chunker of scripts/local/tts_say.sh (one implementation to import, e.g. for a server or
an eval suite that wants the product's chunking).

CLI (CPU only, no TTS model): score existing wavs, e.g. the onset analysis of a synth_local.py output folder
  rerank.py --wavs work/tts-eval/x/arif --results work/tts-eval/x/results.jsonl \
            --stt-model work/azure-mirror/models/azcall-asr-soup-v124-ct2-float16 [--out scores.jsonl] [--no-prosody]
"""
from __future__ import annotations

import argparse
import io
import json
import re
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from az_tts_text import normalize  # noqa: E402

MIN_S_PER_CHAR = 0.042  # good outputs never go below 0.046 s/char (141 scored samples, 2026-10-13)
GOOD_S_PER_CHAR = (0.046, 0.090)  # range of complete, well-paced takes (v2-v4 dialogue/long/test sets)
VOWELS = "aeəıioöuü"
TARGET_PAUSE = 0.20  # real call speech, prosody_stats.py pause_ratio
TARGET_SYL = (6.2, 7.0)  # native speaking rate (syllables per speech second)
MIN_F0_RANGE = 12.0  # semitones; flatter takes sound read-out (owner: expressive 0.5 beat 0.3)
ONSET_WORDS = 3  # the "onset" = speech start .. end of the 3rd word
STT_SR = 16000
MAX_CHUNK_WORDS = 14  # T3 reads at most this many (normalised) words per take: longer inputs used to stop early
SHORT_SENTENCE_WORDS = 3  # a sentence this short is spoken together with a neighbour (alone it sounds clipped)
MERGE_MAX_WORDS = 15  # ... up to this many words: 15-word dialogue lines gave 12/12 complete takes (relaxed guard)
ACCEPT_PROSODY = 0.2  # early_accept: max prosody penalty of a word-perfect take that ends the search
# Scoring v2 (AZCALL_RERANK_SCORING=v2, default v1 until the owner's A/B): prosody_stats' f0_range_st is mostly pyin
# octave errors on noisy takes (~17 st vs ~5.5 st octave-filtered), so v1's MIN_F0_RANGE favoured noisy/creaky takes; v2
# uses the octave-filtered range, and its pause term only punishes rushed takes (owner blind A/B 2026-10-26: the chosen
# take had more pauses in 27/40). The prosody tie-break weighs twice as much (still below one word error).
SCORING = os.environ.get("AZCALL_RERANK_SCORING", "v1").strip().lower()
V2_PAUSE = (0.17, 0.35)
V2_F0_ROBUST = (3.5, 9.0)
INLOOP_CPU_THREADS = 4  # CT2 threads for the scorer that runs beside the MPS decode loop (8 for offline scoring)


def words(text: str) -> str:
    """Normalised, punctuation-free word string used for WER (same rule as synth_local.py)."""
    return " ".join(re.sub(r"[^\w\s]", " ", normalize(text)).split())


def plan_chunks(text: str, *, max_words: int = MAX_CHUNK_WORDS, short: int = SHORT_SENTENCE_WORDS,
                merge_max_words: int = MERGE_MAX_WORDS, sent_pause: float = 0.3,
                clause_pause: float = 0.15) -> list[tuple[str, float]]:
    """Split text for synthesis: [(chunk, pause in s after it)], [] when the text has no words. Words are counted after
    normalisation (digits expand: "250.50 AZN" is 6 words), as the T3 decoder reads them.
      * one chunk per sentence; a dash is a clause pause (", ");
      * a sentence of <= short words ("Hə, tapdım.") joins the next sentence, or the previous one when it is the last
        or the next one is too long ("..., nədir? Ə."), as long as the pair has <= merge_max_words words;
      * a chunk without words ("...", "?!") stays with its neighbour (alone, T3 has nothing to read);
      * a sentence of > max_words words is cut at commas into the fewest groups of <= max_words, the smallest group as
        large as possible (no clipped 1-3 word tail); a longer comma-free clause stays whole;
      * pauses: sent_pause after a sentence end, clause_pause after a comma cut."""
    def n_words(s: str) -> int:
        return len(words(s).split())

    def attach_wordless(items: list[str]) -> list[str]:
        out: list[str] = []
        for item in items:
            if out and (not n_words(item) or not n_words(out[-1])):
                out[-1] += " " + item
            else:
                out.append(item)
        return out

    def split_clauses(sent: str) -> list[str]:
        clauses = [c for c in re.split(r"(?<=,)\s+", sent) if c.strip()]
        w = [n_words(c) for c in clauses]
        memo: dict[int, tuple] = {}

        def best(i: int) -> tuple:  # (groups, -smallest group, cut positions)
            if i == len(clauses):
                return 0, -10 ** 9, ()
            if i not in memo:
                options, total = [], 0
                for j in range(i, len(clauses)):
                    total += w[j]
                    if j > i and total > max_words:
                        break
                    n, neg_min, cuts = best(j + 1)
                    options.append((n + 1, max(neg_min, -total), (j + 1,) + cuts))
                memo[i] = min(options)
            return memo[i]

        parts, start = [], 0
        for end in best(0)[2]:
            parts.append(" ".join(clauses[start:end]))
            start = end
        return parts

    text = " ".join(re.sub(r"\s*[—–]\s*", ", ", text).split())
    items: list[list] = []  # [chunk, pause after it, is a whole sentence of <= short words]
    for sent in attach_wordless([s for s in re.split(r"(?<=[.!?…])\s+", text) if s.strip(" ,")]):
        parts = [sent] if n_words(sent) <= max_words else split_clauses(sent)
        parts = attach_wordless([p.strip(" ,") for p in parts if p.strip(" ,")])
        items += [[part, clause_pause, False] for part in parts[:-1]]
        items.append([parts[-1], sent_pause, len(parts) == 1 and n_words(parts[-1]) <= short])
    forward: list[list] = []  # a short sentence joins the next chunk ...
    for item in items:
        if forward and forward[-1][2] and n_words(forward[-1][0]) + n_words(item[0]) <= merge_max_words:
            prev = forward.pop()
            item = [prev[0] + " " + item[0], item[1], item[2] and n_words(prev[0]) + n_words(item[0]) <= short]
        forward.append(item)
    plan: list[list] = []  # ... or, when it is the last one or the next one is too long, the previous chunk
    for item in forward:
        if plan and item[2] and n_words(plan[-1][0]) + n_words(item[0]) <= merge_max_words:
            prev = plan.pop()
            item = [prev[0] + " " + item[0], item[1], False]
        plan.append(item)
    return [(c, g) for c, g, _ in plan] if any(n_words(c) for c, _, _ in plan) else []


def is_early_stop(audio_s: float, text: str) -> bool:
    return audio_s < MIN_S_PER_CHAR * len(text)


def _vowels(word: str) -> int:
    w = word.replace("İ", "i").replace("I", "ı").lower()
    return sum(ch in VOWELS for ch in w)


def frame_rms(wav: np.ndarray, sr: int, win_s: float = 0.02, hop_s: float = 0.01) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32)
    win, hop = max(1, int(sr * win_s)), max(1, int(sr * hop_s))
    if len(x) < win:
        return np.array([float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0])
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    return np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))


def speech_bounds(wav: np.ndarray, sr: int, rel_db: float = -30.0) -> tuple[float, float]:
    """(first, last) time in s where the 20 ms RMS is within rel_db of the take's 95th-percentile RMS."""
    rms = frame_rms(wav, sr)
    ref = float(np.percentile(rms, 95)) if len(rms) else 0.0
    if ref <= 1e-6:
        return 0.0, len(wav) / sr
    active = np.nonzero(rms > ref * 10 ** (rel_db / 20))[0]
    if not len(active):
        return 0.0, len(wav) / sr
    return active[0] * 0.01, min(len(wav) / sr, active[-1] * 0.01 + 0.02)


def onset_metrics(wav: np.ndarray, sr: int, word_times: list[tuple[str, float, float]], k: int = ONSET_WORDS) -> dict:
    """Is the start rushed? Syllable rate (vowels / active-speech seconds) from the speech onset to the end of word k,
    versus the rest of the take. Word ends come from the STT word timestamps; speech time is measured from the energy
    (frames above 12 % of the 90th-percentile RMS, the prosody_stats.py pause rule), so pauses do not count.
    onset_ratio > 1 means the opening is spoken faster than the rest."""
    onset, offset = speech_bounds(wav, sr)
    out = {"lead_silence_s": round(onset, 3), "tail_silence_s": round(len(wav) / sr - offset, 3)}
    ws = [(w, s, e) for w, s, e in word_times if _vowels(w)]
    if len(ws) < k + 2:
        return out
    rms = frame_rms(wav, sr)
    active = rms > np.percentile(rms, 90) * 0.12
    head_end = ws[k - 1][2]

    def speech_s(t0: float, t1: float) -> float:
        a, b = int(max(t0, 0) / 0.01), int(max(t1, 0) / 0.01)
        return float(np.sum(active[a:b])) * 0.01

    head_t, rest_t = speech_s(onset, head_end), speech_s(head_end, offset)
    head_v, rest_v = sum(_vowels(w) for w, _, _ in ws[:k]), sum(_vowels(w) for w, _, _ in ws[k:])
    if head_t < 0.1 or rest_t < 0.3:
        return out
    head_rate, rest_rate = head_v / head_t, rest_v / rest_t
    out.update({"onset_syl_s": round(head_rate, 2), "rest_syl_s": round(rest_rate, 2),
                "onset_ratio": round(head_rate / max(rest_rate, 1e-3), 3), "onset_words_end_s": round(head_end, 2)})
    return out


def prosody(wav: np.ndarray, sr: int, text: str) -> dict:
    """prosody_stats.stats() on an in-memory take (F0 range, pause ratio, syllables/s, ...)."""
    import soundfile as sf  # noqa: PLC0415
    from prosody_stats import stats  # noqa: PLC0415

    buf = io.BytesIO()
    sf.write(buf, np.asarray(wav, dtype=np.float32), sr, format="WAV")
    buf.seek(0)
    out = stats(buf, text) or {}
    if SCORING == "v2":
        out["f0_robust_st"] = robust_f0_range(np.asarray(wav, dtype=np.float32), sr)
    return out


def robust_f0_range(wav: np.ndarray, sr: int) -> float | None:
    """5-95 % F0 range (semitones around the median) with octave jumps and creak (|dev| >= 9 st) dropped."""
    import librosa  # noqa: PLC0415

    y = librosa.resample(wav, orig_sr=sr, target_sr=16000) if sr != 16000 else wav
    f0, voiced, _ = librosa.pyin(y, fmin=65, fmax=300, sr=16000, frame_length=1024, hop_length=160)
    f = f0[voiced & ~np.isnan(f0)]
    if len(f) < 20:
        return None
    st = 12 * np.log2(f / np.median(f))
    st = st[np.abs(st) < 9]
    return round(float(np.percentile(st, 95) - np.percentile(st, 5)), 2) if len(st) >= 20 else None


def duration_penalty(audio_s: float, n_chars: int) -> float:
    """0 inside GOOD_S_PER_CHAR (the upper bound gets 0.5 s of slack: a one-word chunk such as "bəli." is naturally
    ~0.13 s/char), else 10 x the distance in s/char, capped at 0.5."""
    n = max(1, n_chars)
    lo, hi = GOOD_S_PER_CHAR[0] * n, GOOD_S_PER_CHAR[1] * n + 0.5
    return min(0.5, 10.0 * max(0.0, lo - audio_s, audio_s - hi) / n)


def prosody_penalty(row: dict, scoring: str | None = None) -> float | None:
    """0 (native-like) .. 1 (far off); None when nothing could be measured."""
    if (scoring or SCORING) == "v2":
        return _prosody_penalty_v2(row)
    terms = []
    if row.get("pause_ratio") is not None:
        terms.append(min(1.0, abs(row["pause_ratio"] - TARGET_PAUSE) / 0.15))
    if row.get("syl_per_s") is not None:
        lo, hi = TARGET_SYL
        terms.append(min(1.0, max(0.0, lo - row["syl_per_s"], row["syl_per_s"] - hi) / 1.5))
    if row.get("f0_range_st") is not None:
        terms.append(min(1.0, max(0.0, MIN_F0_RANGE - row["f0_range_st"], row["f0_range_st"] - 22.0) / 6.0))
    if row.get("onset_ratio") is not None:
        terms.append(min(1.0, max(0.0, row["onset_ratio"] - 1.0) / 0.5))
    return round(sum(terms) / len(terms), 3) if terms else None


def _prosody_penalty_v2(row: dict) -> float | None:
    terms = []
    if row.get("pause_ratio") is not None:
        lo, hi = V2_PAUSE
        terms.append(min(1.0, max((lo - row["pause_ratio"]) / 0.10, (row["pause_ratio"] - hi) / 0.15, 0.0)))
    if row.get("syl_per_s") is not None:
        lo, hi = TARGET_SYL
        terms.append(min(1.0, max(0.0, lo - row["syl_per_s"], row["syl_per_s"] - hi) / 1.5))
    if row.get("f0_robust_st") is not None:
        lo, hi = V2_F0_ROBUST
        terms.append(min(1.0, max(0.0, (lo - row["f0_robust_st"]) / 2.0, (row["f0_robust_st"] - hi) / 4.0)))
    if row.get("onset_ratio") is not None:
        terms.append(min(1.0, max(0.0, row["onset_ratio"] - 1.0) / 0.5))
    return round(sum(terms) / len(terms), 3) if terms else None


def acceptable(row: dict, text: str, max_prosody: float = ACCEPT_PROSODY) -> bool:
    """early_accept rule: STT read the take back word-perfect, its duration is plausible and its prosody is close to
    native, so a further take could only win a prosody tie-break."""
    pp = row.get("prosody_penalty")
    return (not row.get("early_stop") and row.get("wer") == 0 and duration_penalty(row["audio_s"], len(text)) == 0
            and (pp is None or pp <= max_prosody))


def total_score(row: dict, text: str, scoring: str | None = None) -> float:
    n_words = max(1, len(words(text).split()))
    score = 1.0 * float(row["early_stop"]) + duration_penalty(row["audio_s"], len(text))
    if row.get("wer") is not None:
        score += min(1.0, row["wer"])
    if row.get("prosody_penalty") is not None:
        weight = 0.95 if (scoring or SCORING) == "v2" else 0.5
        score += row["prosody_penalty"] * weight / n_words  # < one word error by construction
    return round(score, 4)


class Scorer:
    """CT2 faster-whisper STT (CPU, or CUDA with device="cuda") + prosody/onset measurements for one take."""

    def __init__(self, stt_model: str | Path | None = None, *, compute_type: str = "float32", cpu_threads: int = 8,
                 use_prosody: bool = True, use_onset: bool = True, device: str = "cpu"):
        self.stt = None
        if stt_model:
            from faster_whisper import WhisperModel  # noqa: PLC0415

            self.stt = WhisperModel(str(stt_model), device=device, compute_type=compute_type, cpu_threads=cpu_threads)
        self.use_prosody, self.use_onset = use_prosody, use_onset

    def transcribe(self, wav: np.ndarray, sr: int, word_timestamps: bool = False) -> tuple[str, list]:
        import librosa  # noqa: PLC0415

        audio = np.asarray(wav, dtype=np.float32)
        if sr != STT_SR:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=STT_SR)
        segments, _ = self.stt.transcribe(audio, language="az", beam_size=5, word_timestamps=word_timestamps)
        segments = list(segments)
        hyp = " ".join(s.text.strip() for s in segments)
        times = [(w.word.strip(), float(w.start), float(w.end)) for s in segments for w in (s.words or [])]
        return hyp, times

    def score(self, wav: np.ndarray, sr: int, text: str, full: bool = True) -> dict:
        """full=False: only the cheap duration checks (used for early-stopped takes)."""
        import jiwer  # noqa: PLC0415

        t0 = time.time()
        audio_s = len(wav) / sr
        row = {"audio_s": round(audio_s, 3), "s_per_char": round(audio_s / max(len(text), 1), 4),
               "early_stop": is_early_stop(audio_s, text)}
        if full:
            if self.stt is not None:
                hyp, times = self.transcribe(wav, sr, word_timestamps=self.use_onset)
                ref = words(text)
                row.update({"hyp": hyp, "wer": round(jiwer.wer(ref, words(hyp)) if words(hyp) else 1.0, 3)})
                if self.use_onset:
                    row.update(onset_metrics(wav, sr, times))
            if self.use_prosody and audio_s >= 0.5:
                p = prosody(wav, sr, text)
                row.update({k: p[k] for k in ("f0_range_st", "f0_robust_st", "pause_ratio", "syl_per_s") if k in p})
            row["prosody_penalty"] = prosody_penalty(row)
        row["score"] = total_score(row, text)
        row["score_s"] = round(time.time() - t0, 2)
        return row


def synthesize(engine, text: str, *, language_id: str, best_of: int = 1, retries: int = 3, seed: int = 0,
               scorer: Scorer | None = None, gen_kwargs: dict | None = None, keep_wavs: bool = False,
               early_accept: float | None = None, log=None) -> tuple[np.ndarray, dict]:
    """Best-of-N synthesis of one chunk. Returns (wav, info): info["candidates"] has one row per take (seed, gen_s,
    early_stop, and for scored takes WER / prosody / onset / score), info["chosen"] is the index of the returned take.
    With keep_wavs the rows also carry the waveform ("wav"). early_accept = max prosody penalty of a word-perfect
    earlier take that stops the search (None = always make best_of complete takes; needs an STT scorer).
    A text without words ("...", "?!") is not sent to T3 (it babbles 1-3 s of nonsense): 0.3 s of silence comes back."""
    import torch  # noqa: PLC0415
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    best_of = max(1, int(best_of))
    gen_kwargs = gen_kwargs or {}
    sr = engine.sr
    if not words(text):
        wav = np.zeros(int(0.3 * sr), dtype=np.float32)
        take = {"seed": seed, "gen_s": 0.0, "audio_s": 0.3, "early_stop": False, "skipped": "no words"}
        if keep_wavs:
            take["wav"] = wav
        return wav, {"chosen": 0, "seed": seed, "attempts": 0, "early_accepted": False, "early_stops": 0, "gen_s": 0.0,
                     "score_s": 0.0, "candidates": [take]}
    scorer = scorer or (Scorer(None, use_onset=False) if best_of > 1 else None)
    takes: list[dict] = []
    futures: dict[int, object] = {}
    complete = 0
    accepted = None
    # Complete takes are scored on the CPU (STT) in a background thread while the GPU generates the next take.
    with ThreadPoolExecutor(max_workers=1) as pool_exec:
        for attempt in range(best_of + max(0, retries)):
            if early_accept is not None and best_of > 1 and attempt >= 2:
                # complete takes except the newest one: >= 2 complete takes get compared, and their STT has (nearly
                # always) finished while the newest take was generated, so this rarely stalls the GPU; deterministic
                accepted = next((i for i in sorted(futures)[:-1] if acceptable(futures[i].result(), text, early_accept)),
                                None)
                if accepted is not None:
                    if log:
                        log(f"  early accept: seed {takes[accepted]['seed']} is word-perfect with native-like prosody")
                    break
            torch.manual_seed(seed + attempt)
            t0 = time.time()
            wav = engine.generate(text, language_id=language_id, **gen_kwargs).squeeze(0).cpu().numpy().astype(np.float32)
            audio_s = len(wav) / sr
            take = {"seed": seed + attempt, "gen_s": round(time.time() - t0, 2), "audio_s": round(audio_s, 3),
                    "early_stop": is_early_stop(audio_s, text), "_wav": wav}
            takes.append(take)
            if log:
                log(f"  seed {take['seed']}: {audio_s:.2f}s audio in {take['gen_s']:.1f}s{' EARLY STOP' if take['early_stop'] else ''}")
            complete += not take["early_stop"]
            if best_of > 1 and not take["early_stop"]:
                futures[len(takes) - 1] = pool_exec.submit(scorer.score, wav, sr, text)
            if complete >= best_of:
                break
        rows = {i: f.result() for i, f in futures.items()}

    if best_of == 1:
        chosen = len(takes) - 1  # old behaviour: the first complete take, or the last attempt
    else:
        pool = sorted(rows) or list(range(len(takes)))  # every take stopped early: rank them all (most complete wins)
        for i, take in enumerate(takes):
            row = rows.get(i) or scorer.score(take["_wav"], sr, text, full=i in pool)
            take.update({k: v for k, v in row.items() if k not in ("audio_s", "early_stop")})
        chosen = min(pool, key=lambda i: (takes[i]["score"], i))
        if log:
            log("  " + ", ".join(f"seed {takes[i]['seed']}: score {takes[i]['score']:.3f} wer {takes[i].get('wer', '-')}"
                                 for i in pool) + f" -> seed {takes[chosen]['seed']}")
    wav = takes[chosen]["_wav"]
    for take in takes:
        w = take.pop("_wav")
        if keep_wavs:
            take["wav"] = w
    info = {"chosen": chosen, "seed": takes[chosen]["seed"], "attempts": len(takes), "early_accepted": accepted is not None,
            "early_stops": sum(t["early_stop"] for t in takes), "gen_s": round(sum(t["gen_s"] for t in takes), 2),
            "score_s": round(sum(t.get("score_s", 0.0) for t in takes), 2), "candidates": takes}
    return wav, info


def self_test() -> None:
    """Model-free checks (fake engine): seed order, best_of=1 == old retry rule, ranking, early-stop handling, the
    prosody cap, onset metrics and the cb_models lead-in / join helpers. Run: rerank.py --self-test"""
    import torch  # noqa: PLC0415
    from cb_models import add_lead_in, join_chunks  # noqa: PLC0415

    sr = 24000
    text = "salam, sizə necə kömək edə bilərəm?"

    class FakeEngine:  # take length per seed: early stop (0.2 s) for seeds in `early`, else 0.06 s/char
        def __init__(self, early):
            self.sr, self.early, self.seeds = sr, set(early), []

        def generate(self, text, language_id, **_):
            seed = torch.initial_seed()
            self.seeds.append(seed)
            n = int(sr * (0.2 if seed in self.early else 0.06 * len(text)))
            t = np.arange(n) / sr
            return torch.from_numpy((0.3 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)).unsqueeze(0)

    # best_of=1: first complete take, same seeds as the old loop (seed, seed+1, ...); all early -> last attempt
    eng = FakeEngine(early={5, 6})
    wav, info = synthesize(eng, text, language_id="az", best_of=1, retries=3, seed=5)
    assert eng.seeds == [5, 6, 7] and info["seed"] == 7 and info["attempts"] == 3 and info["early_stops"] == 2, info
    eng = FakeEngine(early={0, 1})
    wav, info = synthesize(eng, text, language_id="az", best_of=1, retries=1, seed=0)
    assert eng.seeds == [0, 1] and info["chosen"] == 1 and len(wav) == int(0.2 * sr)
    # best_of=3: collects 3 complete takes, early stops do not count, never chosen when a complete take exists
    eng = FakeEngine(early={1})
    wav, info = synthesize(eng, text, language_id="az", best_of=3, retries=3, seed=0)
    assert eng.seeds == [0, 1, 2, 3] and info["early_stops"] == 1 and info["seed"] != 1, info
    assert all("score" in c for c in info["candidates"])
    # retries bound the attempts: best_of 3 + retries 0 with one early stop -> 3 attempts, 2 complete takes ranked
    eng = FakeEngine(early={0})
    _, info = synthesize(eng, text, language_id="az", best_of=3, retries=0, seed=0)
    assert info["attempts"] == 3 and info["seed"] in (1, 2)
    # early_accept: stops once an EARLIER take (not the newest) is word-perfect with good prosody; deterministic
    class FakeScorer(Scorer):  # WER 0 for seeds in `perfect`; the seed is carried in the take's first sample
        def __init__(self, perfect):
            super().__init__(None, use_onset=False, use_prosody=False)
            self.perfect = set(perfect)

        def score(self, wav, sr_, text_, full=True):
            row = super().score(wav, sr_, text_, full)
            row["wer"] = 0.0 if round(float(wav[0]) * 1000) in self.perfect else 0.25
            row["score"] = total_score(row, text_)
            return row

    class SeedEngine(FakeEngine):
        def generate(self, text, language_id, **kw):
            wav = super().generate(text, language_id, **kw)
            wav[0, 0] = self.seeds[-1] / 1000
            return wav

    for perfect, early, want_attempts, want_seed in (({0}, set(), 2, 0), ({1}, set(), 3, 1), (set(), set(), 3, None),
                                                     ({0}, {1}, 3, 0), ({2}, set(), 3, 2)):
        eng = SeedEngine(early=early)
        _, info = synthesize(eng, text, language_id="az", best_of=3, retries=3, seed=0, scorer=FakeScorer(perfect),
                             early_accept=ACCEPT_PROSODY)
        assert info["attempts"] == want_attempts and (want_seed is None or info["seed"] == want_seed), (perfect, early, info)
        assert info["early_accepted"] == (want_attempts < 3 + len(early)), info
    _, info = synthesize(SeedEngine(early=set()), text, language_id="az", best_of=3, retries=3, seed=0, scorer=FakeScorer({0}))
    assert info["attempts"] == 3 and not info["early_accepted"]  # off by default
    eng = FakeEngine(early=set())
    wav, info = synthesize(eng, "...", language_id="az", best_of=3, retries=3, keep_wavs=True)
    assert eng.seeds == [] and info["attempts"] == 0 and len(wav) == int(0.3 * sr) and not wav.any()  # wordless: silence
    assert not acceptable({"early_stop": False, "audio_s": 0.06 * len(text), "wer": 0.0, "prosody_penalty": 0.5}, text)
    assert acceptable({"early_stop": False, "audio_s": 0.06 * len(text), "wer": 0.0, "prosody_penalty": 0.1}, text)
    # all early -> the most complete one wins
    nc = len(text)
    assert total_score({"early_stop": True, "audio_s": 0.01 * nc}, text) > total_score({"early_stop": False, "audio_s": 0.06 * nc}, text)
    # prosody can never outweigh one word error
    n = len(words(text).split())
    worse_wer = {"early_stop": False, "audio_s": 0.06 * nc, "wer": 1 / n, "prosody_penalty": 0.0}
    bad_prosody = {"early_stop": False, "audio_s": 0.06 * nc, "wer": 0.0, "prosody_penalty": 1.0}
    assert total_score(bad_prosody, text) < total_score(worse_wer, text)
    assert duration_penalty(0.06 * nc, nc) == 0 and duration_penalty(0.03 * nc, nc) > 0 and duration_penalty(0.12 * nc, nc) > 0
    assert duration_penalty(0.66, len("bəli.")) == 0  # a one-word chunk is not penalised for its natural length
    assert prosody_penalty({"pause_ratio": 0.2, "syl_per_s": 6.5, "f0_range_st": 14, "onset_ratio": 0.9}) == 0
    assert prosody_penalty({"onset_ratio": 1.5}) == 1.0 and prosody_penalty({}) is None
    # onset metrics on a synthetic take: 0.3 s silence, then voiced bursts
    y = np.zeros(int(3.0 * sr), dtype=np.float32)
    y[int(0.3 * sr):] = 0.3 * np.sin(2 * np.pi * 150 * np.arange(len(y) - int(0.3 * sr)) / sr)
    m = onset_metrics(y, sr, [("salam", 0.3, 0.8), ("sizə", 0.8, 1.2), ("necə", 1.2, 1.6), ("kömək", 1.6, 2.1), ("edə", 2.1, 2.5)])
    assert abs(m["lead_silence_s"] - 0.3) < 0.03 and m["onset_ratio"] > 0, m
    # plan_chunks (tts_say.sh): short / wordless sentences join a neighbour, balanced comma cuts, no empty plan
    texts = lambda plan: [c for c, _ in plan]  # noqa: E731
    assert texts(plan_chunks("Soyadınızın ilk hərfi nədir? Ə.")) == ["Soyadınızın ilk hərfi nədir? Ə."]
    assert plan_chunks("...") == [] and plan_chunks("   ") == [] and plan_chunks("") == []
    assert texts(plan_chunks("Salam. ... Necəsiniz?")) == ["Salam. ... Necəsiniz?"]
    assert plan_chunks("Bəli — sizi eşidirəm.") == [("Bəli, sizi eşidirəm.", 0.3)]
    assert texts(plan_chunks("Hə, tapdım. Sizin sifarişiniz artıq yoldadır.")) == ["Hə, tapdım. Sizin sifarişiniz artıq yoldadır."]
    long_ = ("Hörmətli müştəri, sizin kredit kartınız üzrə minimal ödəniş məbləği, son ödəniş tarixi və faiz dərəcəsi "
             "barədə, məlumat verirəm, gözləyin. Sağ olun.")
    plan = plan_chunks(long_)
    assert [g for _, g in plan] == [0.15, 0.3] and all(len(words(c).split()) <= MERGE_MAX_WORDS for c, _ in plan), plan
    assert plan[-1][0].endswith("gözləyin. Sağ olun.")  # the trailing 2-word sentence joined the previous chunk
    assert words(" ".join(texts(plan))) == words(long_)
    fruit = "alma armud heyva gilas nar"  # clauses of 5, 5, 4, 2 words: a greedy cut leaves 14 + 2, balanced is 10 + 6
    plan = plan_chunks(f"{fruit}, {fruit}, alma armud heyva gilas, alma armud.")
    assert [len(words(c).split()) for c, _ in plan] == [10, 6], plan
    plan = plan_chunks("Balansınız 250.50 AZN, son ödəniş 12345 nömrəli hesaba, 25.10.2026 tarixinədək edilməlidir.")
    assert len(plan) >= 2 and all(len(words(c).split()) <= MAX_CHUNK_WORDS for c, _ in plan), plan  # 11 raw words
    bank = "Kartınızın son dörd rəqəmini, doğum tarixinizi və qeydiyyatda olan mobil nömrənizi zəhmət olmasa deyin."  # 14
    assert texts(plan_chunks(f"Bəli. {bank} Sağ olun.")) == [f"Bəli. {bank}", "Sağ olun."]  # 15 merges, 16 does not
    # lead-in / fade / join
    x = np.ones(sr, dtype=np.float32)
    z = add_lead_in(x, sr, 150, 15)
    assert len(z) == int(0.15 * sr) + sr and z[: int(0.15 * sr)].max() == 0 and z[int(0.15 * sr)] == 0 and z[-1] == 0
    assert z[int(0.15 * sr) + int(0.015 * sr) + 10] == 1.0
    assert np.array_equal(add_lead_in(x, sr, 0, 0), x)
    j = join_chunks([x, x, x], sr, [0.3, 0.15, 0.3], lead_ms=180, fade_ms=15)
    assert len(j) == int(0.18 * sr) + 3 * sr + int(0.3 * sr) + int(0.15 * sr)
    # cb_models inference fixes: one analyzer hook per layer however many takes; relaxed vs upstream repetition guard
    from cb_models import fix_alignment_hook_leak, set_repetition_guard  # noqa: PLC0415
    from chatterbox.models.t3.inference.alignment_stream_analyzer import LLAMA_ALIGNED_HEADS, AlignmentStreamAnalyzer  # noqa: PLC0415

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = torch.nn.Identity()

    class Tfmr(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Layer() for _ in range(16)])

    tfmr = Tfmr()
    fix_alignment_hook_leak()
    for _ in range(5):
        AlignmentStreamAnalyzer(tfmr, None, text_tokens_slice=(2, 12), eos_idx=99)
    assert all(len(tfmr.layers[li].self_attn._forward_hooks) == 1 for li, _ in LLAMA_ALIGNED_HEADS)

    def forced_eos_at(mode: str, tokens: list[int]) -> int | None:
        set_repetition_guard(mode)
        a = AlignmentStreamAnalyzer(tfmr, None, text_tokens_slice=(2, 12), eos_idx=99)
        a.last_aligned_attns = [torch.zeros(15, 15)] * 3
        for t, tok in enumerate(tokens):
            if t:
                attn = torch.zeros(1, 15 + t)
                attn[0, 2] = 1.0  # alignment stays at the first text token: text not complete
                a.last_aligned_attns = [attn] * 3
            logits = a.step(torch.zeros(1, 100), next_token=None if t == 0 else torch.tensor([[tokens[t - 1]]]))
            if logits[0, 99] > 0:
                return t
        return None

    def short_text_eos_at(step, tokens: list[int]) -> int | None:
        """A 4-token text ("." -> [START] [az] . [STOP]) aligned on its last token from step 1 on: complete."""
        a = AlignmentStreamAnalyzer(tfmr, None, text_tokens_slice=(2, 6), eos_idx=99)
        a.last_aligned_attns = [torch.zeros(15, 15)] * 3
        for t, tok in enumerate(tokens):
            if t:
                attn = torch.zeros(1, 15 + t)
                attn[0, 2 + min(t, 3)] = 1.0
                a.last_aligned_attns = [attn] * 3
            logits = step(a, torch.zeros(1, 100), next_token=None if t == 0 else torch.tensor([[tokens[t - 1]]]))
            if logits[0, 99] > 0:
                return t
        return None

    try:
        silence_then_speech = [7, 5, 5, 5, 1, 2, 3, 4, 6, 8, 9, 10]
        assert forced_eos_at("upstream", silence_then_speech) == 3  # the 2x rule kills a take starting with a pause
        assert forced_eos_at("relaxed", silence_then_speech) is None
        assert forced_eos_at("relaxed", [7] + [5] * 30) == 26  # a stuck loop still ends after max_run (25) tokens
        # texts of <= 5 tokens: stock chatterbox crashes once the text is complete; both guards finish the step instead
        distinct = list(range(10, 22))
        try:
            short_text_eos_at(AlignmentStreamAnalyzer._azcall_upstream_step, distinct)
            raise AssertionError("stock analyzer no longer crashes on short texts: re-check _short_text_safe")
        except IndexError:
            pass
        for mode, rep_eos in (("upstream", 3), ("relaxed", 4)):
            set_repetition_guard(mode)
            assert short_text_eos_at(AlignmentStreamAnalyzer.step, distinct) == 7, mode  # long tail: 5 frames on one token
            assert short_text_eos_at(AlignmentStreamAnalyzer.step, [7, 5, 5, 5, 5, 5, 5, 5]) == rep_eos, mode
    finally:
        set_repetition_guard("upstream")
    print("rerank self-test OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true", help="model-free unit checks")
    parser.add_argument("--wavs", help="folder of NN.wav takes")
    parser.add_argument("--results", help="synth_local.py results.jsonl (text per index); else --texts")
    parser.add_argument("--texts", help="one text per line, line i = NN.wav")
    parser.add_argument("--stt-model")
    parser.add_argument("--compute-type", default="float32")
    parser.add_argument("--no-prosody", action="store_true")
    parser.add_argument("--out", help="write one JSON row per wav here")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.wavs:
        parser.error("--wavs is required")
    import soundfile as sf  # noqa: PLC0415

    texts: dict[str, str] = {}
    if args.results:
        for line in open(args.results, encoding="utf-8"):
            r = json.loads(line)
            if "index" in r and "text" in r:
                texts[f"{r['index']:02d}"] = r["text"]
    elif args.texts:
        for i, line in enumerate(l for l in Path(args.texts).read_text(encoding="utf-8").splitlines() if l.strip()):
            texts[f"{i:02d}"] = normalize(line)
    scorer = Scorer(args.stt_model, compute_type=args.compute_type, use_prosody=not args.no_prosody)
    rows = []
    for path in sorted(Path(args.wavs).glob("*.wav")):
        if path.stem not in texts:
            continue
        wav, sr = sf.read(path, dtype="float32")
        row = {"wav": str(path), "text": texts[path.stem], **scorer.score(wav, sr, texts[path.stem])}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    if args.out:
        Path(args.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    keys = ["wer", "score", "lead_silence_s", "tail_silence_s", "onset_syl_s", "rest_syl_s", "onset_ratio",
            "f0_range_st", "pause_ratio", "syl_per_s"]
    summary = {k: round(float(np.mean([r[k] for r in rows if r.get(k) is not None])), 3)
               for k in keys if any(r.get(k) is not None for r in rows)}
    print(json.dumps({"n": len(rows), "mean": summary}))


if __name__ == "__main__":
    main()
