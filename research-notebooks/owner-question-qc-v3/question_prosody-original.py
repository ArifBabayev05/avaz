"""Question-contour diagnostics, kept outside the production scoring path until calibrated.

Pitch shape is a proxy, not an Azerbaijani pronunciation or human-naturalness score.
Use explicit benchmark labels for evaluation; classify() is deliberately conservative
about statements, tags, alternative questions and embedded questions.
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np

VERSION = "question-contour-v3"
WH = {"kim", "kimin", "kimə", "kimi", "kimdə", "kimdən", "nə", "nəyi", "nəyin", "nəyə",
      "nədən", "nədə", "hara", "harada", "haraya", "haradan", "niyə", "nədən", "necə",
      "hansı", "hansıdır", "hansılardır", "hansını", "neçə", "neçəyə", "neçədə", "neçənci",
      "nədir", "nədi", "nədirlər", "kimdir", "kimdi", "haradadır", "hardadır", "harda", "hardan"}


def az_lower(text: str) -> str:
    return unicodedata.normalize("NFC", text).replace("İ", "i").replace("I", "ı").lower()


def classify(text: str) -> dict:
    s = az_lower(text).strip()
    tokens = re.findall(r"[^\W\d_]+", s, re.UNICODE)
    wh = [i for i, t in enumerate(tokens) if t in WH]
    if not s.endswith("?"):
        kind = "UNKNOWN" if "?" in s else "DECL"
    elif len(re.findall(r"(?<!\d)[.!?]+(?!\d)", s)) > 1:
        kind = "UNKNOWN"  # don't apply the last sentence's contour to a whole dialogue
    elif re.search(r"(?:elə deyil|deyilmi|düzdür|hə),?\s*\?$", s):
        kind = "Q_TAG"
    elif re.search(r"\b(?:yoxsa|ya da)\b", s):
        kind = "Q_ALT"
    elif wh and re.search(r"(?:gələcəyini|olduğunu|edəcəyini|edəcəyinizi|olacağını)\b", s):
        kind = "UNKNOWN"  # an embedded wh-clause is not necessarily the asked question
    elif wh:
        kind = "Q_WH"
    else:
        kind = "Q_YN"  # echo vs yes/no needs discourse context, never guess it from '?'
    return {"kind": kind, "wh_word_indices": wh, "context_required": kind in {"Q_TAG", "Q_ALT", "UNKNOWN"}}


def unwrap_octaves(f0: np.ndarray) -> tuple[np.ndarray, int]:
    """Correct isolated octave tracking errors without folding real large pitch movements.

    A sustained new register is retained. Only a point that jumps roughly an octave
    from BOTH neighbours, which agree with each other, is corrected.
    """
    st = 12 * np.log2(np.asarray(f0, dtype=float))
    fixed, count = st.copy(), 0
    for i in range(1, len(st) - 1):
        if not np.isfinite(st[i-1:i+2]).all() or abs(st[i-1] - st[i+1]) > 3:
            continue
        centre = (st[i-1] + st[i+1]) / 2
        delta = st[i] - centre
        if 9 < abs(delta) < 15:
            fixed[i] -= 12 * np.sign(delta)
            count += 1
    return fixed, count


def contour_from_f0(f0, times, *, kind: str, word_times=None, text: str = "") -> dict:
    """Use actual voiced timestamps, never interpolate pitch through silence.

    Final windows end at the last voiced frame, rather than the WAV boundary, so
    the product's inserted lead/trailing silence cannot change the contour score.
    """
    f0, times = np.asarray(f0, float), np.asarray(times, float)
    if f0.shape != times.shape:
        raise ValueError("pitch and timestamp shapes differ")
    good = np.isfinite(f0) & (f0 > 0) & np.isfinite(times)
    row = {"metric_version": VERSION, "question_type": kind, "voiced_frames": int(good.sum()),
           "reliable": False, "contour_penalty": None}
    if good.sum() < 12:
        return {**row, "unavailable": "insufficient_voiced_pitch"}
    ts, hz = times[good], f0[good]
    if np.any(np.diff(ts) <= 0):
        raise ValueError("pitch timestamps must increase")
    st, corrected = unwrap_octaves(hz)
    st -= np.median(st)
    final = ts >= ts[-1] - .5
    # Sparse final voicing cannot reliably distinguish a fall from a rise.
    if final.sum() < 8 or np.ptp(ts[final]) < .12:
        return {**row, "unavailable": "insufficient_final_voicing"}
    final_t, final_st = ts[final], st[final]
    n = max(3, len(final_st) // 3)
    terminal_delta = float(np.median(final_st[-n:]) - np.median(final_st[:n]))
    slope = float(np.polyfit(final_t - final_t[0], final_st, 1)[0])
    final_level = float(np.median(final_st))
    row.update(reliable=True, octave_corrections=corrected,
               f0_median_hz=round(float(np.median(hz)), 2),
               f0_range_st=round(float(np.percentile(st, 95) - np.percentile(st, 5)), 3),
               final_delta_st=round(terminal_delta, 3), final_slope_st_s=round(slope, 3),
               final_level_st=round(final_level, 3), voiced_span_s=round(float(ts[-1]-ts[0]), 3))
    # These are hypotheses to calibrate against real speech / blind ratings.
    # Different question classes deliberately do not share a final-rise rule.
    if kind == "Q_YN":
        row["contour_penalty"] = round(float(np.clip(max(0., -terminal_delta - .5) / 4., 0., 1.)), 4)
    elif kind in {"Q_WH", "DECL"}:
        row["contour_penalty"] = round(float(np.clip(max(0., terminal_delta - .5) / 4., 0., 1.)), 4)
    if kind == "Q_WH" and word_times:
        # ASR word boundaries only locate a word; an ASR transcript is not gold.
        spans = [(a, b) for word, a, b in word_times if az_lower(word).strip(" ,.!?") in WH]
        peaks = [float(np.percentile(st[(ts >= a) & (ts <= b)], 90))
                 for a, b in spans if np.sum((ts >= a) & (ts <= b)) >= 3]
        row["wh_peak_st"] = round(max(peaks), 3) if peaks else None
    abrupt = (np.diff(ts) <= .08) & (np.abs(np.diff(st)) >= 8) & (ts[1:] >= ts[-1]-.5)
    if abrupt.any():
        row.update(reliable=False, contour_penalty=None, unavailable="ambiguous_terminal_octave_jump")
    return row


def analyze_audio(wav, sr: int, *, text: str, kind: str | None = None, word_times=None,
                  noise_floor_rms: float | None = None) -> dict:
    import librosa
    import parselmouth

    y = np.asarray(wav, np.float32)
    if y.ndim != 1 or sr <= 0 or not len(y) or not np.isfinite(y).all():
        raise ValueError("expected finite nonempty mono audio and a positive sample rate")
    kind = kind or classify(text)["kind"]
    peak = float(np.max(np.abs(y)))
    # Clipping and quietness are objective diagnostics; hiss is not inferred just
    # from high-frequency energy, which could be a legitimate Azerbaijani fricative.
    row = {"duration_s": round(len(y)/sr, 4), "peak_dbfs": round(20*np.log10(max(peak, 1e-12)), 3),
           "clipped_fraction": round(float(np.mean(np.abs(y) >= .999)), 7)}
    if len(y)/sr < .3:
        return {**row, "metric_version": VERSION, "question_type": kind, "reliable": False,
                "contour_penalty": None, "unavailable": "audio_too_short"}
    if sr != 16000:
        y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    f0, voiced, _ = librosa.pyin(y, sr=16000, fmin=60, fmax=500, frame_length=1024, hop_length=160)
    pitch = np.where(voiced, f0, np.nan)
    times = librosa.frames_to_time(np.arange(len(pitch)), sr=16000, hop_length=160)
    energy_sensitive = False
    if noise_floor_rms is not None:
        if not np.isfinite(noise_floor_rms) or noise_floor_rms < 0:
            raise ValueError("noise floor must be finite and nonnegative")
        # Optional reference-only diagnostic: a quiet tonal room must not become
        # a voiced phrase ending. Never modify the WAV or the production score.
        energy = librosa.feature.rms(y=y, frame_length=1024, hop_length=160, center=True)[0]
        if energy.shape != pitch.shape:
            raise ValueError("pitch/energy frame grid differs")
        raw_pitch = pitch.copy()
        row["noise_floor_rms"] = float(noise_floor_rms)
        row["background_pitch_frames_removed"] = int(np.sum(np.isfinite(pitch) & (energy < noise_floor_rms*2.2)))
        pitch[energy < noise_floor_rms*2.2] = np.nan
        # Withhold the contour if a small threshold change chooses a different
        # final syllable or substantially different terminal movement.
        variants = []
        for factor in (1.8, 2.2, 2.8):
            alternate = np.where(energy >= noise_floor_rms*factor, raw_pitch, np.nan)
            trace = contour_from_f0(alternate, times, kind=kind, word_times=word_times, text=text)
            indices = np.flatnonzero(np.isfinite(alternate))
            variants.append((trace, float(times[indices[-1]]) if len(indices) else None))
        endings = [end for _, end in variants if end is not None]
        deltas = [trace["final_delta_st"] for trace, _ in variants if trace.get("reliable")]
        energy_sensitive = (len(endings) != 3 or len(deltas) != 3 or
                            max(endings)-min(endings) > .12 or max(deltas)-min(deltas) > 2)
        row["noise_gate_terminal_times_s"] = endings
        row["noise_gate_terminal_deltas_st"] = deltas
    row.update(contour_from_f0(pitch, times, kind=kind, word_times=word_times, text=text))
    if noise_floor_rms is not None:
        row["metric_version"] = VERSION+"-reference-energy-v1"
    # Archived Avaz audio exposes pYIN octave errors at phrase ends. Cross-check
    # against independent Praat autocorrelation before trusting a contour score.
    # Disagreement is uncertainty, not evidence that the model has bad intonation.
    check = parselmouth.Sound(y.astype(float), sampling_frequency=16000).to_pitch_ac(
        time_step=.01, pitch_floor=60, pitch_ceiling=500)
    hz = check.selected_array["frequency"]
    strength = check.selected_array["strength"]
    xt = check.xs()
    idx = np.searchsorted(xt, times)
    idx = np.clip(idx, 0, len(xt)-1)
    prev = np.maximum(idx-1, 0)
    idx = np.where(np.abs(xt[prev]-times) < np.abs(xt[idx]-times), prev, idx)
    both = np.isfinite(pitch) & (hz[idx] > 0) & (strength[idx] >= .6) & (np.abs(xt[idx]-times) <= .015)
    voiced_times = times[np.isfinite(pitch)]
    final = both & (times >= (voiced_times[-1]-.5 if len(voiced_times) else float("inf")))
    disagreement = np.abs(12*np.log2(pitch[final]/hz[idx][final]))
    agreement = float(np.mean(disagreement <= 2)) if len(disagreement) else 0.
    row["final_pitch_agreement"] = round(agreement, 4)
    row["final_crosschecked_frames"] = int(final.sum())
    terminal_indices = np.flatnonzero(np.isfinite(pitch) & (times >= (voiced_times[-1]-.5
                                                                 if len(voiced_times) else float("inf"))))
    n = max(3, len(terminal_indices)//3)
    edge_agreement = []
    for edge in (terminal_indices[:n], terminal_indices[-n:]):
        matched = both[edge]
        errors = np.full(len(edge), np.inf)
        errors[matched] = np.abs(12*np.log2(pitch[edge][matched]/hz[idx][edge][matched]))
        edge_agreement.append(float(np.mean(errors <= 2)) if len(errors) else 0.)
    row["terminal_edge_agreement"] = [round(x, 4) for x in edge_agreement]
    if final.sum() < 8 or agreement < .75 or min(edge_agreement) < .75:
        row.update(reliable=False, contour_penalty=None, unavailable="pitch_tracker_disagreement")
    if energy_sensitive:
        row.update(reliable=False, contour_penalty=None, unavailable="terminal_sensitive_to_background_threshold")
    return row


def choose_candidate(rows: list[dict], *, contour_weight: float = .35) -> int:
    """Offline experimental selector; never trade a word error for a contour score.

    Require ASR measurements and a complete take. Compare contour only within the
    best available WER, then constrain duration/pace relative to the existing pick.
    No target speaking-rate shift like the rejected DPO experiment.
    """
    if not rows:
        raise ValueError("no candidates")
    valid = [i for i, r in enumerate(rows) if not r.get("early_stop") and r.get("wer") is not None
             and np.isfinite(r["wer"]) and r.get("clipped_fraction", 0) < .001]
    if not valid:
        raise ValueError("no measured complete candidate")
    wer = min(rows[i]["wer"] for i in valid)
    valid = [i for i in valid if abs(rows[i]["wer"]-wer) < 1e-6]
    base = min(valid, key=lambda i: (rows[i].get("score", 0), i))
    ref = rows[base]
    def eligible(i):
        r = rows[i]
        return (r.get("reliable") and r.get("contour_penalty") is not None
                and .85 <= r["audio_s"] / max(ref["audio_s"], .001) <= 1.15
                and (r.get("syl_per_s") is None or ref.get("syl_per_s") is None
                     or abs(r["syl_per_s"]-ref["syl_per_s"]) <= .6)
                and (r.get("pause_ratio") is None or ref.get("pause_ratio") is None
                     or abs(r["pause_ratio"]-ref["pause_ratio"]) <= .06))
    candidates = [i for i in valid if eligible(i)]
    if not eligible(base):
        return base  # missing data must never look like a perfect contour
    if not 0 <= contour_weight <= 1:
        raise ValueError("contour weight must be in [0, 1]")
    return min(candidates, key=lambda i: ((1-contour_weight)*(rows[i].get("prosody_penalty") or 0)
                                         + contour_weight*rows[i]["contour_penalty"], i))
