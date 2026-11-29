"""Generate and score N T3 candidates per sentence for DPO (preference optimisation) of the Chatterbox [az] fine-tune.

For every sentence x seed the script runs the T3 sampler itself - the same steps as ChatterboxMultilingualTTS.generate()
(chatterbox/mtl_tts.py:274-316) minus the watermark - so that the exact speech-token sequence that produced each wav is kept:
that sequence is the DPO training target (dpo_t3.py). S3Gen turns the tokens into a 24 kHz wav, which is scored with
  * STT-proxy WER (faster-whisper CT2 soup, same normalisation as synth_local.py),
  * prosody from prosody_stats.stats (F0 range in semitones, pause ratio) and syllables/s = vowels / speech seconds,
  * the early-stop rule of synth_local.py (less than MIN_S_PER_CHAR = 0.042 s of audio per character),
  * optional MOS: DNSMOS OVRL from the installed `speechmos` package (Microsoft's; UTMOS22 is not installed, so it is skipped).
Reward (all weights are flags):
  r = -w_wer*WER - w_syl*min(|syl_s - target_syl|, syl_dev_cap) - w_f0*max(0, f0_range_st - f0_cap) - w_early*early_stop + w_mos*MOS
(syl_dev_cap = 6 bounds the pace term for degenerate clips - a 0.2 s early stop has a nonsense rate of >100 syl/s - so that
the early-stop term, not the pace term, decides those; clips in the 0.2-12 syl/s range are unaffected.)
Per (reference, sentence): chosen = argmax r, rejected = argmin r; the pair is kept when r_chosen - r_rejected >= --min-margin.
Outputs under --out: conds/<ref>.pt (the T3 conditioning exactly as used), cands/<ref>/<sid>_<seed>.wav + .pt (tokens),
candidates.jsonl (one row per candidate), pairs.jsonl (one row per kept pair, paths relative to --out), summary.json.
Re-running with the same --out resumes (candidates already in candidates.jsonl are skipped); rewards are recomputed from the
stored metrics with the current weights and the pairs rebuilt. --pairs-only does just that without loading any model.
Repetition guard (--repetition-guard, default relaxed; cb_models.set_repetition_guard): chatterbox 0.1.7 forces EOS whenever a
speech token repeats twice (60-65 % raw early stops on v4, the survivors biased to rushed, pause-less takes). Those forced
stops are a sampler artefact, not something the model chose, so DPO pairs must come from the relaxed guard (EOS forced only
after the text is read, or after a 25-token stuck run). A resume refuses an --out whose candidates were made with another
guard (rows without the field are the old upstream ones).
Token/wav correspondence: every candidate records tokens_exact = the S3Gen input equals the saved speech tokens minus the
final EOS; a candidate where they differ (an invalid id mid-sequence) is never used in a pair. The text is prepared with
the punc_norm engine.generate() uses (cb_models.fix_punc_norm_case: a first letter ı stays ı only with
AZCALL_CB_FIX_DOTLESS_I=1, recorded as fix_dotless_i) and the attention-hook leak fix comes from cb_models.load_engine.
Usage: gen_candidates.py --ckpt work/tts-eval/ckpt-az-t3-v2-best --out work/tts-eval/dpo-cands [--sentences FILE ...] [--limit K]
         [--ref arif=work/tts-data/chatterbox-v1/refs/arif.wav] [--n 6] [--language-token az] [--exaggeration 0.3 --cfg-weight 0.5]
         [--temperature 0.8] [--repetition-guard relaxed|upstream] [--device auto] [--stt-model DIR] [--min-margin 0.15]
         [--no-mos] [--pairs-only]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TQDM_DISABLE", "1")  # T3.inference() wraps every sampling step in a tqdm bar

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from az_tts_text import normalize  # noqa: E402
from cb_models import (REPETITION_GUARDS, TOKENIZER_FILE, fix_alignment_hook_leak, load_engine, pick_device,  # noqa: E402
                       punc_norm_fixed, resolve_model_dir, set_repetition_guard, tokenizer_json)
from prosody_stats import VOWELS, stats  # noqa: E402
from synth_local import MIN_S_PER_CHAR, words  # noqa: E402

DEFAULT_SENTENCES = [HERE / "test_sentences.txt", HERE / "dialogue_sentences.txt"]
DEFAULT_REF = REPO / "work/tts-data/chatterbox-v1/refs/arif.wav"
DEFAULT_STT = REPO / "work/azure-mirror/models/azcall-asr-soup-v124-ct2-float16"
MOS_SR = 16000


def sample_tokens(engine, text: str, language_id: str, g: argparse.Namespace):
    """ChatterboxMultilingualTTS.generate() up to and including the T3 sampler (mtl_tts.py:274-305), returning the raw
    T3 output: the sampled speech tokens (EOS 6562 included when the model emitted it) and the text tokens as fed
    (SOT + [lang] + graphemes + EOT). The repetition guard is whatever cb_models.set_repetition_guard installed. Stale
    alignment-analyzer hooks: T3.inference() builds a new analyzer per call, which adds three attention forward hooks and
    never removes them; cb_models.fix_alignment_hook_leak (installed by load_engine, re-asserted here for an engine loaded
    elsewhere) clears each layer's old hook when the next analyzer is built - the same hooks this script used to clear
    before every call, so the decoding is unchanged."""
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from chatterbox import mtl_tts  # noqa: PLC0415
    from chatterbox.models.t3.modules.cond_enc import T3Cond  # noqa: PLC0415

    cond = engine.conds.t3
    if float(g.exaggeration) != float(cond.emotion_adv[0, 0, 0].item()):  # mtl_tts.py:275-281
        engine.conds.t3 = T3Cond(speaker_emb=cond.speaker_emb, cond_prompt_speech_tokens=cond.cond_prompt_speech_tokens,
                                 emotion_adv=g.exaggeration * torch.ones(1, 1, 1)).to(device=engine.device)
    text = mtl_tts.punc_norm(text)  # mtl_tts.py:284, looked up like generate() does: cb_models' first-letter fix when on
    text_tokens = engine.tokenizer.text_to_tokens(text, language_id=language_id.lower()).to(engine.device)
    text_tokens = torch.cat([text_tokens, text_tokens], dim=0)  # two rows: conditional + CFG-unconditional
    hp = engine.t3.hp
    text_tokens = F.pad(text_tokens, (1, 0), value=hp.start_text_token)
    text_tokens = F.pad(text_tokens, (0, 1), value=hp.stop_text_token)
    fix_alignment_hook_leak()
    with torch.inference_mode():
        raw = engine.t3.inference(t3_cond=engine.conds.t3, text_tokens=text_tokens, max_new_tokens=g.max_new_tokens,
                                  temperature=g.temperature, cfg_weight=g.cfg_weight, repetition_penalty=g.repetition_penalty,
                                  min_p=g.min_p, top_p=g.top_p)
    return raw[0].detach().cpu().long(), text_tokens[0].detach().cpu().long()


def vocoder_tokens(raw_tokens):
    """What generate() hands S3Gen (mtl_tts.py:308-311): SOS/EOS stripped, plus any other special id dropped (it would
    index past S3Gen's embedding table)."""
    from chatterbox.models.s3tokenizer import SPEECH_VOCAB_SIZE, drop_invalid_tokens  # noqa: PLC0415

    tokens = drop_invalid_tokens(raw_tokens)
    return tokens[tokens < SPEECH_VOCAB_SIZE]


def tokens_exact(raw_tokens, stop_token: int) -> bool:
    """True when the vocoder gets exactly the saved speech tokens minus a final EOS - the sequence DPO scores
    (dpo_t3.speech_block) is then the one that made the wav."""
    import torch  # noqa: PLC0415

    target = raw_tokens[:-1] if raw_tokens.numel() and int(raw_tokens[-1]) == stop_token else raw_tokens
    return bool(torch.equal(vocoder_tokens(raw_tokens).cpu().long(), target.cpu().long()))


def tokens_to_wav(engine, raw_tokens) -> np.ndarray:
    """The rest of generate() (mtl_tts.py:308-315): strip SOS/EOS, vocode with S3Gen using the reference's ref_dict."""
    import torch  # noqa: PLC0415

    with torch.inference_mode():
        tokens = vocoder_tokens(raw_tokens.to(engine.device))
        if tokens.numel() == 0:
            return np.zeros(0, dtype=np.float32)
        wav, _ = engine.s3gen.inference(speech_tokens=tokens, ref_dict=engine.conds.gen)
    return wav.squeeze(0).detach().cpu().numpy().astype(np.float32)


def load_mos():
    """DNSMOS OVRL (offline ONNX) from the installed speechmos package, or None with the reason."""
    try:
        from speechmos import dnsmos  # noqa: PLC0415
    except ImportError as e:  # pragma: no cover
        return None, f"MOS skipped: {e}"
    import librosa  # noqa: PLC0415

    def score(wav: np.ndarray, sr: int):
        if len(wav) < 0.5 * sr:
            return None
        x = librosa.resample(wav, orig_sr=sr, target_sr=MOS_SR) if sr != MOS_SR else wav
        x = np.clip(x, -1.0, 1.0).astype(np.float32)[: 8 * MOS_SR]
        return float(dnsmos.run(x, sr=MOS_SR)["ovrl_mos"])

    return score, "MOS = DNSMOS OVRL (speechmos); UTMOS22 is not installed, skipped"


def score_candidate(wav_path: Path, wav: np.ndarray, sr: int, text: str, stt, mos_fn) -> dict:
    audio_s = len(wav) / sr
    row = {"audio_s": round(audio_s, 3), "early_stop": bool(audio_s < MIN_S_PER_CHAR * len(text))}
    if stt is not None:
        import jiwer  # noqa: PLC0415

        hyp = " ".join(s.text for s in stt.transcribe(str(wav_path), language="az", beam_size=5)[0]) if audio_s > 0 else ""
        row.update({"hyp": hyp.strip(), "wer": round(float(jiwer.wer(words(text), words(hyp))) if words(hyp) else 1.0, 4)})
    pros = stats(str(wav_path), text) if audio_s >= 0.5 else None
    vowels = sum(ch in VOWELS for ch in text.lower())
    if pros:
        row.update({"f0_median_hz": pros["f0_median_hz"], "f0_range_st": pros["f0_range_st"], "pause_ratio": pros["pause_ratio"],
                    "rms_dyn_db": pros["rms_dyn_db"], "syl_s": pros["syl_per_s"]})
    else:  # too short / unvoiced for pyin: rate from the raw duration, no F0 term
        row.update({"f0_range_st": None, "pause_ratio": None, "syl_s": round(vowels / max(audio_s, 0.1), 2)})
    if mos_fn is not None:
        mos = mos_fn(wav, sr) if len(wav) else None  # None for clips shorter than 0.5 s
        row["mos"] = round(mos, 3) if mos is not None else None
    return row


def reward(row: dict, a: argparse.Namespace) -> float:
    r = -a.w_wer * row.get("wer", 1.0)
    r -= a.w_syl * min(abs(row["syl_s"] - a.target_syl), a.syl_dev_cap)
    if row.get("f0_range_st") is not None:
        r -= a.w_f0 * max(0.0, row["f0_range_st"] - a.f0_cap)
    r -= a.w_early * float(row["early_stop"])
    if a.w_mos and row.get("mos") is not None:
        r += a.w_mos * row["mos"]
    return round(r, 4)


PAIR_FIELDS = ("seed", "tokens", "wav", "reward", "wer", "syl_s", "f0_range_st", "pause_ratio", "early_stop", "mos", "n_tokens", "has_eos", "audio_s")
UPSTREAM = "upstream"  # the guard of candidates.jsonl rows written before the field existed


def row_guard(row: dict) -> str:
    return row.get("repetition_guard", UPSTREAM)


def build_pairs(rows: list[dict], min_margin: float) -> tuple[list[dict], int]:
    """Per (ref, sentence): chosen = max reward, rejected = min reward among the candidates whose wav was made from exactly
    the saved tokens (tokens_exact; rows written before the field existed count as exact)."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("tokens_exact", True):
            groups[(r["ref"], r["sid"])].append(r)
    pairs = []
    for (ref, sid), cands in sorted(groups.items()):
        if len(cands) < 2:
            continue
        chosen, rejected = max(cands, key=lambda r: r["reward"]), min(cands, key=lambda r: r["reward"])
        margin = round(chosen["reward"] - rejected["reward"], 4)
        if margin >= min_margin:
            pairs.append({"sid": sid, "ref": ref, "text": chosen["text"], "cond": chosen["cond"], "margin": margin,
                          "chosen": {k: chosen.get(k) for k in PAIR_FIELDS}, "rejected": {k: rejected.get(k) for k in PAIR_FIELDS}})
    return pairs, len(groups)


def mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return round(float(np.mean(values)), 4) if values else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True, help="best/ dir from train_t3.py (T3 safetensors + tokenizer json)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--model-dir", help="base model files (default: HF cache)")
    parser.add_argument("--sentences", action="append", help="one sentence per line; repeatable (default: test + dialogue sentences)")
    parser.add_argument("--limit", type=int, default=0, help="only the first K sentences")
    parser.add_argument("--ref", action="append", help=f"name=path.wav (default arif={DEFAULT_REF})")
    parser.add_argument("--n", type=int, default=6, help="candidates per sentence (seeds --seed .. --seed+n-1)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--language-token", default="az")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--exaggeration", type=float, default=0.3)
    parser.add_argument("--cfg-weight", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--repetition-penalty", type=float, default=1.2)
    parser.add_argument("--min-p", type=float, default=0.05)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=1000)
    parser.add_argument("--repetition-guard", choices=REPETITION_GUARDS, default="relaxed",
                        help="which repeated-speech-token rule may force EOS (cb_models.set_repetition_guard); relaxed: the "
                             "pairs reflect the model, not chatterbox's forced early stops")
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--stt-model", default=str(DEFAULT_STT) if DEFAULT_STT.exists() else None, help="faster-whisper CT2 dir")
    parser.add_argument("--stt-device", default="auto", help="cuda|cpu (auto: cuda when available, else cpu float32)")
    parser.add_argument("--stt-threads", type=int, default=8)
    parser.add_argument("--score-workers", type=int, default=1, help="threads scoring takes while the GPU samples (1 = old serial order)")
    parser.add_argument("--stt-compute", help="CT2 compute type (default float16 on cuda, float32 on cpu; int8 = ~2x faster on "
                        "the CPU, used on the home GPU PC where the GPU memory belongs to the demo)")
    parser.add_argument("--no-stt", action="store_true")
    parser.add_argument("--no-mos", action="store_true")
    parser.add_argument("--w-wer", type=float, default=2.0)
    parser.add_argument("--w-syl", type=float, default=0.5, help="|syl_s - target| weight (0.5 = /2)")
    parser.add_argument("--target-syl", type=float, default=6.2, help="native pace, syllables/s")
    parser.add_argument("--syl-dev-cap", type=float, default=6.0, help="cap on |syl_s - target| (bounds the term for degenerate clips)")
    parser.add_argument("--w-f0", type=float, default=1 / 6, help="weight of max(0, f0_range_st - f0_cap)")
    parser.add_argument("--f0-cap", type=float, default=14.0, help="semitones; native ~13")
    parser.add_argument("--w-early", type=float, default=3.0)
    parser.add_argument("--w-mos", type=float, default=0.0, help="MOS (1-5) weight; 0 keeps the documented reward")
    parser.add_argument("--min-margin", type=float, default=0.15)
    parser.add_argument("--pairs-only", action="store_true", help="only recompute rewards / pairs / summary from candidates.jsonl")
    args = parser.parse_args()

    import torch  # noqa: PLC0415

    out = Path(args.out)
    (out / "conds").mkdir(parents=True, exist_ok=True)
    sentences = []
    for f in [Path(p) for p in args.sentences] if args.sentences else DEFAULT_SENTENCES:
        sentences += [l.strip() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        sentences = sentences[: args.limit]
    texts = sentences if args.no_normalize else [normalize(s) for s in sentences]
    (out / "texts_normalised.txt").write_text("\n".join(texts) + "\n", encoding="utf-8")
    refs = [r.split("=", 1) for r in (args.ref or [f"arif={DEFAULT_REF}"])]
    cand_log = out / "candidates.jsonl"
    rows = [json.loads(l) for l in cand_log.read_text(encoding="utf-8").splitlines() if l.strip()] if cand_log.exists() else []
    mixed = sorted({row_guard(r) for r in rows} - {args.repetition_guard})
    if mixed and not args.pairs_only:
        sys.exit(f"{cand_log} holds candidates made with the {'/'.join(mixed)} repetition guard; this run uses "
                 f"{args.repetition_guard}: use a new --out (forced-EOS and relaxed candidates must not be mixed)")
    if args.pairs_only:
        assert rows, f"no {cand_log}"
        finish(rows, texts, refs, args, out, "(pairs only)", cand_log)
        return

    device = pick_device(args.device)
    base = resolve_model_dir(args.model_dir)
    ckpt = Path(args.ckpt)
    tok_path = ckpt / TOKENIZER_FILE if (ckpt / TOKENIZER_FILE).exists() else tokenizer_json(base, args.language_token, out / "tokenizer")
    started = time.time()
    engine = load_engine(base, device, ckpt, tok_path, args.language_token)
    set_repetition_guard(args.repetition_guard)
    stt = None
    if args.stt_model and not args.no_stt:
        from faster_whisper import WhisperModel  # noqa: PLC0415

        stt_device = ("cuda" if torch.cuda.is_available() else "cpu") if args.stt_device == "auto" else args.stt_device
        compute = args.stt_compute or ("float16" if stt_device == "cuda" else "float32")
        stt = WhisperModel(args.stt_model, device=stt_device, compute_type=compute, cpu_threads=args.stt_threads,
                           num_workers=max(1, args.score_workers))
    mos_fn, mos_msg = (None, "MOS disabled (--no-mos)") if args.no_mos else load_mos()
    print(json.dumps({"device": device, "ckpt": str(ckpt), "sentences": len(texts), "refs": [n for n, _ in refs], "n": args.n,
                      "repetition_guard": args.repetition_guard, "stt": bool(stt), "mos": mos_msg, "load_s": round(time.time() - started, 1)}), flush=True)

    done = {(r["ref"], r["sid"], r["seed"]) for r in rows}
    if rows:
        print(json.dumps({"resume": len(rows)}), flush=True)

    # scoring (STT + pyin prosody, ~4 s per take on the CPU) runs in --score-workers threads while the GPU samples the next take
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    pool = ThreadPoolExecutor(max(1, args.score_workers), thread_name_prefix="score")
    pending: list = []

    def score_row(row, wav_path, wav, sr, text):
        row.update(score_candidate(wav_path, wav, sr, text, stt, mos_fn))
        row["reward"] = reward(row, args)
        return row

    with cand_log.open("a", encoding="utf-8") as log:
        def emit(row):
            rows.append(row)
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            print(json.dumps({k: v for k, v in row.items() if k not in ("text", "cond", "tokens")}, ensure_ascii=False), flush=True)

        for ref_name, ref_path in refs:
            engine.prepare_conditionals(ref_path, exaggeration=args.exaggeration)  # as synth_local.py
            cond_file = f"conds/{ref_name}.pt"
            torch.save({"speaker_emb": engine.conds.t3.speaker_emb.detach().cpu().float(),
                        "cond_prompt_speech_tokens": engine.conds.t3.cond_prompt_speech_tokens.detach().cpu().long(),
                        "emotion_adv": float(args.exaggeration), "ref_wav": str(ref_path), "language_token": args.language_token},
                       out / cond_file)
            (out / "cands" / ref_name).mkdir(parents=True, exist_ok=True)
            for sid, text in enumerate(texts):
                for k in range(args.n):
                    seed = args.seed + k
                    if (ref_name, sid, seed) in done:
                        continue
                    torch.manual_seed(seed)
                    t0 = time.time()
                    raw, text_tokens = sample_tokens(engine, text, args.language_token, args)
                    wav = tokens_to_wav(engine, raw)
                    synth_s = time.time() - t0
                    stem = f"cands/{ref_name}/{sid:03d}_{seed:02d}"
                    sf.write(out / f"{stem}.wav", wav, engine.sr)
                    has_eos = bool(raw.numel() and raw[-1].item() == engine.t3.hp.stop_speech_token)
                    exact = tokens_exact(raw, engine.t3.hp.stop_speech_token)
                    torch.save({"speech_tokens": raw, "text_tokens": text_tokens, "has_eos": has_eos, "tokens_exact": exact,
                                "text": text, "sid": sid, "seed": seed, "ref": ref_name, "language_token": args.language_token,
                                "sampling": {k_: getattr(args, k_) for k_ in ("exaggeration", "cfg_weight", "temperature",
                                                                               "repetition_penalty", "min_p", "top_p", "max_new_tokens",
                                                                               "repetition_guard")},
                                "fix_dotless_i": punc_norm_fixed()},
                               out / f"{stem}.pt")
                    row = {"ref": ref_name, "sid": sid, "seed": seed, "text": text, "wav": f"{stem}.wav", "tokens": f"{stem}.pt",
                           "cond": cond_file, "n_tokens": int(raw.numel() - has_eos), "has_eos": has_eos, "tokens_exact": exact,
                           "repetition_guard": args.repetition_guard, "synth_s": round(synth_s, 2)}
                    pending.append(pool.submit(score_row, row, out / f"{stem}.wav", wav, engine.sr, text))
                    while len(pending) > 2 * args.score_workers:  # bounded: the GPU never runs far ahead of the scorers
                        emit(pending.pop(0).result())
        for fut in pending:
            emit(fut.result())

    finish(rows, texts, refs, args, out, mos_msg, cand_log)


def finish(rows: list[dict], texts: list[str], refs: list, args: argparse.Namespace, out: Path, mos_msg: str, cand_log: Path) -> None:
    """Rewards with the current weights for every candidate, pairs.jsonl, summary.json; candidates.jsonl is rewritten."""
    for r in rows:
        r["reward"] = reward(r, args)
    cand_log.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    pairs, n_groups = build_pairs(rows, args.min_margin)
    with (out / "pairs.jsonl").open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    ok = [r for r in rows if not r["early_stop"]]  # pace / pitch statistics are only meaningful for complete utterances
    summary = {
        "candidates": len(rows), "sentences": len(texts), "refs": [n for n, _ in refs], "n": args.n,
        "wer_mean": mean(r.get("wer") for r in rows), "wer_mean_complete": mean(r.get("wer") for r in ok),
        "syl_s_mean": mean(r.get("syl_s") for r in ok), "f0_range_st_mean": mean(r.get("f0_range_st") for r in ok),
        "pause_ratio_mean": mean(r.get("pause_ratio") for r in ok), "early_stop_rate": mean(float(r["early_stop"]) for r in rows),
        "mos_mean": mean(r.get("mos") for r in ok), "reward_mean": mean(r["reward"] for r in rows),
        "repetition_guard": sorted({row_guard(r) for r in rows}), "tokens_inexact": sum(not r.get("tokens_exact", True) for r in rows),
        "has_eos_rate": mean(float(r["has_eos"]) for r in rows if "has_eos" in r),
        "pairs_kept": len(pairs), "pairs_total": n_groups, "margin_mean": mean(p["margin"] for p in pairs), "min_margin": args.min_margin,
        "reward_weights": {"w_wer": args.w_wer, "w_syl": args.w_syl, "target_syl": args.target_syl, "syl_dev_cap": args.syl_dev_cap,
                           "w_f0": round(args.w_f0, 4), "f0_cap": args.f0_cap, "w_early": args.w_early, "w_mos": args.w_mos}, "mos": mos_msg,
        "sampling": {k: getattr(args, k) for k in ("exaggeration", "cfg_weight", "temperature", "repetition_penalty", "min_p", "top_p")},
        "ckpt": str(args.ckpt),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
