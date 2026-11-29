"""Synthesise a sentence list with Chatterbox Multilingual (base or fine-tuned T3) and reference voices; reports real-time factor.

Runs on cuda (Colab), mps or cpu (this Mac). Texts go through az_tts_text.normalize() first, exactly like training text.
With --stt-model every output is transcribed by our faster-whisper CT2 model and scored with WER against the input: the
STT-proxy intelligibility check of work/local-stack/tts_local_eval.py. Writes <out>/<ref>/<nn>.wav (24 kHz) + results.jsonl.
--best-of N generates takes with seeds seed, seed+1, ... until N are complete (or N + --retries attempts), scores them
(STT WER, early stop, duration, prosody/onset tie-breaker; rerank.py) and keeps the best; 1 = old behaviour.
--lead-ms / --fade-ms prepend silence and fade the take in/out (owner: the start felt abrupt); 0 = old behaviour.
--repetition-guard relaxed stops chatterbox from forcing EOS whenever a speech token repeats twice (the cause of every
early stop: raw rate 26/40 -> 0/40 on the dialogue set); upstream = old behaviour. Both include the fix for chatterbox's
crash on texts of <= 5 tokens ("...", a lone letter "ə").
--early-accept [P] stops collecting takes once an earlier complete take is word-perfect with prosody penalty <= P (0.2);
--reuse-rerank-stt reports the reranker's STT of the chosen take instead of transcribing the output again (faster; the
output differs from that take only by --lead-ms silence and fades, so it needs --tempo 1).
Usage: synth_local.py --ref arif=work/tts-data/chatterbox-v1/refs/arif.wav [--ref spk000=...] --out work/tts-eval/base-tr \
         [--ckpt runs/az-t3-v1/best] [--language-token tr] [--sentences training/tts/chatterbox/test_sentences.txt] \
         [--device auto] [--stt-model work/azure-mirror/models/azcall-asr-soup-v124-ct2-float16] [--best-of 3] \
         [--lead-ms 150] [--keep-candidates]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import soundfile as sf  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from az_tts_text import normalize  # noqa: E402

# MIN_S_PER_CHAR: good outputs never go below 0.046 s/char (141 scored samples, 2026-10-13); 0.03 missed half-sentence
# stops (0.034). words(): the WER word string. Both live in rerank.py and are re-exported here (gen_candidates imports them).
from cb_models import (REPETITION_GUARDS, TOKENIZER_FILE, add_lead_in, change_tempo, load_engine, pick_device,  # noqa: E402
                       resolve_model_dir, set_repetition_guard, tokenizer_json)
from rerank import ACCEPT_PROSODY, INLOOP_CPU_THREADS, MIN_S_PER_CHAR, Scorer, synthesize, words  # noqa: E402,F401


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ref", action="append", required=True, help="name=path.wav (3-10 s of the target voice)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--ckpt", help="best/ dir, t3 .safetensors or HF checkpoint dir; default: base model")
    parser.add_argument("--model-dir", help="base model files (default: HF cache)")
    parser.add_argument("--language-token", default="tr")
    parser.add_argument("--sentences", default=str(Path(__file__).with_name("test_sentences.txt")))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--exaggeration", type=float, default=0.5)
    parser.add_argument("--cfg-weight", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--repetition-penalty", type=float, default=1.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tempo", type=float, default=1.0, help="pitch-preserving speed factor (0.85 = native pace for v2)")
    parser.add_argument("--retries", type=int, default=3, help="re-generate with the next seed when the output is implausibly short")
    parser.add_argument("--best-of", type=int, default=1,
                        help="keep the best of N complete takes (seeds seed..; STT/duration/prosody rerank); 1 = old behaviour")
    parser.add_argument("--lead-ms", type=float, default=0.0, help="silence before each take (owner: start felt abrupt); 0 = none")
    parser.add_argument("--fade-ms", type=float, help="fade-in/out per take; default 15 when --lead-ms > 0, else 0")
    parser.add_argument("--keep-candidates", action="store_true", help="also write every take to <out>/cands/<ref>/ + candidates.jsonl")
    parser.add_argument("--no-prosody-rerank", action="store_true", help="rerank on WER + duration only")
    parser.add_argument("--repetition-guard", choices=REPETITION_GUARDS, default="upstream",
                        help="relaxed: a repeated speech token no longer forces EOS mid-utterance (cb_models.set_repetition_guard)")
    parser.add_argument("--early-accept", type=float, nargs="?", const=ACCEPT_PROSODY, default=None, metavar="P",
                        help=f"with --best-of > 1: stop once an earlier take is word-perfect with prosody penalty <= P ({ACCEPT_PROSODY})")
    parser.add_argument("--reuse-rerank-stt", action="store_true",
                        help="report the reranker's STT/WER of the chosen take instead of a second STT pass (--best-of > 1, --tempo 1)")
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--stt-model", help="faster-whisper CT2 dir for the WER proxy")
    args = parser.parse_args()
    sentences = [l.strip() for l in Path(args.sentences).read_text(encoding="utf-8").splitlines() if l.strip()]
    if not sentences:
        parser.error(f"no sentences in {args.sentences}")
    if args.early_accept is not None and not (args.stt_model and args.best_of > 1):
        parser.error("--early-accept needs --best-of > 1 and --stt-model")

    device = pick_device(args.device)
    base = resolve_model_dir(args.model_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t3_path = Path(args.ckpt) if args.ckpt else None
    if t3_path is not None and t3_path.is_dir() and (t3_path / TOKENIZER_FILE).exists():
        tok_path = t3_path / TOKENIZER_FILE
    else:
        tok_path = tokenizer_json(base, args.language_token, out / "tokenizer")
    started = time.time()
    engine = load_engine(base, device, t3_path, tok_path, args.language_token)
    set_repetition_guard(args.repetition_guard)
    print(json.dumps({"device": device, "ckpt": args.ckpt or "base", "load_s": round(time.time() - started, 1),
                      "repetition_guard": args.repetition_guard}), flush=True)

    texts = sentences if args.no_normalize else [normalize(s) for s in sentences]
    (out / "texts_normalised.txt").write_text("\n".join(texts) + "\n", encoding="utf-8")
    stt = None
    scorer = None
    if args.stt_model or args.best_of > 1:
        # best-of > 1 scores takes while the GPU generates: fewer CT2 threads leave the decode loop its CPU
        scorer = Scorer(args.stt_model, use_prosody=not args.no_prosody_rerank, use_onset=not args.no_prosody_rerank,
                        cpu_threads=INLOOP_CPU_THREADS if args.best_of > 1 else 8)
        stt = scorer.stt
    if stt is not None:
        import jiwer  # noqa: PLC0415
    fade_ms = args.fade_ms if args.fade_ms is not None else (15.0 if args.lead_ms > 0 else 0.0)
    gen_kwargs = {"exaggeration": args.exaggeration, "cfg_weight": args.cfg_weight, "temperature": args.temperature,
                  "repetition_penalty": args.repetition_penalty}

    def note(msg: str) -> None:
        print(msg, file=sys.stderr, flush=True)

    rows = []
    cand_log = (out / "candidates.jsonl").open("w", encoding="utf-8") if args.keep_candidates else None
    with (out / "results.jsonl").open("w", encoding="utf-8") as log:
        for ref in args.ref:
            name, path = ref.split("=", 1)
            (out / name).mkdir(exist_ok=True)
            engine.prepare_conditionals(path, exaggeration=args.exaggeration)
            for index, text in enumerate(texts):
                t0 = time.time()
                # Early EOS (raw rate ~30-50 % per take): the next seed usually fixes it; --best-of N keeps the best take.
                wav, info = synthesize(engine, text, language_id=args.language_token, best_of=args.best_of,
                                       retries=args.retries, seed=args.seed, scorer=scorer, gen_kwargs=gen_kwargs,
                                       keep_wavs=args.keep_candidates, early_accept=args.early_accept, log=note)
                wav = add_lead_in(change_tempo(wav, engine.sr, args.tempo), engine.sr, args.lead_ms, fade_ms)
                synth_s = time.time() - t0
                wav_path = out / name / f"{index:02d}.wav"
                sf.write(wav_path, wav, engine.sr)
                row = {"ref": name, "index": index, "text": text, "audio_s": round(len(wav) / engine.sr, 2),
                       "synth_s": round(synth_s, 2), "rtf": round(synth_s / max(len(wav) / engine.sr, 1e-3), 3),
                       "seed": info["seed"], "attempts": info["attempts"], "early_stops": info["early_stops"],
                       "gen_s": info["gen_s"], "early_accepted": info["early_accepted"]}
                chosen = info["candidates"][info["chosen"]]
                if "score" in chosen:
                    row["rerank_score"] = chosen["score"]
                if cand_log is not None:
                    (out / "cands" / name).mkdir(parents=True, exist_ok=True)
                    for k, cand in enumerate(info["candidates"]):
                        cwav = cand.pop("wav")
                        cpath = out / "cands" / name / f"{index:02d}_s{cand['seed']}.wav"
                        sf.write(cpath, cwav, engine.sr)
                        cand_log.write(json.dumps({"ref": name, "index": index, "text": text, "chosen": k == info["chosen"],
                                                   "wav": str(cpath.relative_to(out)), **cand}, ensure_ascii=False) + "\n")
                    cand_log.flush()
                if stt is not None and args.reuse_rerank_stt and "wer" in chosen and abs(args.tempo - 1.0) < 1e-3:
                    row.update({"hyp": chosen["hyp"], "wer": chosen["wer"], "wer_source": "rerank"})
                elif stt is not None:
                    hyp = " ".join(s.text for s in stt.transcribe(str(wav_path), language="az", beam_size=5)[0])
                    row.update({"hyp": hyp, "wer": round(jiwer.wer(words(text), words(hyp)), 3)})
                rows.append(row)
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(json.dumps(row, ensure_ascii=False), flush=True)
    if cand_log is not None:
        cand_log.close()

    steady = rows[1:] or rows
    summary = {"device": device, "sentences": len(texts), "refs": len(args.ref),
               "rtf_mean": round(sum(r["rtf"] for r in steady) / len(steady), 3), "first_call_s": rows[0]["synth_s"],
               "audio_minutes": round(sum(r["audio_s"] for r in rows) / 60, 2), "best_of": args.best_of,
               "retries": args.retries, "lead_ms": args.lead_ms, "fade_ms": fade_ms, "repetition_guard": args.repetition_guard,
               "early_accept": args.early_accept, "early_accepted": sum(r["early_accepted"] for r in rows),
               "synth_s_per_sentence": round(sum(r["synth_s"] for r in rows) / len(rows), 2),
               "attempts_per_sentence": round(sum(r["attempts"] for r in rows) / len(rows), 2),
               "raw_early_stop_rate": round(sum(r["early_stops"] for r in rows) / max(1, sum(r["attempts"] for r in rows)), 3)}
    if stt is not None:
        summary["wer_mean"] = round(sum(r["wer"] for r in rows) / len(rows), 3)
        summary["wer_by_ref"] = {n: round(sum(r["wer"] for r in rows if r["ref"] == n) / len(texts), 3) for n in {r["ref"] for r in rows}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
