#!/usr/bin/env python3
"""One-command TTS evaluation suite: every candidate voice (Chatterbox fine-tune, DPO, VoxCPM2, ...) judged the same way.

Input, one of:
  --ckpt DIR      Chatterbox Multilingual T3 checkpoint (best/ dir), synthesised here with a PROFILE (below) and the
                  product voice settings unless overridden: language az, ref work/tts-data/chatterbox-v1/refs/arif.wav,
                  exaggeration 0.5, cfg 0.5, temperature 0.8, native pace (tempo 1.0), 4 early-stop retries.
  --wavs DIR      pre-synthesised wavs laid out as DIR/{test_sentences,dialogue_sentences,long_sentences}/NN.wav
                  (e.g. a VoxCPM2 run from Colab). Only what exists is scored. --set-dir test=DIR overrides one set
                  (legacy synth_local layouts such as work/tts-eval/az-t3-v3-step2250/arif).
  --rescore       score work/tts-eval/suite/<name>/ again without synthesis (same wav dirs as its report.json).
Sentence sets: training/tts/chatterbox/{test,dialogue,long}_sentences.txt (10 + 10 lines + 8 passages). Test and dialogue
lines are synthesised whole; long passages are cut into chunks, every chunk is synthesised separately and the chunks
are joined. Chatterbox profiles (every synth_local.py flag that changes the takes is passed explicitly, so a changed
synth_local default never changes what a profile measures):
  baseline  the protocol of the first leaderboard rows (2026-10-14): one take per seed until a complete one
            (--best-of 1, <= --retries re-tries), chatterbox's stock repetition guard (upstream), no lead-in; long
            passages cut by the frozen 2026-10-13 tts_say.sh chunker (legacy_chunks: sentence ends, then commas for
            sentences > 14 words) and joined with 0.3 s of silence.
  product   scripts/local/tts_say.sh as of 2026-10-14: best of 3 STT-reranked takes (rerank.py, CT2 STT in the loop,
            --early-accept), relaxed repetition guard, long passages cut by rerank.plan_chunks (normalised words, short
            sentences merged, balanced comma cuts) and joined like tts_say (0.3 s after a sentence, 0.15 s after a comma
            cut, 15 ms fades); every clip starts after 200 ms of silence (owner: "start a bit slower").
Chatterbox runs also get a RAW early-stop probe: the dialogue lines with --retries 0 --best-of 1 at 2 seeds, with the
profile's repetition guard; an output shorter than 0.042 s per character of normalised text is an early stop
(rerank.MIN_S_PER_CHAR; lead-in silence the suite adds is not counted).
Apple-GPU lock: every model load is one synth_local.py call (<= 12 sentences) under scripts/local/with_mps_lock.sh, so
other GPU jobs interleave between calls. Do NOT wrap the suite itself in with_mps_lock.sh: that holds the GPU for the
whole run, CPU scoring included. If it is wrapped anyway (or AZCALL_MPS_LOCK_HELD is set), the caller's lock is
detected and reused instead of deadlocking on the non-re-entrant lock. Finished calls are reused when the suite is re-run
with the same flags and sentences (a warning names calls made with other synth_local/cb_models/rerank/az_tts_text code;
--resynth makes them again).
Scoring is CPU only: WER with the faster-whisper CT2 STT exactly as synth_local.py does it (float32, beam 5,
az_tts_text.normalize + punctuation strip), prosody (training/tts/prosody_stats.py: syl/s, pause ratio, F0 range, plus
an octave-corrected F0 range), onset vs body speaking rate from STT word timestamps, leading silence, RTF.
Outputs: work/tts-eval/suite/<name>/report.json + report.md (+ wavs in the --wavs layout for --ckpt runs), one row in
work/tts-eval/suite/leaderboard.md (a same-day re-run of a name replaces its row), and the run published to the owner's
blind A/B: work/ab/registry.json -> tools/voice-recorder/build_ab.py -> work/ab/systems.json, then checked (the report
says whether the system is in the A/B with these clips). A name that build_ab.py hard-codes with other existing clips is
refused before any synthesis. --limit N runs are smoke tests: they go to work/tts-eval/suite/<name>.limitN/ and add no
leaderboard row and no A/B system.
Usage (wrapper picks the right venv):
  scripts/local/tts_eval_suite.sh --name chatterbox-v4-ex05 --ckpt work/tts-eval/ckpt-az-t3-v4-best
  scripts/local/tts_eval_suite.sh --name chatterbox-v4-product --ckpt work/tts-eval/ckpt-az-t3-v4-best --profile product
  scripts/local/tts_eval_suite.sh --name voxcpm2-full --wavs work/tts-eval/voxcpm2-az-v1
  scripts/local/tts_eval_suite.sh --name chatterbox-v4-ex05 --rescore
  scripts/local/tts_eval_suite.sh --self-test          (unit tests, no model, no STT)
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CB = ROOT / "training" / "tts" / "chatterbox"
VENV_PY = ROOT / "work" / "venvs" / "local-ai" / "bin" / "python"
LOCK = ROOT / "scripts" / "local" / "with_mps_lock.sh"
LOCK_FILE = Path("/tmp/azcall-mps.lock")  # the flock file of with_mps_lock.sh
SUITE = ROOT / "work" / "tts-eval" / "suite"
REGISTRY = ROOT / "work" / "ab" / "registry.json"
BUILD_AB = ROOT / "tools" / "voice-recorder" / "build_ab.py"
STT_MODEL = ROOT / "work" / "azure-mirror" / "models" / "azcall-asr-soup-v124-ct2-float16"
REF = ROOT / "work" / "tts-data" / "chatterbox-v1" / "refs" / "arif.wav"
SETS = {"test": ("t", "test_sentences"), "dialogue": ("d", "dialogue_sentences"), "long": ("l", "long_sentences")}
MAX_PER_CALL = 12        # sentences per model load (Apple-GPU discipline: short lock holds)
TARGETS = {"syl_per_s": 6.2, "pause_ratio": 0.20, "f0_range_st": 13.0}  # native Azerbaijani speech (PLAN.md)
VOWELS = "aeəıioöuü"
PROFILES = {  # see the module docstring; CLI options override single fields
    "baseline": {"best_of": 1, "early_accept": False, "repetition_guard": "upstream", "chunker": "legacy",
                 "sent_pause": 0.3, "clause_pause": 0.3, "lead_ms": 0.0, "fade_ms": 0.0},
    "product": {"best_of": 3, "early_accept": True, "repetition_guard": "relaxed", "chunker": "product",
                "sent_pause": 0.3, "clause_pause": 0.15, "lead_ms": 200.0, "fade_ms": 15.0},
}
# synth_local.py flags the suite sets itself (from the profile/options): passing them via --synth-arg would silently
# contradict the report, so that is refused.
SUITE_FLAGS = {"--ref", "--out", "--ckpt", "--language-token", "--sentences", "--device", "--exaggeration", "--cfg-weight",
               "--temperature", "--seed", "--tempo", "--retries", "--best-of", "--lead-ms", "--repetition-guard",
               "--early-accept", "--reuse-rerank-stt", "--stt-model"}
SYNTH_CODE = ("synth_local.py", "cb_models.py", "rerank.py", "az_tts_text.py")  # code that shapes the takes

sys.path.insert(0, str(CB))
sys.path.insert(0, str(ROOT / "training" / "tts"))
from az_tts_text import normalize  # noqa: E402


def warn(msg: str) -> None:
    print(f"[suite] WARNING: {msg}", file=sys.stderr, flush=True)


def min_s_per_char() -> float:
    """synth_local.py's early-stop threshold (read from the source, rerank.py or synth_local.py, without importing torch)."""
    for f in (CB / "rerank.py", CB / "synth_local.py"):
        m = re.search(r"^MIN_S_PER_CHAR\s*=\s*([0-9.]+)", f.read_text(encoding="utf-8"), re.M) if f.is_file() else None
        if m:
            return float(m.group(1))
    return 0.042


def words(text: str) -> str:
    """synth_local.words(): the WER normalisation (TTS normaliser + punctuation strip)."""
    return " ".join(re.sub(r"[^\w\s]", " ", normalize(text)).split())


def legacy_chunks(text: str, max_words: int = 14) -> list[str]:
    """The tts_say.sh chunker of 2026-10-13, frozen for the baseline profile (tts_say.sh itself now uses
    rerank.plan_chunks = the product profile): sentence ends, then commas for sentences longer than max_words raw words."""
    text = " ".join(text.replace("—", ",").replace("–", ",").split())
    chunks: list[str] = []
    for sent in re.split(r"(?<=[.!?…])\s+", text):
        if len(sent.split()) <= max_words:
            chunks.append(sent)
            continue
        cur: list[str] = []
        for part in re.split(r"(?<=,)\s+", sent):
            if cur and len(" ".join(cur + [part]).split()) > max_words:
                chunks.append(" ".join(cur))
                cur = []
            cur.append(part)
        if cur:
            chunks.append(" ".join(cur))
    return [c.strip(" ,") for c in chunks if c.strip(" ,")]


def plan_long(passages: list[str], chunker: str, max_words: int, sent_pause: float, clause_pause: float) -> list[list]:
    """[[passage index, chunk text, pause after the chunk in s], ...] for the long passages."""
    plan: list[list] = []
    for p, passage in enumerate(passages):
        if chunker == "legacy":
            chunks = [(c, sent_pause if re.search(r"[.!?…]$", c) else clause_pause) for c in legacy_chunks(passage, max_words)]
        else:
            from rerank import plan_chunks  # noqa: PLC0415

            chunks = plan_chunks(passage, max_words=max_words, sent_pause=sent_pause, clause_pause=clause_pause)
        plan += [[p, c, g] for c, g in chunks]
    return plan


def split_even(items: list, size: int) -> list[list]:
    """Split into ceil(n/size) nearly equal consecutive parts (25 -> 9/8/8, not 12/12/1)."""
    if not items:
        return []
    parts = math.ceil(len(items) / size)
    base, extra = divmod(len(items), parts)
    out, i = [], 0
    for k in range(parts):
        n = base + (1 if k < extra else 0)
        out.append(items[i:i + n])
        i += n
    return out


def read_lines(path: Path) -> list[str]:
    return [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def read_json(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def sha1(path: Path) -> str | None:
    return hashlib.sha1(path.read_bytes()).hexdigest()[:12] if path.is_file() else None


def rel(path: Path | str) -> str:
    p = Path(path)
    try:
        return str(p.resolve().relative_to(ROOT)) if p.is_absolute() or p.exists() else str(p)
    except ValueError:
        return str(p)


def code_hashes() -> dict:
    return {p.name: sha1(p) for p in (*(CB / n for n in SYNTH_CODE), ROOT / "training" / "tts" / "prosody_stats.py",
                                      Path(__file__).resolve())}


def mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def median(xs) -> float | None:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    m = len(xs) // 2
    return round(xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2, 3)


def valid_name(name: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name or ""))


# ------------------------------------------------------------------------------------------------ Apple-GPU lock
def _ancestors() -> list[int]:
    """Parent, grandparent, ... of this process (ps; pid 1 excluded)."""
    out, pid = [], os.getppid()
    for _ in range(64):
        if pid <= 1:
            break
        out.append(pid)
        try:
            pid = int(subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)], capture_output=True, text=True,
                                     timeout=10).stdout.strip() or 0)
        except (ValueError, OSError, subprocess.SubprocessError):
            break
    return out


def lock_held_by_ancestor(lock_file: Path | None = None) -> bool:
    """True when a process that started us holds with_mps_lock.sh's flock (or AZCALL_MPS_LOCK_HELD is set, as in
    tts_say.sh). Taking it again would block forever (flock is not re-entrant), so the caller's lock is reused then."""
    lock_file = lock_file or LOCK_FILE
    held = os.environ.get("AZCALL_MPS_LOCK_HELD", "")
    if held.isdigit() and held != "1":  # with_mps_lock.sh exports the holder pid; trust it only while that pid lives
        try:
            os.kill(int(held), 0)
            return True
        except OSError:
            pass
    if not lock_file.exists():
        return False
    try:
        with open(lock_file, "a") as f:  # free right now -> nobody holds it, no ancestor either
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return False
    except BlockingIOError:
        pass
    try:
        holders = {int(p) for p in subprocess.run(["lsof", "-t", str(lock_file)], capture_output=True, text=True,
                                                   timeout=30).stdout.split()}
    except (ValueError, OSError, subprocess.SubprocessError):
        return False
    return any(p in holders for p in _ancestors())


def locked(cmd: list[str], held: bool) -> list[str]:
    """cmd under with_mps_lock.sh, or as is when the caller already holds the lock."""
    return list(cmd) if held else [str(LOCK), *cmd]


# ------------------------------------------------------------------------------------------------ synthesis
def settings_from_args(args) -> dict:
    prof = PROFILES[args.profile]

    def pick(field: str):
        v = getattr(args, field, None)
        return prof[field] if v is None else v

    best_of = int(pick("best_of"))
    return {"profile": args.profile, "ckpt": str(Path(args.ckpt).resolve()), "ref": str(Path(args.ref).resolve()),
            "language": args.language_token, "exaggeration": args.exaggeration, "cfg_weight": args.cfg_weight,
            "temperature": args.temperature, "tempo": args.tempo, "device": args.device, "retries": args.retries,
            "seed": args.seed, "best_of": best_of, "early_accept": bool(prof["early_accept"] and best_of > 1 and not args.no_early_accept),
            "repetition_guard": pick("repetition_guard"), "lead_ms": float(pick("lead_ms")), "fade_ms": float(pick("fade_ms")),
            "chunker": pick("chunker"), "max_chunk_words": args.max_chunk_words, "sent_pause_s": float(pick("sent_pause")),
            "clause_pause_s": float(pick("clause_pause")), "probe_seeds": args.probe_seeds, "synth_args": args.synth_arg,
            "rerank_stt_model": str(Path(args.stt_model).resolve()) if best_of > 1 else None}


def normalise_settings(st: dict | None) -> dict | None:
    """Settings of runs made before the profiles existed (2026-10-14 first rows) = the baseline profile."""
    if not st:
        return st
    base = {"profile": "baseline", "best_of": 1, "early_accept": False, "repetition_guard": "upstream", "lead_ms": 0.0,
            "fade_ms": 0.0, "chunker": "legacy", "rerank_stt_model": None, "synth_args": []}
    out = {**base, **st}
    if "sent_pause_s" not in out:
        out["sent_pause_s"] = out["clause_pause_s"] = st.get("join_pause_s", 0.3)
    return out


def synth_flags(st: dict, seed: int, *, probe: bool = False) -> list[str]:
    """synth_local.py flags of one call (all take-shaping flags explicit). probe = raw single take, no retry."""
    flags = ["--ref", f"arif={st['ref']}", "--ckpt", st["ckpt"], "--language-token", st["language"],
             "--device", st["device"], "--exaggeration", str(st["exaggeration"]), "--cfg-weight", str(st["cfg_weight"]),
             "--temperature", str(st["temperature"]), "--tempo", str(st["tempo"]), "--seed", str(seed),
             "--retries", str(0 if probe else st["retries"]), "--best-of", str(1 if probe else st["best_of"]),
             "--repetition-guard", st["repetition_guard"], "--lead-ms", "0"]
    if not probe and st["best_of"] > 1:  # the product's STT rerank: CT2 STT in the loop, its read-back reused
        flags += ["--stt-model", st["rerank_stt_model"], "--reuse-rerank-stt"] + (["--early-accept"] if st["early_accept"] else [])
    return flags + list(st.get("synth_args") or [])


def bad_synth_args(extra: list[str]) -> list[str]:
    return [a for a in extra if a.split("=", 1)[0] in SUITE_FLAGS]


def synth_call(sentences: list[str], out: Path, flags: list[str], *, held: bool, force: bool = False) -> list[dict]:
    """One synth_local.py call (= one model load) under the MPS lock; reused when already done with the same flags."""
    out.mkdir(parents=True, exist_ok=True)
    key = {"flags": flags, "sentences_sha1": hashlib.sha1("\n".join(sentences).encode()).hexdigest()[:12]}
    rows = read_jsonl(out / "results.jsonl")
    done = out / "suite_settings.json"
    if (not force and read_json(done) == key and len(rows) == len(sentences)
            and all((out / "arif" / f"{i:02d}.wav").is_file() for i in range(len(sentences)))):
        made = read_json(out / "suite_code.json", {})
        now = code_hashes()
        stale = [n for n in SYNTH_CODE if made.get(n) and made.get(n) != now.get(n)]
        print(f"[suite] reuse {rel(out)} ({len(rows)} rows)", flush=True)
        if stale:
            warn(f"{rel(out)} was made with other {', '.join(stale)} code (--resynth makes it again)")
        return rows
    done.unlink(missing_ok=True)
    (out / "sentences.txt").write_text("\n".join(sentences) + "\n", encoding="utf-8")
    code_before = code_hashes()  # other agents edit these files: record the version this call ran with
    cmd = locked([str(VENV_PY), str(CB / "synth_local.py"), *flags, "--sentences", str(out / "sentences.txt"),
                  "--out", str(out)], held)
    how = "under the caller's GPU lock" if held else "waiting for the MPS lock"
    print(f"[suite] synth {rel(out)}: {len(sentences)} sentences ({how})", flush=True)
    t0 = time.time()
    env = {**os.environ, "TQDM_DISABLE": "1", "PYTORCH_ENABLE_MPS_FALLBACK": "1", "AZCALL_MPS_LOCK_HELD": "1"}
    with (out / "synth.log").open("w", encoding="utf-8") as log:
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
    rows = read_jsonl(out / "results.jsonl")
    if rc != 0 or len(rows) != len(sentences):
        raise SystemExit(f"[suite] synth_local.py failed (rc {rc}, {len(rows)}/{len(sentences)} rows): see {out / 'synth.log'}")
    wall = time.time() - t0
    done.write_text(json.dumps(key, indent=1), encoding="utf-8")
    code = code_hashes()  # after the call: synth_local loads its code once it holds the lock, long after code_before
    code.update({"changed_during_call": code != code_before, "wall_s": round(wall, 1), "caller_lock": held,
                 "finished": dt.datetime.now().isoformat(timespec="seconds")})
    (out / "suite_code.json").write_text(json.dumps(code, indent=1), encoding="utf-8")
    print(f"[suite]   done in {wall:.0f} s (incl. lock wait + model load)", flush=True)
    return rows


def write_clip(chunks: list[Path], dest: Path, gaps: list[float], lead_ms: float, fade_ms: float) -> None:
    """Chunks joined the way tts_say.sh joins them (cb_models.join_chunks: fades, gaps, lead-in); a single chunk with no
    lead-in and no fade is copied byte for byte."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if len(chunks) == 1 and not lead_ms and not fade_ms:
        shutil.copyfile(chunks[0], dest)
        return
    import soundfile as sf  # noqa: PLC0415
    from cb_models import join_chunks  # noqa: PLC0415

    wavs, sr = [], 24000
    for p in chunks:
        y, sr = sf.read(p, dtype="float32")
        wavs.append(y)
    sf.write(dest, join_chunks(wavs, sr, gaps, lead_ms=lead_ms, fade_ms=fade_ms), sr)


def synthesise(st: dict, texts: dict[str, list[str]], run: Path, *, held: bool, force: bool = False) -> dict:
    """Chatterbox: test/dialogue/long + raw early-stop probe -> run/{set}_sentences/NN.wav + synth metadata."""
    meta: dict = {"calls": {}, "chunks": None, "probe": {}}
    t0 = time.time()
    (run / "synth").mkdir(parents=True, exist_ok=True)
    (run / "synth" / "suite_run.json").write_text(json.dumps(st, indent=1), encoding="utf-8")  # for --rescore without a report
    for name in ("test", "dialogue"):
        if name not in texts:
            continue
        rows = synth_call(texts[name], run / "synth" / name, synth_flags(st, st["seed"]), held=held, force=force)
        meta["calls"][name] = [rows]
        for i in range(len(texts[name])):
            write_clip([run / "synth" / name / "arif" / f"{i:02d}.wav"], run / SETS[name][1] / f"{i:02d}.wav", [],
                       st["lead_ms"], st["fade_ms"])
    if "long" in texts:
        plan = plan_long(texts["long"], st["chunker"], st["max_chunk_words"], st["sent_pause_s"], st["clause_pause_s"])
        parts = split_even(plan, MAX_PER_CALL)
        (run / "synth" / "long_plan.json").write_text(json.dumps(
            {"chunker": st["chunker"], "max_chunk_words": st["max_chunk_words"], "passages": texts["long"],
             "chunks": plan, "calls": [len(p) for p in parts]}, ensure_ascii=False, indent=1), encoding="utf-8")
        located, calls = [], []
        for k, part in enumerate(parts):
            out = run / "synth" / f"long-p{k}"
            calls.append(synth_call([c for _, c, _ in part], out, synth_flags(st, st["seed"]), held=held, force=force))
            located += [(p, out / "arif" / f"{j:02d}.wav", g) for j, (p, _, g) in enumerate(part)]
        meta["calls"]["long"] = calls
        for p in range(len(texts["long"])):
            mine = [(w, g) for q, w, g in located if q == p]
            write_clip([w for w, _ in mine], run / SETS["long"][1] / f"{p:02d}.wav", [g for _, g in mine],
                       st["lead_ms"], st["fade_ms"])
        meta["chunks"] = {"chunker": st["chunker"], "n": len(plan),
                          "per_passage": [sum(1 for q, _, _ in plan if q == p) for p in range(len(texts["long"]))],
                          "chunks": [c for _, c, _ in plan], "pauses": [g for _, _, g in plan]}
    if st["probe_seeds"] and "dialogue" in texts:
        for seed in st["probe_seeds"]:
            meta["probe"][seed] = synth_call(texts["dialogue"], run / "synth" / f"probe-s{seed}",
                                             synth_flags(st, seed, probe=True), held=held, force=force)
    meta["synth_wall_s"] = round(time.time() - t0, 1)
    return meta


# ------------------------------------------------------------------------------------------------ scoring
class Scorer:
    """CPU scoring. STT results are cached in <run>/stt_cache.json by (file, size, mtime, model, compute type), so a
    re-score after a metric change costs prosody time only."""

    def __init__(self, stt_model: str, compute_type: str, threads: int, cache_path: Path | None = None):
        import jiwer  # noqa: PLC0415

        from prosody_stats import stats  # noqa: PLC0415

        self.jiwer, self.stats = jiwer, stats
        self.model_args = (stt_model, compute_type, threads)
        self._stt = None
        self.cache_path = cache_path
        self.cache = read_json(cache_path, {}) if cache_path else {}
        self.hits = 0

    @property
    def stt(self):
        if self._stt is None:
            from faster_whisper import WhisperModel  # noqa: PLC0415

            model, compute, threads = self.model_args
            self._stt = WhisperModel(model, device="cpu", compute_type=compute, cpu_threads=threads)
        return self._stt

    def transcribe(self, path: Path) -> tuple[str, list]:
        st = path.stat()
        key = f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{Path(self.model_args[0]).name}|{self.model_args[1]}|beam5"
        if key not in self.cache:
            segs = list(self.stt.transcribe(str(path), language="az", beam_size=5, word_timestamps=True)[0])
            self.cache[key] = {"hyp": " ".join(s.text for s in segs),  # synth_local joins segment texts the same way
                               "words": [(w.word, round(w.start, 3), round(w.end, 3)) for s in segs for w in (s.words or [])]}
        else:
            self.hits += 1
        return self.cache[key]["hyp"], self.cache[key]["words"]

    def save(self) -> None:
        if self.cache_path:
            write_atomic(self.cache_path, json.dumps(self.cache, ensure_ascii=False))

    def clip(self, path: Path, spoken: str, lead_added_s: float = 0.0) -> dict:
        """lead_added_s: silence the suite itself put before the take (product lead-in); not counted as speech time in
        the early-stop ('short') check, which therefore matches synth_local's check on the raw take."""
        import soundfile as sf  # noqa: PLC0415

        y, sr = sf.read(path, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        hyp, wl = self.transcribe(path)
        ref_w, hyp_w = words(spoken), words(hyp)
        row = {"path": rel(path), "text": spoken, "audio_s": round(len(y) / sr, 2), "hyp": hyp,
               "wer": round(self.jiwer.wer(ref_w, hyp_w), 3) if hyp_w else 1.0,
               "short": len(y) / sr - lead_added_s < min_s_per_char() * len(spoken)}
        row.update(self.stats(str(path), spoken) or {})
        row.update(f0_octave_corrected(str(path)))
        row.update(onset_metrics(y, sr, [tuple(w) for w in wl]))
        return row

    def corpus_wer(self, rows: list[dict]) -> float | None:
        pairs = [(words(r["text"]), words(r["hyp"])) for r in rows if words(r["text"])]
        if not pairs:
            return None
        return round(self.jiwer.wer([a for a, _ in pairs], [b or "∅" for _, b in pairs]), 3)


def f0_octave_corrected(path: str) -> dict:
    """prosody_stats' F0 range (pyin 60-400 Hz, 5-95 % semitone spread) is bimodal on our voices: ~5 st, or ~17 st when
    more than 5 % of the voiced frames sit an octave below the median (pyin halving / creak at phrase ends). Folding
    frames that are > 7 st off the median back by one octave gives the intonation range without that coin flip."""
    import librosa  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    y, sr = librosa.load(path, sr=16000, mono=True)
    if len(y) < sr * 0.5:
        return {}
    f0, voiced, _ = librosa.pyin(y, fmin=60, fmax=400, sr=sr, frame_length=1024)
    f0 = f0[voiced & np.isfinite(f0)] if f0 is not None else np.array([])
    if len(f0) < 10:
        return {}
    st = 12 * np.log2(f0 / np.median(f0))
    oc = np.where(st > 7, st - 12, np.where(st < -7, st + 12, st))
    return {"f0_range_oc_st": round(float(np.percentile(oc, 95) - np.percentile(oc, 5)), 2),
            "octave_jump_share": round(float(np.mean(np.abs(st) > 7)), 3)}


def syllables(text: str) -> int:
    return sum(ch in VOWELS for ch in normalize(text))


def onset_metrics(y, sr: int, wl: list[tuple[str, float, float]], first: int = 3) -> dict:
    """Leading silence (energy) and speaking rate of the first `first` words vs the rest, from STT word timestamps.
    onset_ratio < 1 means the clip starts calmer than it continues (owner: the start feels rushed)."""
    import numpy as np  # noqa: PLC0415

    hop, frame = int(sr * 0.008), int(sr * 0.032)
    if len(y) < frame:
        return {}
    n = 1 + (len(y) - frame) // hop
    rms = np.sqrt(np.array([np.mean(y[i * hop:i * hop + frame] ** 2) for i in range(n)]))
    loud = np.nonzero(rms >= np.percentile(rms, 90) * 0.12)[0]  # prosody_stats' silence threshold
    out = {"lead_s": round(float((loud[0] * hop + frame / 2) / sr), 3) if len(loud) else None}  # frame centre
    wl = [w for w in wl if words(w[0])]
    if len(wl) < first + 3:
        return out
    t0 = max(wl[0][1], out["lead_s"] or 0.0)
    head_s, body_s = wl[first - 1][2] - t0, wl[-1][2] - wl[first][1]
    if head_s < 0.15 or body_s < 0.3:
        return out
    head = sum(syllables(w[0]) for w in wl[:first]) / head_s
    body = sum(syllables(w[0]) for w in wl[first:]) / body_s
    out.update({"onset_syl_per_s": round(head, 2), "body_syl_per_s": round(body, 2),
                "onset_ratio": round(head / body, 3) if body else None})
    return out


def synth_texts(run_dir: Path, texts: dict[str, list[str]], settings: dict | None = None) -> dict[str, list[str | None]]:
    """The normalised text each suite-synthesised clip was actually made from (synth_local results.jsonl), so the WER
    reference does not drift when az_tts_text.normalize() or a chunker is edited between synthesis and scoring. Long
    passages: the chunk texts of the saved plan (synth/long_plan.json) joined. Runs made before the plan was saved are
    re-planned with the legacy chunker and only used when that plan reproduces every call's sentences.txt."""
    out: dict[str, list[str | None]] = {}
    for name in ("test", "dialogue"):
        rows = {r["index"]: r["text"] for r in read_jsonl(run_dir / "synth" / name / "results.jsonl")}
        if name in texts and rows:
            out[name] = [rows.get(i) for i in range(len(texts[name]))]
    if "long" not in texts:
        return out
    saved = read_json(run_dir / "synth" / "long_plan.json")
    if saved:
        plan, sizes = saved["chunks"], saved["calls"]
    else:
        st = normalise_settings(settings) or {}
        plan = plan_long(texts["long"], "legacy", st.get("max_chunk_words", 14), 0.3, 0.3)
        sizes = [len(p) for p in split_even(plan, MAX_PER_CALL)]
    spoken: dict[int, list[str]] = {}
    start = 0
    for k, size in enumerate(sizes):
        part, start = plan[start:start + size], start + size
        call = run_dir / "synth" / f"long-p{k}"
        rows = {r["index"]: r["text"] for r in read_jsonl(call / "results.jsonl")}
        made = read_lines(call / "sentences.txt") if (call / "sentences.txt").is_file() else None
        if len(rows) != len(part) or made != [c for _, c, _ in part]:
            if rows or made:
                warn(f"{rel(call)} does not match the long-passage chunk plan: long WER references fall back to the "
                     "current sentence file")
            return out
        for j, (p, _, _) in enumerate(part):
            spoken.setdefault(p, []).append(rows[j])
    out["long"] = [" ".join(spoken[p]) if p in spoken else None for p in range(len(texts["long"]))]
    return out


def saved_settings(run_dir: Path) -> dict | None:
    """The synthesis settings of a suite run from its synth/ dir (suite_run.json; runs made before it existed: the
    settings dict their calls stored in suite_settings.json)."""
    st = read_json(run_dir / "synth" / "suite_run.json")
    if st:
        return st
    for f in sorted((run_dir / "synth").glob("*/suite_settings.json")):
        old = read_json(f, {})
        if "ckpt" in old and not f.parent.name.startswith("probe"):
            old = {k: v for k, v in old.items() if k != "sentences_sha1"}
            seeds = sorted(int(p.name[7:]) for p in (run_dir / "synth").glob("probe-s*") if p.name[7:].isdigit())
            return normalise_settings({**old, "max_chunk_words": 14, "join_pause_s": 0.3, "probe_seeds": seeds})
    return None


def synth_code(run_dir: Path) -> dict:
    """{call: synth_local.py / cb_models.py / rerank.py / az_tts_text.py hashes the call ran with} for the suite's calls."""
    out = {}
    for f in sorted((run_dir / "synth").glob("*/suite_code.json")):
        c = read_json(f, {})
        out[f.parent.name] = {k: c.get(k) for k in (*SYNTH_CODE, "changed_during_call") if k in c}
    return out


def synth_timing(run_dir: Path) -> dict | None:
    """Synthesis cost of a suite run: model loads, model time (load + generate) and wall time incl. MPS lock waits
    (per-call records; calls made before those existed: the '[suite]   done in N s' lines of <run>/suite.log)."""
    calls = sorted(c for c in (run_dir / "synth").glob("*") if (c / "results.jsonl").is_file()) if (run_dir / "synth").is_dir() else []
    if not calls:
        return None
    logged: dict[str, float] = {}
    log = run_dir / "suite.log"
    if log.is_file():
        current = None
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"\[suite\] synth (\S+?):", line)
            if m:
                current = Path(m.group(1)).name
            m = re.match(r"\[suite\]\s+done in (\d+) s", line)
            if m and current:
                logged[current] = float(m.group(1))
    model_s, wall, missing = 0.0, 0.0, 0
    for c in calls:
        model_s += sum(r.get("synth_s", 0) for r in read_jsonl(c / "results.jsonl"))
        if (c / "synth.log").is_file():
            for line in (c / "synth.log").read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("{") and '"load_s"' in line:
                    model_s += json.loads(line).get("load_s", 0)
                    break
        w = read_json(c / "suite_code.json", {}).get("wall_s", logged.get(c.name))
        if w is None:
            missing += 1
        else:
            wall += w
    return {"model_loads": len(calls), "model_s": round(model_s, 1), "wall_s": None if missing else round(wall, 1)}


def rtf_of(calls: list[list[dict]]) -> float | None:
    """Effective RTF incl. retries: sum(synth s) / sum(audio s) over all calls, first row of each call (warm-up) dropped."""
    rows = [r for call in calls for r in (call[1:] if len(call) > 1 else call)]
    audio = sum(r.get("audio_s", 0) for r in rows)
    return round(sum(r.get("synth_s", 0) for r in rows) / audio, 3) if audio else None


def source_rtf(dirs: dict[str, Path]) -> tuple[float | None, str | None]:
    """RTF recorded next to pre-synthesised wavs (VoxCPM2 Colab results.jsonl, or a legacy synth_local results.jsonl):
    sum(synth s) / sum(audio s) over the rows of the scored wavs only (VoxCPM2 'file' / synth_local 'ref' = the dir), the
    first row of each results file (warm-up) dropped, like the Chatterbox RTF."""
    synth, audio, vals, device = 0.0, 0.0, [], None
    for d in dirs.values():
        for cand in (d / "results.jsonl", d.parent / "results.jsonl"):
            rows = read_jsonl(cand)
            if not rows:
                continue

            def mine(r: dict) -> bool:
                if r.get("file"):
                    return Path(r["file"]).parent.name == d.name
                if "ref" in r:
                    return r["ref"] == d.name
                return r.get("list") in (None, d.name)

            hit = [r for r in rows[1:] if mine(r)] or [r for r in rows[:1] if mine(r)]
            if not hit:
                continue
            for r in hit:
                s, a = r.get("synth_seconds", r.get("synth_s")), r.get("audio_seconds", r.get("audio_s"))
                if s is not None and a:
                    synth, audio = synth + s, audio + a
                elif r.get("rtf") is not None:
                    vals.append(r["rtf"])
            summ = read_json(cand.parent / "summary.json", {}) or {}
            device = device or str(summ.get("gpu") or summ.get("device") or "").split(",")[0].replace("NVIDIA ", "") or None
            break
    if audio:
        return round(synth / audio, 3), device
    return (round(sum(vals) / len(vals), 3) if vals else None), device


def set_summary(rows: list[dict], scorer: Scorer) -> dict:
    return {"n": len(rows), "wer_mean": mean(r["wer"] for r in rows), "wer_median": median(r["wer"] for r in rows),
            "wer_corpus": scorer.corpus_wer(rows), "short_outputs": sum(r["short"] for r in rows),
            "audio_s": round(sum(r["audio_s"] for r in rows), 1),
            **{k: median(r.get(k) for r in rows) for k in ("syl_per_s", "pause_ratio", "f0_range_st", "f0_range_oc_st",
                                                           "octave_jump_share", "f0_median_hz",
                                                           "onset_ratio", "onset_syl_per_s", "body_syl_per_s", "lead_s")}}


# ------------------------------------------------------------------------------------------------ outputs
LEADER_HEAD = """# TTS evaluation leaderboard

Written by `scripts/local/tts_eval_suite.py` (one row per run; a same-day re-run of a name replaces its row). Every
system is scored with the same sentences (training/tts/chatterbox: test 10, dialogue 10, long 8 passages), the same STT
(azcall-asr-soup-v124 CT2, CPU float32, beam 5, synth_local normalisation) and the same prosody code. Chatterbox rows
name their synthesis profile in the notes: baseline = one take per seed until a complete one, stock repetition guard,
frozen 2026-10-13 chunker (the protocol of the first rows); product = scripts/local/tts_say.sh (best of 3 STT-reranked
takes, relaxed guard, rerank.plan_chunks, 200 ms lead-in).
WER = mean per-clip WER (long = whole joined passage). Raw early-stop = share of dialogue outputs shorter than
0.042 s/char with NO retry and one take (2 seeds, the profile's repetition guard; product runs retry/rerank, so this
measures what they hide). syl/s, pause, F0 range = medians over the test + dialogue clips (native targets ~6.2 syl/s,
pause 0.20, F0 range 13 st). "(oc x)" = F0 range with pyin octave jumps folded back (the raw number flips between ~5 and
~17 st per clip). RTF = synthesis s / audio s incl. retries and reranking on this Mac (MPS) unless noted. onset/body =
syllable rate of the first 3 words / the rest (< 1 = calmer start; the owner wants the start slower).
Details: work/tts-eval/suite/<name>/report.md.

| name | date | test WER | dialogue WER | long WER | raw early-stop % | syl/s | pause | F0 range | RTF | onset/body | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
"""


def fmt(v, digits: int = 3, dash: str = "-") -> str:
    return dash if v is None else f"{v:.{digits}f}"


def leaderboard_row(rep: dict) -> str:
    s = rep["summary"]
    early = s.get("raw_early_stop_pct")
    seeds = s.get("raw_early_stop_per_seed") or {}
    rtf = fmt(s.get("rtf"), 2) + (f" ({s['rtf_device']})" if s.get("rtf_device") and s.get("rtf") is not None else "")
    cells = [rep["name"], rep["date"], fmt(s.get("test_wer")), fmt(s.get("dialogue_wer")), fmt(s.get("long_wer")),
             "-" if early is None else f"{early:.0f}" + (" (" + " / ".join(f"s{k} {v:.0f}" for k, v in seeds.items()) + ")" if len(seeds) > 1 else ""),
             fmt(s.get("syl_per_s"), 2), fmt(s.get("pause_ratio"), 2),
             fmt(s.get("f0_range_st"), 1) + (f" (oc {s['f0_range_oc_st']:.1f})" if s.get("f0_range_oc_st") is not None else ""), rtf, fmt(s.get("onset_ratio"), 2), rep.get("notes", "").replace("|", "/")]
    return "| " + " | ".join(cells) + " |"


def upsert_leaderboard(path: Path, row: str) -> None:
    """Append the row; a row with the same name and date is replaced in place (re-runs on the same day)."""
    def key(line: str) -> str:
        return "|".join(c.strip() for c in line.strip().strip("|").split("|")[:2])

    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    head = LEADER_HEAD.rstrip("\n").splitlines()  # the explanation is always the current one; data rows are kept
    data = [l for l in lines if l.startswith("| ") and not l.startswith("| name | date |")]
    hit = [i for i, l in enumerate(data) if key(l) == key(row)]
    data = [row if i == hit[0] else l for i, l in enumerate(data) if i not in hit[1:]] if hit else data + [row]
    write_atomic(path, "\n".join(head + data) + "\n")


def update_registry(path: Path, name: str, dirs: dict[str, Path]) -> dict:
    """work/ab/registry.json = {system: {"t": dir, "d": dir, "l": dir}} (repo-relative), read by build_ab.py. The
    read-modify-write holds an flock on the registry's directory, so concurrent suite runs do not drop each other."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            reg = read_json(path, {})
        except ValueError as e:
            raise SystemExit(f"[suite] {path} is not valid JSON ({e}): fix it by hand, the run was not registered") from e
        if not isinstance(reg, dict):
            raise SystemExit(f"[suite] {path} is not a JSON object: fix it by hand, the run was not registered")
        entry = {SETS[k][0]: rel(d) for k, d in dirs.items()}
        if reg.get(name) != entry:
            reg[name] = entry
            write_atomic(path, json.dumps(reg, ensure_ascii=False, indent=1) + "\n")
        return entry
    finally:
        os.close(fd)  # releases the flock


_BUILD_AB = None


def build_ab_module():
    global _BUILD_AB  # noqa: PLW0603
    if _BUILD_AB is None:
        import importlib.util  # noqa: PLC0415

        spec = importlib.util.spec_from_file_location("build_ab", BUILD_AB)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _BUILD_AB = mod
    return _BUILD_AB


def run_clips(dirs: dict[str, Path]) -> dict[str, str]:
    """The A/B clips build_ab.py would list for these set dirs ({t00: path, ...})."""
    return build_ab_module().clips(dirs.get("test"), dirs.get("dialogue"), dirs.get("long"))


def same_clips(mine: dict[str, str], listed: dict[str, str]) -> bool:
    return bool(mine) and all(k in listed and Path(listed[k]).resolve() == Path(p).resolve() for k, p in mine.items())


def ab_precheck(name: str, planned: dict[str, Path] | None, registry: Path = REGISTRY) -> str:
    """Before any synthesis: 'registry' (the run will be added to the registry), 'hardcoded' (build_ab.py already
    lists exactly these clips under this name) or 'duplicate:<system>' (pre-synthesised clips that the A/B already
    has under another name, e.g. legacy dirs scored for the leaderboard: not registered twice). SystemExit when
    build_ab.py hard-codes the name with OTHER existing clips: its entry would win and the run would never reach the A/B."""
    mod = build_ab_module()
    mine = run_clips(planned) if planned is not None else {}
    if mine:
        for other, dirs in mod.sources(Path(registry)).items():
            if other != name and same_clips(mine, mod.clips(*dirs)):
                print(f"[suite] these clips are already in the A/B as {other}: not registered again", flush=True)
                return f"duplicate:{other}"
    hc = mod.hardcoded(name)
    if hc is None:
        return "registry"
    listed = mod.clips(*hc)
    if len(listed) < mod.MIN_CLIPS:
        print(f"[suite] {name} is hard-coded in build_ab.py with {len(listed)} clips: the registry entry replaces it", flush=True)
        return "registry"
    if mine and same_clips(mine, listed):
        return "hardcoded"
    raise SystemExit(f"[suite] --name {name}: tools/voice-recorder/build_ab.py hard-codes an A/B system of that name with "
                     f"{len(listed)} other clips, so this run could never reach the owner's A/B under it. Pick another "
                     f"--name (e.g. {name}-suite) or pass --no-register.")


def ab_publish(args, name: str, mode: str, wav_dirs: dict[str, Path]) -> dict:
    """Register the run (mode 'registry'), rebuild systems.json with build_ab.py and check the result."""
    reg = Path(args.registry)
    out: dict = {"mode": mode}
    if mode.startswith("duplicate:"):
        out["status"] = f"these clips are already in the A/B as {mode.split(':', 1)[1]}; not registered again under {name}"
        return out
    if mode == "registry":
        out["registered"] = update_registry(reg, name, wav_dirs)
    if args.no_build_ab:
        out["status"] = "registered; systems.json not rebuilt (--no-build-ab): run tools/voice-recorder/build_ab.py"
        return out
    systems_path = reg.parent / "systems.json"
    rc = subprocess.call([sys.executable, str(BUILD_AB), "--registry", str(reg), "--out", str(systems_path)], cwd=ROOT)
    listed = (read_json(systems_path, {}) or {}).get("systems", {}).get(name)
    mine = run_clips(wav_dirs)
    if rc != 0:
        out["status"] = f"build_ab.py failed (exit {rc}): {name} may be missing from the A/B"
    elif listed is None:
        out["status"] = (f"NOT in the A/B: {len(mine)} clips, build_ab.py lists a system from "
                         f"{build_ab_module().MIN_CLIPS} clips")
    elif same_clips(mine, listed):
        out["status"] = f"in the A/B as {name} ({len(listed)} clips)" + (" - build_ab.py's hard-coded entry" if mode == "hardcoded" else "")
        out["ok"] = True
    else:
        out["status"] = f"the A/B system {name} lists OTHER clips than this run ({len(listed)} clips)"
    out["systems_json"] = rel(systems_path)
    if not out.get("ok"):
        warn(out["status"])
    else:
        print(f"[suite] A/B: {out['status']}", flush=True)
    return out


def describe_settings(st: dict) -> str:
    lead = f", lead-in {st['lead_ms']:.0f} ms" if st.get("lead_ms") else ""
    best = f"best of {st['best_of']} (STT rerank{', early accept' if st.get('early_accept') else ''})" if st.get("best_of", 1) > 1 else "best of 1"
    return (f"profile {st.get('profile')}: language {st['language']}, ref `{rel(st['ref'])}`, exaggeration {st['exaggeration']}, "
            f"cfg {st['cfg_weight']}, temperature {st['temperature']}, tempo {st['tempo']}, {best}, retries {st['retries']}, "
            f"repetition guard {st.get('repetition_guard')}{lead}, long: {st.get('chunker')} chunker <= "
            f"{st['max_chunk_words']} words, {st.get('sent_pause_s')} s after a sentence / {st.get('clause_pause_s')} s "
            f"after a comma cut, device {st['device']}" + (f", synth_local extra args {' '.join(st['synth_args'])}" if st.get("synth_args") else ""))


def report_md(rep: dict) -> str:
    s, out = rep["summary"], []
    out.append(f"# TTS suite: {rep['name']} ({rep['date']})\n")
    src = rep["source"]
    where = src.get("ckpt") or ", ".join(f"{k}=`{d}`" for k, d in (src.get("set_dirs") or {}).items()) or src.get("dir")
    out.append(f"Source: {src['kind']} {where}" + (" (re-scored, no new synthesis)" if src.get("rescored") else "") + "  ")
    if src.get("settings"):
        out.append(f"Settings: {describe_settings(src['settings'])}  ")
    out.append(f"Code: {', '.join(f'{k} {v}' for k, v in rep['code'].items())}  ")
    versions = {json.dumps({k: x for k, x in v.items() if k != "changed_during_call"}, sort_keys=True)
                for v in (rep.get("code_at_synthesis") or {}).values()}
    if len(versions) > 1:
        out.append(f"**Warning: the synth calls ran with {len(versions)} different versions of synth_local/cb_models/rerank/"
                   "az_tts_text** (edited during the run); see code_at_synthesis in report.json.  ")
    if rep.get("ab"):
        out.append(f"Blind A/B: {rep['ab']['status']}  ")
    out.append(f"Leaderboard row:\n\n{LEADER_HEAD.splitlines()[-2]}\n{LEADER_HEAD.splitlines()[-1]}\n{leaderboard_row(rep)}\n")
    out.append("## Per set\n")
    out.append("| set | n | WER mean | WER median | corpus WER | short outputs | syl/s | pause | F0 range st | F0 range oc st | octave-jump frames | onset/body | onset syl/s | body syl/s | lead silence s |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, a in rep["sets"].items():
        out.append(f"| {name} | {a['n']} | {fmt(a['wer_mean'])} | {fmt(a['wer_median'])} | {fmt(a['wer_corpus'])} | {a['short_outputs']} | "
                   f"{fmt(a['syl_per_s'], 2)} | {fmt(a['pause_ratio'], 2)} | {fmt(a['f0_range_st'], 1)} | {fmt(a.get('f0_range_oc_st'), 1)} | "
                   f"{fmt(a.get('octave_jump_share'), 2)} | {fmt(a['onset_ratio'], 2)} | "
                   f"{fmt(a['onset_syl_per_s'], 2)} | {fmt(a['body_syl_per_s'], 2)} | {fmt(a['lead_s'], 2)} |")
    out.append(f"\nNative targets: {TARGETS['syl_per_s']} syl/s, pause {TARGETS['pause_ratio']}, F0 range {TARGETS['f0_range_st']} st. "
               "Long passages include the chunk joins in their pause ratio. F0 range st is prosody_stats' number, which flips "
               "between ~5 and ~17 st per clip with pyin octave jumps; F0 range oc folds those frames back (see f0_octave_corrected).\n")
    st = src.get("settings") or {}
    if rep.get("probe"):
        p = rep["probe"]
        out.append("## Raw early-stop probe (dialogue lines, one take, no retry)\n")
        out.append(f"{p['early_stops']}/{p['n']} outputs below {p['min_s_per_char']} s/char = **{p['rate_pct']:.0f} %** "
                   f"(per seed: {', '.join(f'seed {k}: {v}' for k, v in p['per_seed'].items())}; repetition guard "
                   f"{st.get('repetition_guard', '?')}); raw WER mean {fmt(p['wer_mean'])}, no-retry RTF {fmt(p['rtf'], 2)}. "
                   f"After best of {st.get('best_of', '?')} / {st.get('retries', '?')} retries: "
                   f"{sum(a['short_outputs'] for a in rep['sets'].values())} short outputs left in the scored sets.\n")
    rr = s.get("retry_runs")
    if rr:
        out.append(f"Retry runs (test + dialogue + long chunks): {rr['sentences']} sentences took {rr['takes']} takes "
                   f"({rr['takes_per_sentence']} per sentence), {rr['early_stop_takes']} of them early stops."
                   + (f" First take (seed {st.get('seed', 0)}) stopped early on "
                      f"{rr['first_take_early_stop_pct']:.0f} % of the sentences." if "first_take_early_stop_pct" in rr else "")
                   + " Seeds are fixed per call (torch.manual_seed(seed + attempt) for every sentence), so outcomes are "
                   "correlated within a seed: read the per-seed probe split, not just the mean.\n")
    out.append("## Worst clips\n")
    out.append("| clip | WER | audio s | text | STT |")
    out.append("|---|---|---|---|---|")
    worst = sorted((r for a in rep["sets"].values() for r in a["rows"]), key=lambda r: -r["wer"])[:8]
    for r in worst:
        out.append(f"| {r['key']} | {r['wer']:.3f} | {r['audio_s']} | {r['text'][:110]} | {r['hyp'].strip()[:110]} |")
    if rep.get("ab", {}).get("registered"):
        out.append(f"\nRegistered for the blind A/B as `{rep['name']}`: {rep['ab']['registered']}")
    tm = rep["timing"]
    syn = tm.get("synthesis")
    synth_txt = ""
    if syn:
        synth_txt = (f"synthesis {syn['model_loads']} model loads, {syn['model_s'] / 60:.1f} min model time (load + generate)"
                     + (f", {syn['wall_s'] / 60:.0f} min wall incl. MPS lock waits" if syn.get("wall_s") else "") + "; ")
    out.append(f"\nCost: {synth_txt}scoring {tm['score_s']:.0f} s on CPU.")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------------ main
def load_texts(sets: list[str], limit: int | None) -> dict[str, list[str]]:
    texts = {}
    for name in sets:
        lines = read_lines(CB / f"{SETS[name][1]}.txt")
        texts[name] = lines[:limit] if limit else lines
    return texts


def has_wavs(d: Path) -> bool:
    return d.is_dir() and any(d.glob("[0-9][0-9].wav"))


def run(args) -> dict:
    out_root = Path(args.out_root)
    smoke = bool(args.limit)
    run_dir = out_root / (f"{args.name}.limit{args.limit}" if smoke else args.name)
    texts = load_texts(args.sets, args.limit)
    prev = read_json(run_dir / "report.json") if args.rescore else None
    register = not (args.no_register or smoke)
    if args.rescore and prev is not None:  # keep the run's A/B choice (e.g. legacy rows scored with --no-register)
        register = register and bool(prev.get("register", "registered" in prev))

    # validate and plan before anything is created
    planned: dict[str, Path] | None = None
    st: dict | None = None
    if args.ckpt:
        if not Path(args.ckpt).exists():
            raise SystemExit(f"checkpoint not found: {args.ckpt}")
        if not Path(args.ref).is_file():
            raise SystemExit(f"reference voice not found: {args.ref}")
        st = settings_from_args(args)
    else:
        if args.rescore:
            if not run_dir.is_dir():
                raise SystemExit(f"nothing to re-score: {run_dir} does not exist")
            planned = {k: ROOT / v["dir"] for k, v in ((prev or {}).get("sets") or {}).items() if k in texts}
            planned = planned or {k: run_dir / SETS[k][1] for k in texts}
        else:
            if args.wavs and not Path(args.wavs).is_dir():
                raise SystemExit(f"--wavs: no such directory: {args.wavs}")
            planned = {k: Path(args.wavs) / SETS[k][1] for k in texts} if args.wavs else {}
            for spec in args.set_dir:
                k, d = spec.split("=", 1)
                if k in texts:
                    planned[k] = Path(d)
        planned = {k: d for k, d in planned.items() if has_wavs(d)}
        if not planned:
            raise SystemExit("nothing to score: no NN.wav found")
    ab_mode = ab_precheck(args.name, planned, Path(args.registry)) if register else None
    run_dir.mkdir(parents=True, exist_ok=True)
    if smoke:
        print(f"[suite] --limit {args.limit}: smoke run in {rel(run_dir)} (no leaderboard row, no A/B system)", flush=True)

    meta: dict = {"calls": {}, "probe": {}}
    if st is not None:
        held = lock_held_by_ancestor()
        if held:
            warn("the suite runs under a GPU lock its caller holds (with_mps_lock.sh or AZCALL_MPS_LOCK_HELD): synth calls "
                 "reuse it instead of deadlocking, but the GPU stays locked for the whole run incl. CPU scoring. Start "
                 "the suite unwrapped so other jobs can interleave between its calls.")
        meta = synthesise(st, texts, run_dir, held=held, force=args.resynth)
        wav_dirs = {k: run_dir / SETS[k][1] for k in texts}
        source = {"kind": "chatterbox", "ckpt": rel(args.ckpt), "ckpt_resolved": st["ckpt"], "settings": st}
    else:
        wav_dirs = planned
        if args.rescore and prev is not None:
            psrc = prev.get("source") or {}
            pst = normalise_settings(psrc.get("settings"))
            if psrc.get("kind") == "chatterbox" or (pst or {}).get("ckpt"):
                source = {"kind": "chatterbox", "ckpt": psrc.get("ckpt") or rel(pst["ckpt"]),
                          "ckpt_resolved": psrc.get("ckpt_resolved") or pst["ckpt"], "settings": pst}
            else:
                source = {k: v for k, v in psrc.items() if k != "rescored"}
            source["rescored"] = True
        elif args.rescore:  # no report yet (e.g. scoring interrupted): settings from the synth calls themselves
            pst = saved_settings(run_dir)
            source = {"kind": "chatterbox", "ckpt": rel(pst["ckpt"]) if pst else None,
                      "ckpt_resolved": pst["ckpt"] if pst else None, "settings": pst, "rescored": True}
        else:
            source = {"kind": "wavs", "dir": rel(args.wavs) if args.wavs else None,
                      "set_dirs": {k: rel(d) for k, d in wav_dirs.items()}}
        if args.rescore:  # reuse the synth metadata (RTF, probe) of the original run
            for k in texts:
                calls = sorted((run_dir / "synth").glob(f"{k}-p*" if k == "long" else k))
                meta["calls"][k] = [read_jsonl(c / "results.jsonl") for c in calls if (c / "results.jsonl").is_file()]
            for p in sorted((run_dir / "synth").glob("probe-s*")):
                meta["probe"][int(p.name.split("-s")[1])] = read_jsonl(p / "results.jsonl")
    wav_dirs = {k: d for k, d in wav_dirs.items() if has_wavs(d)}
    if not wav_dirs:
        raise SystemExit("nothing to score: no NN.wav found")
    settings = source.get("settings") or {}
    lead_added = settings.get("lead_ms", 0.0) / 1000 if source["kind"] == "chatterbox" else 0.0

    print(f"[suite] scoring on CPU ({args.stt_compute}, {args.stt_threads} threads): "
          + ", ".join(f"{k}={rel(d)}" for k, d in wav_dirs.items()), flush=True)
    t0 = time.time()
    scorer = Scorer(args.stt_model, args.stt_compute, args.stt_threads, run_dir / "stt_cache.json")
    own = synth_texts(run_dir, texts, settings) if source["kind"] == "chatterbox" else {}
    sets: dict = {}
    for name, d in wav_dirs.items():
        rows = []
        for i, raw in enumerate(texts[name]):
            p = d / f"{i:02d}.wav"
            if not p.is_file():
                continue
            spoken = (own.get(name) or [None] * len(texts[name]))[i] or normalize(raw)
            r = {"key": f"{SETS[name][0]}{i:02d}", **scorer.clip(p, spoken, lead_added)}
            rows.append(r)
            print(f"[suite]   {r['key']} wer {r['wer']:.3f} {r['audio_s']:.1f}s syl/s {r.get('syl_per_s')} onset {r.get('onset_ratio')}", flush=True)
        sets[name] = {**set_summary(rows, scorer), "dir": rel(d), "missing": len(texts[name]) - len(rows), "rows": rows}
        scorer.save()

    probe = None
    if meta.get("probe"):
        mn = min_s_per_char()
        prow = []
        for seed, rows in meta["probe"].items():
            for r in rows:
                wav = run_dir / "synth" / f"probe-s{seed}" / "arif" / f"{r['index']:02d}.wav"
                sc = scorer.clip(wav, r["text"]) if wav.is_file() else {}
                prow.append({"seed": seed, "index": r["index"], "audio_s": r["audio_s"], "chars": len(r["text"]),
                             "early_stop": r["audio_s"] < mn * len(r["text"]), "wer": sc.get("wer"), "hyp": sc.get("hyp"),
                             "synth_s": r["synth_s"]})
        n_es = sum(r["early_stop"] for r in prow)
        probe = {"n": len(prow), "early_stops": n_es, "rate_pct": round(100 * n_es / len(prow), 1) if prow else None,
                 "per_seed": {str(s): f"{sum(r['early_stop'] for r in prow if r['seed'] == s)}/{sum(1 for r in prow if r['seed'] == s)}"
                              for s in meta["probe"]},
                 "min_s_per_char": mn, "wer_mean": mean(r["wer"] for r in prow), "rtf": rtf_of(list(meta["probe"].values())),
                 "repetition_guard": settings.get("repetition_guard"), "rows": prow}
    scorer.save()
    score_s = time.time() - t0
    print(f"[suite] scored in {score_s:.0f} s ({scorer.hits} STT cache hits)", flush=True)

    calls = [c for k in ("test", "dialogue", "long") for c in meta.get("calls", {}).get(k, [])]
    rtf, rtf_device = (rtf_of(calls), None) if calls else source_rtf(wav_dirs)
    td = [r for k in ("test", "dialogue") if k in sets for r in sets[k]["rows"]] or [r for a in sets.values() for r in a["rows"]]
    summary = {f"{k}_wer": sets[k]["wer_mean"] if k in sets else None for k in ("test", "dialogue", "long")}
    summary.update({"raw_early_stop_pct": probe["rate_pct"] if probe else None,
                    "raw_early_stop_per_seed": {str(sd): round(100 * sum(r["early_stop"] for r in probe["rows"] if r["seed"] == sd)
                                                               / max(1, sum(1 for r in probe["rows"] if r["seed"] == sd)), 1)
                                                for sd in meta["probe"]} if probe else None,
                    "rtf": rtf, "rtf_device": rtf_device,
                    **{k: median(r.get(k) for r in td) for k in ("syl_per_s", "pause_ratio", "f0_range_st", "f0_range_oc_st",
                                                                 "octave_jump_share", "onset_ratio", "lead_s")},
                    "short_outputs": sum(a["short_outputs"] for a in sets.values())})
    takes = [r for c in calls for r in c if "attempts" in r]  # synth_local logs takes per sentence (since 2026-10-14)
    if takes:
        summary["retry_runs"] = {"sentences": len(takes), "takes": sum(r["attempts"] for r in takes),
                                 "early_stop_takes": sum(r.get("early_stops", 0) for r in takes),
                                 "takes_per_sentence": round(sum(r["attempts"] for r in takes) / len(takes), 2)}
        if settings.get("best_of", 1) == 1:  # one take per seed until complete: first take failed <=> early_stops >= 1
            first = sum(r.get("early_stops", 0) >= 1 for r in takes)
            summary["retry_runs"]["first_take_early_stop_pct"] = round(100 * first / len(takes), 1)
    notes = args.note or ""
    if not notes and args.rescore and prev is not None and source["kind"] != "chatterbox":
        notes = prev.get("notes", "")
    if not notes:
        if source["kind"] == "chatterbox" and settings:
            notes = (f"{settings.get('profile')}: {Path(settings.get('ckpt', '?')).name} ex{settings.get('exaggeration')} "
                     f"cfg{settings.get('cfg_weight')} T{settings.get('temperature')} tempo{settings.get('tempo')} "
                     f"best-of{settings.get('best_of')} retries{settings.get('retries')} guard {settings.get('repetition_guard')}"
                     + (f" lead {settings['lead_ms']:.0f} ms" if settings.get("lead_ms") else "")
                     + f", long: {settings.get('chunker')} chunker <= {settings.get('max_chunk_words')} words"
                     + "".join(f" {a}" for a in settings.get("synth_args") or []))
        else:
            dirs = {rel(d.parent if d.name == SETS[k][1] else d) for k, d in wav_dirs.items()}
            notes = f"pre-synthesised: {', '.join(sorted(dirs))}" + ("" if "long" in sets else " (no long set)")
    if smoke:
        notes += f" [limit {args.limit}]"
    rep = {"name": args.name, "date": dt.date.today().isoformat(), "created": dt.datetime.now().isoformat(timespec="seconds"),
           "source": source, "notes": notes, "summary": summary, "targets": TARGETS,
           "stt": {"model": rel(args.stt_model), "compute_type": args.stt_compute, "beam_size": 5, "word_timestamps": True},
           "code": code_hashes(), "code_at_synthesis": synth_code(run_dir),
           "sets": sets, "probe": probe, "long_chunks": meta.get("chunks") or (prev or {}).get("long_chunks"),
           "timing": {"synthesis": synth_timing(run_dir) if source["kind"] == "chatterbox" else None, "score_s": round(score_s, 1)},
           "register": register}
    if register:
        rep["ab"] = ab_publish(args, args.name, ab_mode, wav_dirs)
    write_atomic(run_dir / "report.json", json.dumps(rep, ensure_ascii=False, indent=1))
    write_atomic(run_dir / "report.md", report_md(rep))
    if not (args.no_leaderboard or smoke):
        upsert_leaderboard(out_root / "leaderboard.md", leaderboard_row(rep))
    print(f"[suite] {rel(run_dir / 'report.md')}\n{leaderboard_row(rep)}", flush=True)
    return rep


# ------------------------------------------------------------------------------------------------ self-test
def self_test() -> None:
    import unittest  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    def wav(path: Path, seconds: float, sr: int = 24000) -> None:
        import soundfile as sf  # noqa: PLC0415

        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, np.full(int(sr * seconds), 0.1, dtype="float32"), sr)

    def fake_lock_script(d: Path) -> tuple[Path, Path]:
        """A copy of with_mps_lock.sh on a scratch lock file (the real machine-wide lock is never touched)."""
        lock_file, script = d / "mps.lock", d / "fake_lock.py"
        script.write_text(f"#!{sys.executable}\nimport fcntl, subprocess, sys\nf = open({str(lock_file)!r}, 'w')\n"
                          "fcntl.flock(f, fcntl.LOCK_EX)\nsys.exit(subprocess.call(sys.argv[1:]))\n", encoding="utf-8")
        script.chmod(0o755)
        return script, lock_file

    class T(unittest.TestCase):
        def test_legacy_chunker_frozen(self):
            p = ("Üzr istəyirəm ki, sizi bir az gözlətdim, bu gün zənglər həqiqətən çoxdur. Müraciətinizi qeydə aldım, texniki "
                 "komandamız problemi araşdıracaq və iki iş günü ərzində sizinlə özü əlaqə saxlayacaq.")
            c = legacy_chunks(p)
            self.assertEqual(c[0], "Üzr istəyirəm ki, sizi bir az gözlətdim, bu gün zənglər həqiqətən çoxdur.")
            self.assertTrue(all(len(x.split()) <= 14 for x in c))
            self.assertEqual(" ".join(c).replace(",", "").split(), p.replace(",", "").split())
            self.assertEqual(legacy_chunks("Salam — necəsiniz?"), ["Salam , necəsiniz?"])
            passages = read_lines(CB / "long_sentences.txt")
            for passage in passages:
                self.assertTrue(all(len(x.split()) <= 14 for x in legacy_chunks(passage)))
            # the v4-ex05 baseline row (2026-10-14) was made from exactly this plan: 26 chunks in calls of 9/9/8
            plan = plan_long(passages, "legacy", 14, 0.3, 0.3)
            self.assertEqual([len(p) for p in split_even(plan, MAX_PER_CALL)], [9, 9, 8])
            self.assertTrue(all(g == 0.3 for _, _, g in plan))
            base = SUITE / "chatterbox-v4-ex05" / "synth"
            if (base / "long-p0" / "sentences.txt").is_file():
                made = [l for k in range(3) for l in read_lines(base / f"long-p{k}" / "sentences.txt")]
                self.assertEqual(made, [c for _, c, _ in plan])

        def test_product_chunker_is_rerank_plan_chunks(self):
            from rerank import plan_chunks  # noqa: PLC0415

            passages = read_lines(CB / "long_sentences.txt")
            plan = plan_long(passages, "product", 14, 0.3, 0.15)
            want = [[p, c, g] for p, t in enumerate(passages) for c, g in plan_chunks(t, max_words=14, sent_pause=0.3, clause_pause=0.15)]
            self.assertEqual(plan, want)
            self.assertNotEqual([c for _, c, _ in plan], [c for _, c, _ in plan_long(passages, "legacy", 14, 0.3, 0.3)])

        def test_split_even(self):
            self.assertEqual([len(x) for x in split_even(list(range(25)), 12)], [9, 8, 8])
            self.assertEqual([len(x) for x in split_even(list(range(10)), 12)], [10])
            self.assertEqual(split_even([], 12), [])

        def test_words_matches_synth_local(self):
            self.assertEqual(words("Sifarişiniz sabah saat 11:00-da çatdırılacaq."), words(normalize("Sifarişiniz sabah saat 11:00-da çatdırılacaq.")))
            self.assertNotIn(",", words("Salam, necəsiniz?"))

        def test_rtf_drops_warmup(self):
            calls = [[{"synth_s": 30, "audio_s": 3}, {"synth_s": 10, "audio_s": 5}, {"synth_s": 10, "audio_s": 5}]]
            self.assertEqual(rtf_of(calls), 2.0)
            self.assertEqual(rtf_of([[{"synth_s": 6, "audio_s": 3}]]), 2.0)

        def test_source_rtf_only_scored_rows(self):
            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                rows = [{"list": "test_sentences", "lora": True, "file": "/x/test_sentences/00.wav", "synth_seconds": 30, "audio_seconds": 3, "rtf": 10},
                        {"list": "test_sentences", "lora": True, "file": "/x/test_sentences/01.wav", "synth_seconds": 6, "audio_seconds": 4, "rtf": 1.5},
                        {"list": "test_sentences", "lora": False, "file": "/x/test_sentences-base/00.wav", "synth_seconds": 50, "audio_seconds": 5, "rtf": 10},
                        {"list": "dialogue_sentences", "lora": True, "file": "/x/dialogue_sentences/00.wav", "synth_seconds": 4, "audio_seconds": 4, "rtf": 1.0}]
                (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
                (d / "summary.json").write_text(json.dumps({"gpu": "NVIDIA A100-SXM4-40GB, 40960 MiB"}))
                for s in ("test_sentences", "dialogue_sentences"):
                    wav(d / s / "00.wav", 0.1)
                rtf, dev = source_rtf({"test": d / "test_sentences", "dialogue": d / "dialogue_sentences"})
                self.assertEqual((rtf, dev), (round(10 / 8, 3), "A100-SXM4-40GB"))  # warm-up and base-model rows out
                legacy = d / "legacy"
                (legacy / "arif").mkdir(parents=True)
                (legacy / "results.jsonl").write_text("".join(json.dumps({"ref": r, "synth_s": s, "audio_s": 2}) + "\n"
                                                              for r, s in (("arif", 20), ("arif", 4), ("spk", 9), ("arif", 6))))
                self.assertEqual(source_rtf({"test": legacy / "arif"})[0], 2.5)

        def test_onset_metrics(self):
            sr = 16000
            y = np.concatenate([np.zeros(sr // 2), 0.3 * np.sin(np.linspace(0, 2000, sr * 3))]).astype("float32")
            wl = [("salam", 0.0, 0.9), ("necə", 0.9, 1.4), ("sən", 1.4, 1.7), ("bu", 1.7, 1.8), ("gün", 1.8, 1.95),
                  ("yaxşı", 1.95, 2.2), ("hava", 2.2, 2.5)]
            m = onset_metrics(y, sr, wl)
            self.assertAlmostEqual(m["lead_s"], 0.5, delta=0.03)
            self.assertAlmostEqual(m["onset_syl_per_s"], 5 / 1.2, delta=0.15)   # t0 = max(word start 0.0, lead 0.5)
            self.assertLess(m["onset_ratio"], 1)

        def test_f0_octave_correction(self):
            import soundfile as sf  # noqa: PLC0415

            sr, t = 16000, np.arange(int(16000 * 0.4)) / 16000
            tone = lambda f: sum(np.sin(2 * np.pi * f * k * t) / k for k in (1, 2, 3)).astype("float32") * 0.2  # noqa: E731
            y = np.concatenate([tone(140), tone(150), tone(70), tone(145), tone(160)])  # one segment an octave down
            with tempfile.TemporaryDirectory() as d:
                sf.write(Path(d) / "x.wav", y, sr)
                m = f0_octave_corrected(str(Path(d) / "x.wav"))
            self.assertGreater(m["octave_jump_share"], 0.1)
            self.assertLess(m["f0_range_oc_st"], 4)

        def test_leaderboard_upsert(self):
            with tempfile.TemporaryDirectory() as d:
                lb = Path(d) / "leaderboard.md"
                rep = {"name": "x", "date": "2026-10-14", "notes": "a|b", "summary": {"test_wer": 0.05, "raw_early_stop_pct": 25.0, "rtf": 2.5}}
                upsert_leaderboard(lb, leaderboard_row(rep))
                rep["summary"]["test_wer"] = 0.04
                upsert_leaderboard(lb, leaderboard_row(rep))
                upsert_leaderboard(lb, leaderboard_row({**rep, "name": "y"}))
                rows = [l for l in lb.read_text().splitlines() if l.startswith("| x") or l.startswith("| y")]
                self.assertEqual(len(rows), 2)
                self.assertIn("0.040", rows[0])
                rep["summary"]["test_wer"] = 0.03  # replaced in place: x stays above y
                upsert_leaderboard(lb, leaderboard_row(rep))
                rows = [l for l in lb.read_text().splitlines() if l.startswith("| x") or l.startswith("| y")]
                self.assertEqual([r.split("|")[1].strip() for r in rows], ["x", "y"])
                self.assertIn("0.030", rows[0])
                self.assertEqual(rows[0].count("|"), 13)
                self.assertIn("| 25 |", rows[0])
                rep["summary"]["raw_early_stop_per_seed"] = {"0": 30.0, "1": 90.0}
                self.assertIn("| 25 (s0 30 / s1 90) |", leaderboard_row(rep))

        def _args(self, profile: str, **kw):
            base = dict(ckpt=str(ROOT), ref=str(REF), language_token="az", exaggeration=0.5, cfg_weight=0.5, temperature=0.8,
                        tempo=1.0, device="auto", synth_arg=[], retries=4, seed=0, max_chunk_words=14, probe_seeds=[0, 1],
                        profile=profile, best_of=None, repetition_guard=None, chunker=None, lead_ms=None, fade_ms=None,
                        sent_pause=None, clause_pause=None, no_early_accept=False, stt_model=str(STT_MODEL))
            return argparse.Namespace(**{**base, **kw})

        def test_profile_flags(self):
            b = settings_from_args(self._args("baseline"))
            f = synth_flags(b, 0)
            for pair in (("--best-of", "1"), ("--repetition-guard", "upstream"), ("--lead-ms", "0"), ("--retries", "4")):
                self.assertEqual(f[f.index(pair[0]) + 1], pair[1])
            self.assertNotIn("--stt-model", f)
            p = settings_from_args(self._args("product"))
            f = synth_flags(p, 0)
            self.assertEqual(f[f.index("--best-of") + 1], "3")
            self.assertEqual(f[f.index("--repetition-guard") + 1], "relaxed")
            self.assertIn("--early-accept", f)
            self.assertIn("--reuse-rerank-stt", f)
            self.assertEqual(f[f.index("--stt-model") + 1], str(STT_MODEL.resolve()))
            probe = synth_flags(p, 1, probe=True)
            self.assertEqual([probe[probe.index(k) + 1] for k in ("--best-of", "--retries", "--seed", "--repetition-guard", "--lead-ms")],
                             ["1", "0", "1", "relaxed", "0"])
            self.assertFalse({"--early-accept", "--stt-model", "--reuse-rerank-stt"} & set(probe))
            self.assertEqual(bad_synth_args(["--best-of=3", "--lead-ms", "150", "--repetition-penalty=1.3", "--keep-candidates"]),
                             ["--best-of=3", "--lead-ms"])
            old = normalise_settings({"ckpt": "x", "join_pause_s": 0.3, "retries": 4})
            self.assertEqual((old["profile"], old["best_of"], old["repetition_guard"], old["sent_pause_s"], old["clause_pause_s"]),
                             ("baseline", 1, "upstream", 0.3, 0.3))

        def test_names(self):
            for good in ("chatterbox-v4-ex05", "voxcpm2.full", "A1_b"):
                self.assertTrue(valid_name(good))
            for bad in (".", "..", "-x", "a/b", "", ".hidden"):
                self.assertFalse(valid_name(bad))

        def _synthesise_mocked(self, profile: str):
            import soundfile as sf  # noqa: PLC0415

            calls = []

            def fake_call(sentences, out, flags, *, held, force=False):
                calls.append((out.name, len(sentences), flags, held))
                (out / "arif").mkdir(parents=True, exist_ok=True)
                (out / "sentences.txt").write_text("\n".join(sentences) + "\n", encoding="utf-8")
                rows = []
                for i, t in enumerate(sentences):
                    sf.write(out / "arif" / f"{i:02d}.wav", np.full(2400 * (i + 1), 0.1, dtype="float32"), 24000)
                    rows.append({"index": i, "text": normalize(t), "audio_s": 0.1 * (i + 1), "synth_s": 0.2 * (i + 1)})
                (out / "results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
                return rows

            texts = load_texts(["test", "dialogue", "long"], None)
            st = settings_from_args(self._args(profile))
            real = globals()["synth_call"]
            globals()["synth_call"] = fake_call
            d = tempfile.mkdtemp()
            try:
                meta = synthesise(st, texts, Path(d), held=False)
            finally:
                globals()["synth_call"] = real
            return Path(d), texts, st, meta, calls

        def test_synthesise_baseline_mocked(self):
            """synthesise() with synth_call mocked (no GPU): canonical layout, long joins, probe calls, saved plan."""
            import soundfile as sf  # noqa: PLC0415

            d, texts, st, meta, calls = self._synthesise_mocked("baseline")
            try:
                self.assertEqual(len(list((d / "test_sentences").glob("*.wav"))), 10)
                self.assertEqual(len(list((d / "long_sentences").glob("*.wav"))), 8)
                self.assertEqual((d / "test_sentences" / "03.wav").read_bytes(), (d / "synth" / "test" / "arif" / "03.wav").read_bytes())
                n_chunks = meta["chunks"]["n"]
                self.assertEqual(sum(meta["chunks"]["per_passage"]), n_chunks)
                longs = [c for c in calls if c[0].startswith("long-p")]
                self.assertTrue(all(c[1] <= MAX_PER_CALL for c in longs))
                self.assertEqual(sum(c[1] for c in longs), n_chunks)
                probes = [(c[0], c[2][c[2].index("--seed") + 1], c[2][c[2].index("--retries") + 1]) for c in calls if c[0].startswith("probe")]
                self.assertEqual(probes, [("probe-s0", "0", "0"), ("probe-s1", "1", "0")])
                k = meta["chunks"]["per_passage"][0]  # passage 0 = its chunks joined with 0.3 s pauses, no fades
                y, sr = sf.read(d / "long_sentences" / "00.wav")
                self.assertEqual(len(y), sum(2400 * (i + 1) for i in range(k)) + (k - 1) * int(0.3 * sr))
                spoken = synth_texts(d, texts)
                self.assertEqual(spoken["test"][2], normalize(texts["test"][2]))
                self.assertEqual(spoken["long"][3], " ".join(normalize(c) for c in legacy_chunks(texts["long"][3])))
                self.assertEqual(words(spoken["long"][3]), words(texts["long"][3]))
                # a run without the saved plan (made before 2026-10-14 evening) is re-planned and checked ...
                (d / "synth" / "long_plan.json").unlink()
                self.assertEqual(synth_texts(d, texts)["long"], spoken["long"])
                # ... and a plan that does not reproduce the calls' sentences is not used
                (d / "synth" / "long-p1" / "sentences.txt").write_text("something else\n", encoding="utf-8")
                self.assertNotIn("long", synth_texts(d, texts))
            finally:
                shutil.rmtree(d)

        def test_synthesise_product_mocked(self):
            import soundfile as sf  # noqa: PLC0415

            from rerank import plan_chunks  # noqa: PLC0415

            d, texts, st, meta, calls = self._synthesise_mocked("product")
            try:
                plan = read_json(d / "synth" / "long_plan.json")
                self.assertEqual(plan["chunker"], "product")
                p2 = plan_chunks(texts["long"][2], max_words=14, sent_pause=0.3, clause_pause=0.15)
                self.assertEqual([c for p, c, _ in plan["chunks"] if p == 2], [c for c, _ in p2])
                # clip = 200 ms lead-in + chunks + tts_say gaps; the 'short' check does not count the lead-in
                located = [(p, g) for p, _, g in plan["chunks"]]
                idx = [j for n in plan["calls"] for j in range(n)]
                mine = [(idx[i], located[i][1]) for i in range(len(located)) if located[i][0] == 2]
                y, sr = sf.read(d / "long_sentences" / "02.wav")
                want = int(0.2 * sr) + sum(2400 * (j + 1) for j, _ in mine) + sum(int(sr * g) for _, g in mine[:-1])
                self.assertEqual(len(y), want)
                self.assertEqual(saved_settings(d)["profile"], "product")
                y, sr = sf.read(d / "test_sentences" / "00.wav")
                self.assertEqual(len(y), int(0.2 * sr) + 2400)
                self.assertTrue(all("--early-accept" in c[2] for c in calls if not c[0].startswith("probe")))
            finally:
                shutil.rmtree(d)

        def test_lock_reused_under_caller(self):
            """The suite started under with_mps_lock.sh must not take the lock again (flock is not re-entrant)."""
            held_env = os.environ.pop("AZCALL_MPS_LOCK_HELD", None)
            self.addCleanup(lambda: held_env is not None and os.environ.__setitem__("AZCALL_MPS_LOCK_HELD", held_env))
            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                script, lock_file = fake_lock_script(d)
                env = {k: v for k, v in os.environ.items() if k != "AZCALL_MPS_LOCK_HELD"}
                child = (f"import importlib.util, subprocess, sys\nfrom pathlib import Path\n"
                         f"spec = importlib.util.spec_from_file_location('suite', {str(Path(__file__).resolve())!r})\n"
                         "s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)\n"
                         f"s.LOCK, s.LOCK_FILE = Path({str(script)!r}), Path({str(lock_file)!r})\n"
                         "held = s.lock_held_by_ancestor()\n"
                         "r = subprocess.run(s.locked([sys.executable, '-c', 'print(\"inner ran\")'], held), capture_output=True, text=True, timeout=20)\n"
                         "print('held', held, r.stdout.strip())\n")
                t0 = time.time()
                r = subprocess.run([str(script), sys.executable, "-c", child], capture_output=True, text=True, timeout=60, env=env)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertIn("held True inner ran", r.stdout)
                self.assertLess(time.time() - t0, 30)
                # not under the lock: the suite takes it itself (free lock -> no ancestor check needed)
                self.assertFalse(lock_held_by_ancestor(lock_file))
                self.assertEqual(locked(["x"], False)[1:], ["x"])
                # held by an unrelated process: not ours -> wait for it like everybody else
                other = subprocess.Popen([str(script), "/bin/sleep", "5"], env=env)
                try:
                    time.sleep(1.0)
                    self.assertFalse(lock_held_by_ancestor(lock_file))
                finally:
                    other.kill()
                    other.wait()

        def test_build_ab_registry(self):
            mod = build_ab_module()
            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                for s in ("full/t", "full/d", "mine/t"):
                    for i in range(5 if s == "mine/t" else 10):
                        wav(d / s / f"{i:02d}.wav", 0.1)
                saved = dict(mod.SETS), dict(mod.LONG)
                mod.SETS["zz-empty"] = (d / "nope", d / "nope")
                mod.SETS["zz-full"] = (d / "full" / "t", d / "full" / "d")
                try:
                    reg = d / "registry.json"
                    reg.write_text(json.dumps({"zz-empty": {"t": str(d / "full" / "t")}, "zz-full": {"t": str(d / "mine" / "t")},
                                               "bad-null": None, "bad-list": ["x"], "bad-key": {"x": "y"},
                                               "new": {"t": str(d / "full" / "t"), "d": str(d / "full" / "d"), "l": None}}))
                    src = mod.sources(reg)
                    self.assertEqual(src["zz-empty"][0], d / "full" / "t")          # empty hard-coded entry -> registry
                    self.assertEqual(src["zz-full"][0], d / "full" / "t")           # hard-coded with clips wins
                    self.assertFalse({"bad-null", "bad-list", "bad-key"} & set(src))
                    built = mod.build(reg)["systems"]
                    self.assertEqual(len(built["new"]), 20)
                    self.assertEqual(len(built["zz-empty"]), 10)
                    reg.write_text("{not json")
                    with self.assertRaises(SystemExit):
                        mod.sources(reg)
                    # the suite's pre-check: refuse a hard-coded name with other clips before any synthesis
                    reg = d / "empty-registry.json"
                    self.assertEqual(ab_precheck("brand-new", None, reg), "registry")
                    self.assertEqual(ab_precheck("brand-new", {"test": d / "mine" / "t"}, reg), "registry")
                    self.assertEqual(ab_precheck("zz-empty", None, reg), "registry")
                    self.assertEqual(ab_precheck("zz-full", {"test": d / "full" / "t", "dialogue": d / "full" / "d"}, reg), "hardcoded")
                    self.assertEqual(ab_precheck("zz-full", {"test": d / "full" / "t"}, reg), "hardcoded")
                    # the same clips under a new name (legacy dirs scored for the leaderboard) are not registered twice
                    self.assertEqual(ab_precheck("zz-copy", {"test": d / "full" / "t", "dialogue": d / "full" / "d"}, reg), "duplicate:zz-full")
                    with self.assertRaises(SystemExit):
                        ab_precheck("zz-full", None, reg)
                    with self.assertRaises(SystemExit):
                        ab_precheck("zz-full", {"test": d / "mine" / "t"}, reg)
                finally:
                    mod.SETS.clear()
                    mod.SETS.update(saved[0])
                    mod.LONG.clear()
                    mod.LONG.update(saved[1])
                self.assertIn("voxcpm2-pilot", mod.SETS)

        def test_registry_concurrent_writers(self):
            import threading  # noqa: PLC0415

            with tempfile.TemporaryDirectory() as d:
                reg = Path(d) / "registry.json"
                update_registry(reg, "sys-a", {"test": ROOT / "work" / "x" / "test_sentences", "long": ROOT / "work" / "x" / "long_sentences"})
                self.assertEqual(read_json(reg)["sys-a"], {"t": "work/x/test_sentences", "l": "work/x/long_sentences"})
                threads = [threading.Thread(target=update_registry, args=(reg, f"sys-{i}", {"dialogue": ROOT / "work" / str(i)}))
                           for i in range(12)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                self.assertEqual(len(read_json(reg)), 13)

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(T))
    sys.exit(0 if result.wasSuccessful() else 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", help="system name (leaderboard row, A/B system, work/tts-eval/suite/<name>/)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--ckpt", help="Chatterbox T3 checkpoint dir -> synthesise + score")
    src.add_argument("--wavs", help="dir with {test,dialogue,long}_sentences/NN.wav -> score only")
    src.add_argument("--rescore", action="store_true", help="score work/tts-eval/suite/<name>/ again, no synthesis")
    src.add_argument("--self-test", action="store_true", help="run the unit tests and exit")
    ap.add_argument("--set-dir", action="append", default=[], help="test|dialogue|long=DIR (NN.wav) override for --wavs")
    ap.add_argument("--sets", default="test,dialogue,long", help="comma list of test,dialogue,long")
    ap.add_argument("--profile", choices=sorted(PROFILES), default="baseline", help="Chatterbox synthesis protocol (see above)")
    ap.add_argument("--ref", default=str(REF))
    ap.add_argument("--language-token", default="az")
    ap.add_argument("--exaggeration", type=float, default=0.5)
    ap.add_argument("--cfg-weight", type=float, default=0.5)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--tempo", type=float, default=1.0, help="1.0 = native pace (product); WSOLA slow-down lost the A/B")
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--best-of", type=int, help="override the profile (baseline 1, product 3; > 1 = STT-reranked takes)")
    ap.add_argument("--no-early-accept", action="store_true", help="product profile: always make all best-of takes")
    ap.add_argument("--repetition-guard", choices=["upstream", "relaxed"], help="override the profile (baseline upstream, product relaxed)")
    ap.add_argument("--chunker", choices=["legacy", "product"], help="long passages: override the profile's chunker")
    ap.add_argument("--lead-ms", type=float, help="silence before every clip (baseline 0, product 200)")
    ap.add_argument("--fade-ms", type=float, help="fade-in/out per take when clips are written (baseline 0, product 15)")
    ap.add_argument("--sent-pause", "--join-pause", dest="sent_pause", type=float, help="long passages: pause after a sentence (0.3)")
    ap.add_argument("--clause-pause", type=float, help="long passages: pause after a comma cut (baseline 0.3, product 0.15)")
    ap.add_argument("--max-chunk-words", type=int, default=14)
    ap.add_argument("--synth-arg", action="append", default=[],
                    help="extra synth_local.py argument, repeatable, e.g. --synth-arg=--repetition-penalty=1.3 "
                         "(flags the suite sets itself are refused: use --profile/--best-of/--lead-ms/...)")
    ap.add_argument("--probe-seeds", default="0,1", help="raw early-stop probe seeds ('' = no probe)")
    ap.add_argument("--resynth", action="store_true", help="synthesise again even when finished calls with the same flags exist")
    ap.add_argument("--limit", type=int, help="first N lines per set: smoke test in <name>.limitN/, no leaderboard/A/B")
    ap.add_argument("--stt-model", default=str(STT_MODEL))
    ap.add_argument("--stt-compute", default="float32", help="float32 reproduces synth_local.py's WER exactly; int8 differs")
    ap.add_argument("--stt-threads", type=int, default=6)
    ap.add_argument("--out-root", default=str(SUITE))
    ap.add_argument("--registry", default=str(REGISTRY), help="A/B registry; build_ab.py writes systems.json next to it")
    ap.add_argument("--note", help="free text for the leaderboard notes column")
    ap.add_argument("--no-register", action="store_true", help="do not add the run to the A/B")
    ap.add_argument("--no-build-ab", action="store_true", help="register but do not rebuild systems.json")
    ap.add_argument("--no-leaderboard", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    if not args.name or not (args.ckpt or args.wavs or args.rescore or args.set_dir):
        ap.error("--name and one of --ckpt / --wavs / --set-dir / --rescore are required")
    if args.set_dir and (args.ckpt or args.rescore or any("=" not in d or d.split("=")[0] not in SETS for d in args.set_dir)):
        ap.error("--set-dir test|dialogue|long=DIR, only with --wavs or alone")
    if not valid_name(args.name):
        ap.error("--name: starts with a letter or digit; letters, digits, . _ - only")
    if bad_synth_args(args.synth_arg):
        ap.error(f"--synth-arg {' '.join(bad_synth_args(args.synth_arg))}: the suite sets this flag itself "
                 "(use --profile, --best-of, --lead-ms, --repetition-guard, --retries, --seed, --tempo, ...)")
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be >= 1")
    args.sets = [s for s in args.sets.split(",") if s]
    if not args.sets or any(s not in SETS for s in args.sets):
        ap.error(f"--sets: choose from {','.join(SETS)}")
    args.probe_seeds = [int(s) for s in args.probe_seeds.split(",") if s.strip()]
    run(args)


if __name__ == "__main__":
    main()
