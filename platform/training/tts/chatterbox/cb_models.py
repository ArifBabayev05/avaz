"""Shared helpers for the Chatterbox Multilingual pipeline: base-model files, the optional [az] language token,
and loading an engine with a fine-tuned T3 on cuda / mps / cpu. Imported by precompute_tokens.py, train_t3.py, synth_local.py,
rerank.py, gen_candidates.py, tools/live-agent and tools/tts-server. load_engine() also installs the chatterbox 0.1.7 fixes
every product path shares: the attention-hook leak (fix_alignment_hook_leak), the short-text analyzer crash and the
repetition guard (set_repetition_guard), and the dotless-ı first letter (fix_punc_norm_case / chatterbox_text; off unless
AZCALL_CB_FIX_DOTLESS_I=1, see dotless_i_fix_default).
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

REPO_ID = "ResembleAI/chatterbox"
T3_FILE = "t3_mtl23ls_v2.safetensors"  # the Uzbek precedent's base; chatterbox-tts 0.1.7 from_local() hardcodes this name
TOKENIZER_FILE = "grapheme_mtl_merged_expanded_v1.json"
BASE_FILES = ["ve.pt", "s3gen.pt", T3_FILE, TOKENIZER_FILE, "conds.pt", "Cangjie5_TC.json"]
SPARE_TOKEN = "[PLACEHOLDER55]"  # unused slot in the 2454-token vocab that becomes [az]; no embedding resize needed


def resolve_model_dir(model_dir: str | None) -> Path:
    """Local dir with the base files, or the HF cache snapshot (downloads what is missing)."""
    if model_dir and all((Path(model_dir) / f).exists() for f in BASE_FILES):
        return Path(model_dir)
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    return Path(snapshot_download(REPO_ID, allow_patterns=BASE_FILES, local_dir=model_dir))


def tokenizer_json(base_dir: Path, language_token: str, out_dir: Path) -> Path:
    """Tokenizer file to use: the stock one for an existing tag (tr), or a copy with SPARE_TOKEN renamed to [az]."""
    src = base_dir / TOKENIZER_FILE
    tag = f"[{language_token}]"
    data = json.loads(src.read_text(encoding="utf-8"))
    if tag in data["model"]["vocab"]:
        return src
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / TOKENIZER_FILE
    if dst.exists() and tag in json.loads(dst.read_text(encoding="utf-8"))["model"]["vocab"]:
        return dst
    vocab = data["model"]["vocab"]
    vocab[tag] = vocab.pop(SPARE_TOKEN)
    for added in data.get("added_tokens", []):
        if added["content"] == SPARE_TOKEN:
            added["content"] = tag
    dst.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    cangjie = base_dir / "Cangjie5_TC.json"
    if cangjie.exists():
        shutil.copy(cangjie, out_dir / cangjie.name)
    return dst


def token_ids(tokenizer_path: Path, *tokens: str) -> list[int]:
    vocab = json.loads(Path(tokenizer_path).read_text(encoding="utf-8"))["model"]["vocab"]
    return [vocab[t] for t in tokens]


def pick_device(requested: str = "auto") -> str:
    import torch  # noqa: PLC0415

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def allow_language(language_token: str) -> None:
    """generate() validates language_id against SUPPORTED_LANGUAGES; register az so the [az] tag can be used."""
    from chatterbox import mtl_tts  # noqa: PLC0415

    mtl_tts.SUPPORTED_LANGUAGES.setdefault(language_token, language_token)


def load_t3_state(path: Path) -> dict:
    """T3 weights from best/<T3_FILE> or from an HF Trainer checkpoint (model.safetensors with a 't3.' prefix)."""
    from safetensors.torch import load_file  # noqa: PLC0415

    path = Path(path)
    if path.is_dir():
        candidates = [path / T3_FILE, path / "model.safetensors"]
        path = next(p for p in candidates if p.exists())
    state = load_file(str(path))
    if "model" in state:
        state = state["model"][0]
    return {k.removeprefix("t3."): v for k, v in state.items() if not k.startswith(("s3gen.", "ve."))}


def _ensure_watermarker() -> None:
    """resemble-perth leaves PerthImplicitWatermarker = None when its deps fail (Python 3.14 / macOS); the engine
    then crashes in __init__. Fall back to a pass-through so local evaluation works (Colab has the real one)."""
    import perth  # noqa: PLC0415

    if getattr(perth, "PerthImplicitWatermarker", None) is None:
        class _NoWatermark:
            def apply_watermark(self, wav, sample_rate=None, **_):
                return wav

        perth.PerthImplicitWatermarker = _NoWatermark


def load_engine(base_dir: Path, device: str, t3_path: Path | None = None, tokenizer_path: Path | None = None,
                language_token: str = "tr"):
    """ChatterboxMultilingualTTS with the base S3Gen/voice encoder and, optionally, a fine-tuned T3 + patched tokenizer."""
    import torch  # noqa: PLC0415
    from chatterbox.models.tokenizers import MTLTokenizer  # noqa: PLC0415
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # noqa: PLC0415

    allow_language(language_token)
    _ensure_watermarker()
    engine = ChatterboxMultilingualTTS.from_local(base_dir, device)
    if t3_path is not None:
        engine.t3.load_state_dict(load_t3_state(t3_path), strict=True)
        engine.t3.to(device).eval()
    if tokenizer_path is not None and Path(tokenizer_path) != base_dir / TOKENIZER_FILE:
        engine.tokenizer = MTLTokenizer(str(tokenizer_path))
    if device == "mps":
        torch.mps.empty_cache()
    fix_alignment_hook_leak()
    from chatterbox import mtl_tts  # noqa: PLC0415
    from chatterbox.models.t3.inference.alignment_stream_analyzer import AlignmentStreamAnalyzer  # noqa: PLC0415

    if getattr(AlignmentStreamAnalyzer, "_azcall_guard", None) is None:
        set_repetition_guard("upstream")  # stock behaviour + the short-text crash fix; keeps a guard set earlier
    if getattr(mtl_tts, "_azcall_punc_norm_fix", None) is None:
        fix_punc_norm_case(dotless_i_fix_default())  # keeps a choice made earlier (tools/tts-server's switch)
    return engine


FIX_DOTLESS_I_ENV = "AZCALL_CB_FIX_DOTLESS_I"


def dotless_i_fix_default() -> bool:
    """Whether a first letter ı is tokenised as ı (fix_punc_norm_case) on the product paths: env AZCALL_CB_FIX_DOTLESS_I,
    default OFF. Measured 2026-10-14 on v4 step 10000 (relaxed guard, 6 sentences starting with an ı-word x 3 seeds, STT
    read-back of the first word, work/tts-eval/wave2-wiring.md): with the fix the tokens are right but the ı-word was heard
    correctly in 2/18 takes and garbled in most others ("Stay yol", "Aldıran", "Azsız"); without it also 2/18 correct,
    and most takes say the word with i ("İslaq", "İlıq") - understandable, wrong vowel. The SFT tokens
    (precompute_tokens.py) went through chatterbox's punc_norm, so v4 never saw a text-initial ı token. Turn it on for a
    checkpoint trained with the fixed tokenisation."""
    return os.environ.get(FIX_DOTLESS_I_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def chatterbox_text(text: str) -> str:
    """The text to hand to engine.generate() / punc_norm() so its first letter is tokenised as written. chatterbox 0.1.7's
    punc_norm() upper-cases a lower-case first character and the tokenizer then lower-cases everything with str.lower(),
    which does not round-trip for dotless ı: "ıldırım" -> "Ildırım" -> "ildırım" (a chunk starting with ı, a lone "ı" or
    "ı hərfi" was read with i). A leading space is not lower-case, so punc_norm leaves the letter alone and its whitespace
    collapse removes the space again: the tokens are exactly those of "ıldırım." Every other text is returned unchanged."""
    first = text[:1]
    if first.islower() and first.upper().lower() != first:
        return " " + text
    return text


def _upstream_punc_norm():
    from chatterbox import mtl_tts  # noqa: PLC0415

    return getattr(mtl_tts, "_azcall_upstream_punc_norm", mtl_tts.punc_norm)


def punc_norm(text: str) -> str:
    """chatterbox's punc_norm() with the first letter kept as written (chatterbox_text): use this wherever chatterbox text
    is tokenised by hand (gen_candidates.sample_tokens). Identical to upstream for every text whose first letter survives
    upper().lower() - in the TTS alphabet everything but ı."""
    return _upstream_punc_norm()(chatterbox_text(text))


def punc_norm_fixed() -> bool:
    """Is the first-letter fix installed in this process (fix_punc_norm_case)? False before any engine was loaded."""
    from chatterbox import mtl_tts  # noqa: PLC0415

    return bool(getattr(mtl_tts, "_azcall_punc_norm_fix", False))


def _spoken_form(text: str) -> str:
    try:
        from az_tts_text import spoken_form  # noqa: PLC0415 - same directory, on sys.path for every caller
    except ImportError:
        import sys  # noqa: PLC0415

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from az_tts_text import spoken_form  # noqa: PLC0415
    return spoken_form(text)


def fix_punc_norm_case(enabled: bool = True) -> None:
    """Process-wide: engine.generate() looks punc_norm up in chatterbox.mtl_tts on every call, so this switches every
    generate() path (synth_local / tts_say, rerank, the live agent, tools/tts-server, gen_candidates) to cb_models.punc_norm
    (enabled) or back to chatterbox's own (disabled). load_engine() sets it from dotless_i_fix_default() unless a choice
    was made before. Training token precompute (precompute_tokens.py) imports chatterbox's punc_norm directly and is not
    affected."""
    from chatterbox import mtl_tts  # noqa: PLC0415

    upstream = _upstream_punc_norm()
    mtl_tts._azcall_upstream_punc_norm = upstream
    base = punc_norm if enabled else upstream

    def product_punc_norm(text: str) -> str:
        # Baku spoken forms of loanwords (az_tts_text.spoken_form, spoken_lexicon.tsv; AZCALL_TTS_RESPELL=0 disables):
        # every generate() path and gen_candidates tokenise through here, transcripts and STT scoring do not.
        return base(_spoken_form(text))

    mtl_tts.punc_norm = product_punc_norm
    mtl_tts._azcall_punc_norm_fix = bool(enabled)


def fix_alignment_hook_leak() -> None:
    """chatterbox 0.1.7 builds a new AlignmentStreamAnalyzer on every generate() call and each one adds three attention
    forward hooks that are never removed: after N takes every decoding step copies N attention maps to the CPU, so a
    long-lived engine (best-of-N, clip banks, the live agent) gets slower with every take. Each new analyzer now
    clears the stale hook on its layer first (only analyzer hooks live there; outputs are unchanged)."""
    from chatterbox.models.t3.inference.alignment_stream_analyzer import AlignmentStreamAnalyzer as Analyzer  # noqa: PLC0415

    if getattr(Analyzer, "_azcall_hook_fix", False):
        return
    original = Analyzer._add_attention_spy

    def _add_attention_spy(self, tfmr, buffer_idx, layer_idx, head_idx):
        tfmr.layers[layer_idx].self_attn._forward_hooks.clear()
        return original(self, tfmr, buffer_idx, layer_idx, head_idx)

    Analyzer._add_attention_spy = _add_attention_spy
    Analyzer._azcall_hook_fix = True


REPETITION_GUARDS = ("upstream", "relaxed")
SHORT_TEXT_TOKENS = 5  # upstream AlignmentStreamAnalyzer.step crashes on texts of <= 5 tokens (_short_text_safe)


def _token_id(next_token) -> int:
    import torch  # noqa: PLC0415

    return int(next_token.view(-1)[0].item()) if isinstance(next_token, torch.Tensor) else int(next_token)


def _short_text_safe(upstream_step):
    """chatterbox 0.1.7's AlignmentStreamAnalyzer.step raises IndexError ("max(): Expected reduction dim 1 to have
    non-zero size") as soon as a text of <= 5 tokens ([START] [az] ... [STOP]: ".", "ə", "Ə.") is aligned as complete:
    its alignment_repetition check reduces A[:, :-5], which then has no columns. That check means "attention went back
    to a token before the last five", which cannot happen in such a text, so for these texts the step is finished the
    way upstream would finish it with alignment_repetition=False (token-repetition and long-tail rules kept; upstream
    never suppresses EOS for texts this short). Texts of > 5 tokens go straight to upstream: outputs are unchanged."""
    import torch  # noqa: PLC0415

    def step(self, logits, next_token=None):
        i, j = self.text_tokens_slice
        if j - i > SHORT_TEXT_TOKENS:
            return upstream_step(self, logits, next_token=next_token)
        try:
            return upstream_step(self, logits, next_token=next_token)
        except IndexError:
            pass  # raised after upstream updated alignment / position / complete and before it touched the logits
        A = self.alignment
        long_tail = bool(self.complete and A[self.completed_at:, -3:].sum(dim=0).max() >= 5)
        if next_token is not None:
            self.generated_tokens = (self.generated_tokens + [_token_id(next_token)])[-8:]
        token_repetition = len(self.generated_tokens) >= 3 and len(set(self.generated_tokens[-2:])) == 1
        if long_tail or token_repetition:
            logits = -(2 ** 15) * torch.ones_like(logits)
            logits[..., self.eos_idx] = 2 ** 15
        self.curr_frame_pos += 1
        return logits

    return step


def set_repetition_guard(mode: str = "upstream", max_run: int = 25, after_complete_run: int = 3) -> None:
    """Which repeated-token rule may force EOS during T3 decoding (process-wide: patches AlignmentStreamAnalyzer.step).
    upstream: chatterbox 0.1.7's AlignmentStreamAnalyzer forces EOS as soon as the same speech token is sampled twice in
      a row - anywhere in the utterance. Silence/breath tokens repeat naturally, so a take that wants to begin with a
      short silence or to pause at a comma/"..." is cut off: every early stop in our raw-rate run (2026-10-14) was this
      rule ("forcing EOS token ... token_repetition=True", 0.14-0.9 s takes and a 2.9 s take cut at "..."), and the
      takes that survive are biased towards an instant, pause-less (rushed) start.
    relaxed: a repeated token forces EOS only (a) once the alignment says the text is complete AND the run has reached
      after_complete_run tokens (3; upstream's commented-out `self.complete and` variant would fire at a run of 2, so
      the tail of a take can differ by a few tokens: 13 of 14 takes that upstream completed were bit-identical under
      relaxed, one ended 0.16 s later) or (b) when a run reaches max_run tokens (25 = 1 s at 25 Hz: a stuck loop).
      The other analyzer rules (EOS suppressed until the end of the text, long tail, alignment repetition) are kept.
    Both modes include the short-text crash fix (_short_text_safe); load_engine() installs "upstream" when no guard
    was chosen yet, so every engine gets that fix. Texts of > 5 tokens decode exactly as chatterbox does in upstream."""
    import torch  # noqa: PLC0415
    from chatterbox.models.t3.inference.alignment_stream_analyzer import AlignmentStreamAnalyzer as Analyzer  # noqa: PLC0415

    if mode not in REPETITION_GUARDS:
        raise ValueError(f"repetition guard must be one of {REPETITION_GUARDS}, not {mode!r}")
    upstream_step = getattr(Analyzer, "_azcall_upstream_step", Analyzer.step)
    Analyzer._azcall_upstream_step = upstream_step
    safe_step = _short_text_safe(upstream_step)
    Analyzer._azcall_guard = mode
    if mode == "upstream":
        Analyzer.step = safe_step
        return

    def step(self, logits, next_token=None):
        if next_token is not None:
            token = _token_id(next_token)
            self._azcall_run = self.__dict__.get("_azcall_run", 0) + 1 if token == self.__dict__.get("_azcall_last") else 1
            self._azcall_last = token
        logits = safe_step(self, logits, next_token=None)  # no token -> the upstream 2x rule never fires
        run = self.__dict__.get("_azcall_run", 0)
        if run >= max_run or (self.complete and run >= after_complete_run):
            logits = -(2 ** 15) * torch.ones_like(logits)
            logits[..., self.eos_idx] = 2 ** 15
        return logits

    Analyzer.step = step


def change_tempo(wav, sr: int, tempo: float):
    """Slow down (tempo < 1) or speed up speech without changing pitch. WSOLA (audiotsm) keeps the voice clean;
    librosa's phase vocoder is the fallback. Measured on v2@2250: tempo 0.85 brings 7.5 syl/s down to the
    native 6.3 syl/s with WER unchanged (0.031 -> 0.038)."""
    import numpy as np  # noqa: PLC0415

    if abs(tempo - 1.0) < 1e-3:
        return wav
    x = np.asarray(wav, dtype=np.float32)
    try:
        from audiotsm import wsola  # noqa: PLC0415
        from audiotsm.io.array import ArrayReader, ArrayWriter  # noqa: PLC0415

        reader = ArrayReader(x.reshape(1, -1))
        writer = ArrayWriter(channels=1)
        wsola(channels=1, speed=tempo).run(reader, writer)
        return writer.data.reshape(-1).astype(np.float32)
    except ImportError:
        import librosa  # noqa: PLC0415

        return librosa.effects.time_stretch(x, rate=tempo).astype(np.float32)


def add_lead_in(wav, sr: int, lead_ms: float = 150.0, fade_ms: float = 15.0):
    """Soften the start of a take. Raw Chatterbox takes begin speaking ~20-30 ms after sample 0 and end on the last
    phoneme, which the owner hears as an abrupt, rushed start ("it should start a bit slower at the beginning").
    Prepends lead_ms of silence and applies a raised-cosine fade-in/out of fade_ms to the take (no click at the
    first/last sample). Content and pace are unchanged. lead_ms=0, fade_ms=0 returns the take as is."""
    import numpy as np  # noqa: PLC0415

    x = np.asarray(wav, dtype=np.float32).copy()
    n = int(sr * max(0.0, fade_ms) / 1000)
    if n > 1 and len(x) > 4 * n:
        ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n))).astype(np.float32)
        x[:n] *= ramp
        x[-n:] *= ramp[::-1]
    lead = int(sr * max(0.0, lead_ms) / 1000)
    return np.concatenate([np.zeros(lead, dtype=np.float32), x]) if lead else x


def join_chunks(wavs, sr: int, gaps_s, lead_ms: float = 0.0, fade_ms: float = 15.0):
    """Join separately synthesised chunks: each faded in/out (fade_ms), gaps_s[i] seconds of silence after chunk i
    (len(gaps_s) >= len(wavs) - 1; the value after the last chunk is ignored) and lead_ms of silence before the first."""
    import numpy as np  # noqa: PLC0415

    parts = []
    for i, wav in enumerate(wavs):
        parts.append(add_lead_in(wav, sr, lead_ms if i == 0 else 0.0, fade_ms))
        if i < len(wavs) - 1:
            parts.append(np.zeros(int(sr * max(0.0, gaps_s[i])), dtype=np.float32))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
