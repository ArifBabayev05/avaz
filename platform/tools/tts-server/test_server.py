"""Tests for tools/tts-server without loading the TTS model (FakeSynth backend): chunking, retry policy, cache,
request validation, HTTP/WebSocket protocol, cancel, auth, busy/not-ready, client.py and bench.py.
Run: work/venvs/local-ai/bin/python -m unittest discover -s tools/tts-server -v
"""
from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # importing chatterbox must not reach the network from a unit test

import numpy as np  # noqa: E402

import server as S  # noqa: E402

CODE_DIR = str(ROOT / "training/tts/chatterbox")


def words(chunks):
    return " ".join(c.text for c in chunks).replace(",", " ").split()


def plain_words(text):
    return text.replace(",", " ").split()


class ChunkingTest(unittest.TestCase):
    def test_single_short_sentence(self):
        chunks = S.plan_chunks("salam, sizə necə kömək edə bilərəm?")
        self.assertEqual([c.text for c in chunks], ["salam, sizə necə kömək edə bilərəm?"])
        self.assertEqual(chunks[0].gap_ms, 0)

    def test_sentences_are_separate_chunks_with_sentence_pause(self):
        chunks = S.plan_chunks("kuryer sabah ünvanınıza çatacaq. bu vaxt sizə uyğundurmu?")
        self.assertEqual(len(chunks), 2)
        self.assertEqual([c.gap_ms for c in chunks], [300, 0])
        self.assertEqual(chunks[0].kind, "sentence")

    def test_long_sentence_split_at_commas_keeps_comma_and_clause_pause(self):
        text = ("hörmətli müştəri, sizin kredit kartınız üzrə son ödəniş tarixi sabahdır, ödənişi mobil tətbiq vasitəsilə, "
                "filialda və ya terminallarda edə bilərsiniz, gecikmə halında cərimə tətbiq olunacaq.")
        chunks = S.plan_chunks(text, max_words=14)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(S.word_count(c.text) <= 14 for c in chunks))
        self.assertFalse(chunks[0].text.endswith(","))  # tts_say.sh drops the clause comma
        self.assertEqual(chunks[0].gap_ms, 150)
        self.assertEqual(chunks[0].kind, "clause")
        self.assertEqual(words(chunks), plain_words(text))
        kept = S.plan_chunks(text, keep_clause_comma=True)
        self.assertTrue(kept[0].text.endswith(","))
        self.assertEqual(" ".join(c.text for c in kept).split(), text.split())

    def test_comma_less_run_is_balanced(self):
        text = " ".join(f"söz{i}" for i in range(30)) + "."
        chunks = S.plan_chunks(text, max_words=14)
        self.assertEqual([S.word_count(c.text) for c in chunks], [10, 10, 10])

    def test_tiny_piece_merged(self):
        chunks = S.plan_chunks("bir saniyə gözləyin, məlumatlarınıza baxıram. hə, tapdım. sifarişiniz artıq yola çıxıb.")
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[1].text, "hə, tapdım. sifarişiniz artıq yola çıxıb.")
        chunks = S.plan_chunks("bəli. sizə necə kömək edə bilərəm?")
        self.assertEqual([c.text for c in chunks], ["bəli. sizə necə kömək edə bilərəm?"])
        # <= 3 words joins the next sentence, as in scripts/local/tts_say.sh
        chunks = S.plan_chunks("bəli, başa düşdüm. zəhmət olmasa, adınızı və soyadınızı deyin, mən sistemdə yoxlayım.")
        self.assertEqual(len(chunks), 1)
        # a tiny LAST piece joins the one before it
        chunks = S.plan_chunks("sizə necə kömək edə bilərəm? sağ olun.")
        self.assertEqual([c.text for c in chunks], ["sizə necə kömək edə bilərəm? sağ olun."])

    def test_tiny_piece_not_merged_past_max_words(self):
        long = " ".join(["söz"] * 14) + "."
        chunks = S.plan_chunks(f"{long} bəli.", max_words=14)
        self.assertEqual(len(chunks), 2)

    def test_real_normaliser_on_sentence_sets(self):
        normalize = S._load_normalizer(CODE_DIR)
        for name in ("dialogue_sentences.txt", "long_sentences.txt", "test_sentences.txt"):
            path = ROOT / "training/tts/chatterbox" / name
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                text = normalize(line)
                chunks = S.plan_chunks(text)
                self.assertTrue(chunks, line)
                self.assertTrue(all(S.word_count(c.text) <= 14 for c in chunks), [c.text for c in chunks])
                self.assertEqual(words(chunks), plain_words(text), "chunking must not drop or reorder words")
                self.assertEqual(chunks[-1].gap_ms, 0)

    def test_empty(self):
        self.assertEqual(S.plan_chunks("   "), [])

    def test_punctuation_only_pieces_are_dropped(self):
        normalize = S._load_normalizer(CODE_DIR)
        for text in ("...", "?", "!!!", "«»", "- ", "🙂", '"" .'):
            self.assertEqual(S.plan_chunks(normalize(text)), [], text)  # -> 400 "nothing to say", never a lone "."
        chunks = S.plan_chunks(normalize("Salam. ... Necəsiniz? !!!"))
        self.assertEqual([c.text for c in chunks], ["salam. necəsiniz?"])
        self.assertEqual([c.text for c in S.plan_chunks("ə")], ["ə"])  # a lone letter is speech

    def test_long_chunks_split_by_characters(self):
        word = "ə" * 64
        text = " ".join([word] * 40) + "."
        chunks = S.plan_chunks(text, max_words=40)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c.text) <= S.MAX_CHUNK_CHARS for c in chunks), [len(c.text) for c in chunks])
        self.assertEqual(words(chunks), plain_words(text))
        for c in chunks:  # the judge can always be satisfied below the 1000-token T3 cap
            self.assertLess(S.MIN_S_PER_CHAR * len(c.text), 1000 / S.TOKENS_PER_S)
        self.assertEqual(S.cap_chars("ə" * 500), ["ə" * 500])  # one word stays whole (rejected earlier by the API)


class RetryTest(unittest.TestCase):
    def test_judge(self):
        self.assertEqual(S.judge(0.2, 40), "short")
        self.assertEqual(S.judge(2.3, 40), "ok")
        self.assertEqual(S.judge(S.max_audio_s(40) + 0.1, 40), "long")

    def test_token_cap_covers_longest_plausible_output(self):
        for n in (5, 40, 100, 200):
            self.assertGreaterEqual(S.token_cap(n) / S.TOKENS_PER_S, S.max_audio_s(n))
        self.assertEqual(S.token_cap(10_000), 1000)

    def tone(self, seconds):
        return np.zeros(int(seconds * S.SR), dtype=np.float32)

    def test_retry_until_ok(self):
        seen = []

        def gen(text, seed):
            seen.append(seed)
            return self.tone(0.1 if seed < 7 else 2.0)

        wav, meta = S.synth_with_retry(gen, "x" * 35, seed=5, retries=4)
        self.assertEqual(seen, [5, 6, 7])
        self.assertEqual(meta["attempts"], 3)
        self.assertEqual(meta["verdict"], "ok")
        self.assertAlmostEqual(len(wav) / S.SR, 2.0)

    def test_all_fail_keeps_closest_to_expected(self):
        lengths = {0: 0.1, 1: 0.9, 2: 30.0}
        wav, meta = S.synth_with_retry(lambda t, s: self.tone(lengths[s]), "x" * 40, seed=0, retries=2)
        self.assertEqual(meta["verdict"], "short")
        self.assertAlmostEqual(len(wav) / S.SR, 0.9)
        self.assertEqual(meta["attempts"], 3)

    def test_runaway_is_retried(self):
        wav, meta = S.synth_with_retry(lambda t, s: self.tone(40.0 if s == 0 else 2.0), "x" * 40, seed=0, retries=3)
        self.assertEqual(meta["attempts"], 2)

    def test_exception_is_a_failed_attempt(self):
        def gen(text, seed):
            if seed == 0:
                raise IndexError("max(): Expected reduction dim 1 to have non-zero size.")
            return self.tone(2.0)

        wav, meta = S.synth_with_retry(gen, "x" * 35, seed=0, retries=2)
        self.assertEqual((meta["attempts"], meta["verdict"], meta["seed"], len(meta["errors"])), (2, "ok", 1, 1))
        self.assertEqual(meta["durations"], [None, 2.0])
        with self.assertRaises(RuntimeError):  # every attempt raised -> the last exception
            S.synth_with_retry(lambda t, s: (_ for _ in ()).throw(RuntimeError(f"boom {s}")), "x", seed=0, retries=1)


class TokenCapHookTest(unittest.TestCase):
    def test_hook_caps_and_counts_hits(self):
        calls = []

        def inference(**kwargs):
            calls.append(kwargs["max_new_tokens"])
            return np.zeros((1, kwargs["max_new_tokens"] if kwargs.get("runaway") else 10))

        engine = SimpleNamespace(t3=SimpleNamespace(inference=inference))
        synth = S.ChatterboxSynth(S.Config(ckpt="/nonexistent", ref="/nonexistent", cache_dir="off"))
        synth.install_token_cap(engine)
        synth.cap = 120
        engine.t3.inference(max_new_tokens=1000)
        engine.t3.inference(max_new_tokens=1000, runaway=True)
        synth.cap = None
        engine.t3.inference(max_new_tokens=1000)
        self.assertEqual(calls, [120, 120, 1000])
        self.assertEqual(synth.cap_hits, 1)


def import_chatterbox(test):
    try:
        import torch  # noqa: F401
        from chatterbox.models.t3 import t3 as t3_module
        from chatterbox.models.t3.inference import alignment_stream_analyzer as asa
    except ImportError as exc:
        test.skipTest(f"chatterbox unavailable: {exc}")
    return t3_module, asa


class FakeTfmr:
    """Just enough of the T3 Llama for AlignmentStreamAnalyzer.__init__: 16 layers with hookable self_attn."""

    def __init__(self):
        import torch

        self.layers = [SimpleNamespace(self_attn=torch.nn.Identity()) for _ in range(16)]
        self.config = SimpleNamespace(output_attentions=False, _attn_implementation="eager")


def drive_analyzer(analyzer, n_steps, tokens, n_cond=10, eos=9):
    """Feed the analyzer attention that walks along the text one token per frame (then stays on the last one), like a
    decode that reads the text; returns the step at which EOS was forced (or None)."""
    import torch

    i, j = analyzer.text_tokens_slice
    S = j - i
    for step in range(n_steps):
        if step == 0:
            attn = torch.zeros(j + 1, j + 1)  # first frame: conditioning + text + BOS rows
            attn[j:, i] = 1.0
        else:
            attn = torch.zeros(1, j + 1 + step)
            attn[0, i + min(step, S - 1)] = 1.0
        analyzer.last_aligned_attns = [attn, attn, attn]
        logits = analyzer.step(torch.zeros(1, 32), next_token=tokens[step % len(tokens)])
        if int(logits.argmax()) == eos:
            return step
    return None


class ShortTextGuardTest(unittest.TestCase):
    """chatterbox 0.1.7 crashes (IndexError) on texts of <= 5 tokens; the server's factory hands them a safe analyzer."""

    def setUp(self):
        self.t3_module, self.asa = import_chatterbox(self)
        self.stock = self.asa.AlignmentStreamAnalyzer
        self.stock_step = getattr(self.stock, "_azcall_upstream_step", self.stock.step)
        self.saved_step, self.saved_symbol = self.stock.step, self.t3_module.AlignmentStreamAnalyzer
        self.stock.step = self.stock_step  # upstream rule for this test, whatever ran before

    def tearDown(self):
        self.stock.step = self.saved_step
        self.t3_module.AlignmentStreamAnalyzer = self.saved_symbol
        S.SHORT_TEXT_GUARD["mode"] = "upstream"

    def test_stock_analyzer_crashes_on_a_lone_letter(self):
        analyzer = self.stock(FakeTfmr(), None, text_tokens_slice=(10, 15), alignment_layer_idx=9, eos_idx=9)  # S=5: "ə."
        with self.assertRaises(IndexError):
            drive_analyzer(analyzer, 20, tokens=[1, 2, 3, 4, 5, 6, 7])

    def test_factory_routes_short_texts_and_they_finish(self):
        self.assertTrue(S.install_short_text_guard())
        self.assertTrue(S.install_short_text_guard())  # idempotent
        factory = self.t3_module.AlignmentStreamAnalyzer
        self.assertIs(type(factory(FakeTfmr(), None, text_tokens_slice=(10, 20), eos_idx=9)), self.stock)  # S=10
        for S_tokens in (3, 4, 5):  # empty, ".", "ə."
            analyzer = factory(FakeTfmr(), None, text_tokens_slice=(10, 10 + S_tokens), alignment_layer_idx=9, eos_idx=9)
            self.assertIsInstance(analyzer, factory.short_cls)
            stopped = drive_analyzer(analyzer, 40, tokens=[1, 2, 3, 4, 5, 6, 7])  # never two equal tokens in a row
            self.assertIsNotNone(stopped, "the 200 ms long-tail rule ends the take after the text")
            self.assertLess(stopped, 12)
            self.assertTrue(analyzer.complete)

    def test_short_text_repetition_rule_follows_the_guard(self):
        S.install_short_text_guard()
        factory = self.t3_module.AlignmentStreamAnalyzer

        def first_stop(mode):
            S.SHORT_TEXT_GUARD["mode"] = mode
            analyzer = factory(FakeTfmr(), None, text_tokens_slice=(10, 15), alignment_layer_idx=9, eos_idx=9)
            analyzer.last_aligned_attns = [None] * 3
            import torch

            for step in range(4):  # attention stays on the first text token: not complete, no long tail
                attn = torch.zeros(16, 16) if step == 0 else torch.zeros(1, 16 + step)
                attn[..., 10] = 1.0
                analyzer.last_aligned_attns = [attn] * 3
                logits = analyzer.step(torch.zeros(1, 32), next_token=7)  # the same token every step
                if int(logits.argmax()) == 9:
                    return step
            return None

        self.assertEqual(first_stop("upstream"), 2)  # stock 2x rule (3 tokens seen, last two equal)
        self.assertIsNone(first_stop("relaxed"))  # relaxed: not before the text is read (or a 25-token run)


class RepetitionGuardTest(unittest.TestCase):
    def test_env(self):
        cases = [({}, "upstream"), ({"AZCALL_TTS_EOS_FIX": "1"}, "relaxed"), ({"AZCALL_TTS_REPETITION_GUARD": "relaxed"}, "relaxed"),
                 ({"AZCALL_TTS_REPETITION_GUARD": "upstream", "AZCALL_TTS_EOS_FIX": "1"}, "upstream")]
        keys = ("AZCALL_TTS_REPETITION_GUARD", "AZCALL_TTS_EOS_FIX")
        saved = {k: os.environ.pop(k, None) for k in keys}
        try:
            for env, expected in cases:
                os.environ.update(env)
                self.assertEqual(S.Config(ckpt="/x", ref="/x").repetition_guard, expected, env)
                for k in keys:
                    os.environ.pop(k, None)
            os.environ["AZCALL_TTS_REPETITION_GUARD"] = "lenient"
            with self.assertRaises(ValueError):
                S.Config(ckpt="/x", ref="/x")
        finally:
            for k, v in saved.items():
                os.environ.pop(k, None)
                if v is not None:
                    os.environ[k] = v

    def test_server_uses_cb_models_rule(self):
        _, asa = import_chatterbox(self)
        sys.path.insert(0, CODE_DIR)
        import cb_models

        if not hasattr(cb_models, "set_repetition_guard"):
            self.skipTest("cb_models without set_repetition_guard")
        cls = asa.AlignmentStreamAnalyzer
        saved = cls.step
        try:
            self.assertEqual(S.apply_repetition_guard("relaxed"), "relaxed")
            relaxed = cls.step
            self.assertEqual(S.SHORT_TEXT_GUARD["mode"], "relaxed")
            cb_models.set_repetition_guard("relaxed")
            self.assertEqual(cls.step.__code__, relaxed.__code__)  # the very same implementation as tts_say.sh
            self.assertEqual(S.apply_repetition_guard("upstream"), "upstream")
            upstream = cls.step
            cb_models.set_repetition_guard("upstream")
            self.assertEqual(cls.step.__code__, upstream.__code__)
            with self.assertRaises(ValueError):
                S.apply_repetition_guard("off")
        finally:
            cls.step = saved
            S.SHORT_TEXT_GUARD["mode"] = "upstream"

    def test_cb_models_short_text_fix_is_used_when_present(self):
        t3_module, asa = import_chatterbox(self)
        sys.path.insert(0, CODE_DIR)
        import cb_models

        if not hasattr(cb_models, "_short_text_safe"):
            self.skipTest("cb_models without the short-text fix: the server installs its own (ShortTextGuardTest)")
        cls, symbol = asa.AlignmentStreamAnalyzer, t3_module.AlignmentStreamAnalyzer
        saved = cls.step
        try:
            for mode in ("upstream", "relaxed"):
                S.apply_repetition_guard(mode)
                self.assertEqual(S.short_text_guard(), "cb_models")
                self.assertIs(t3_module.AlignmentStreamAnalyzer, symbol)  # no second implementation installed
                analyzer = cls(FakeTfmr(), None, text_tokens_slice=(10, 15), alignment_layer_idx=9, eos_idx=9)  # "ə."
                stopped = drive_analyzer(analyzer, 40, tokens=[1, 2, 3, 4, 5, 6, 7])  # no IndexError
                self.assertIsNotNone(stopped, mode)
        finally:
            cls.step = saved
            S.SHORT_TEXT_GUARD["mode"] = "upstream"


class DotlessITest(unittest.TestCase):
    def test_model_text(self):
        synth = S.ChatterboxSynth(S.Config(ckpt="/x", ref="/x", cache_dir="off", fix_dotless_i=True))
        self.assertEqual(synth.model_text("ıldırım çaxdı."), " ıldırım çaxdı.")
        self.assertEqual(synth.model_text("ilk addım."), "ilk addım.")
        self.assertEqual(synth.model_text("ə hərfi."), "ə hərfi.")
        self.assertIn("dotless_i=1", synth.model_id())  # toggling the switch changes every cache key
        stock = S.ChatterboxSynth(S.Config(ckpt="/x", ref="/x", cache_dir="off", fix_dotless_i=False))
        self.assertEqual(stock.model_text("ıldırım."), "ıldırım.")
        self.assertNotEqual(synth.model_id(), stock.model_id())

    def test_tokens_keep_dotless_i(self):
        import_chatterbox(self)
        tok_file = ROOT / "work/tts-eval/ckpt-az-t3-v4-best/grapheme_mtl_merged_expanded_v1.json"
        if not tok_file.exists():
            self.skipTest("product tokenizer not on this machine")
        from chatterbox.models.tokenizers import MTLTokenizer
        from chatterbox.mtl_tts import punc_norm  # what engine.generate() applies before tokenising

        tok = MTLTokenizer(str(tok_file))
        synth = S.ChatterboxSynth(S.Config(ckpt="/x", ref="/x", cache_dir="off", fix_dotless_i=True))

        def decoded(text):
            return tok.decode(tok.text_to_tokens(punc_norm(text), language_id="az")[0].tolist())

        self.assertEqual(decoded("ı hərfi"), "[az]i hərfi.")  # the chatterbox bug: dotless ı read as i
        self.assertEqual(decoded(synth.model_text("ı hərfi")), "[az]ı hərfi.")
        self.assertEqual(decoded(synth.model_text("ılıq hava")), "[az]ılıq hava.")
        self.assertEqual(decoded(synth.model_text("ə hərfi")), decoded("ə hərfi"))  # nothing else changes


class BestOfTest(unittest.TestCase):
    """Service-level best-of-N: one GPU slot per take, ranked by a scorer (rerank.Scorer in production)."""

    class SeedScorer:
        def __init__(self, prefer):
            self.prefer, self.calls = prefer, 0

        def score(self, wav, sr, text):
            self.calls += 1
            seed = int(round(float(wav[0]) * 1000))  # FakeSeedSynth writes the seed into the first sample
            return {"score": 0.0 if seed == self.prefer else 1.0 + seed, "wer": 0.0}

    class FakeSeedSynth(S.FakeSynth):
        def generate(self, text, seed, p):
            wav = super().generate(text, seed, p).copy()
            wav[0] = seed / 1000.0
            return wav

    class ReadBackScorer:
        """STT stand-in for verify: the first `drop` read-backs are empty (a left-out chunk), later ones the text."""
        def __init__(self, drop):
            self.drop, self.stt, self.text, self.calls = drop, object(), "", 0

        def transcribe(self, wav, sr, word_timestamps=False):
            self.calls += 1
            return ("" if self.calls <= self.drop else self.text), []

    def test_verify_retakes_a_left_out_chunk(self):
        sys.path.insert(0, str(CODE_DIR))
        scorer = self.ReadBackScorer(drop=2)

        async def go(service):
            scorer.text = "salam necə kömək edə bilərəm"
            pcm, meta = await service.chunk_pcm(scorer.text, S.Params(seed=0), use_cache=False, verify=True)
            return meta

        meta = self.run_service(go, self.FakeSeedSynth(), scorer=scorer)
        self.assertTrue(meta["verify_ok"])
        self.assertEqual(meta["verify_takes"], 3)  # seed 0 and 101 read back empty, 202 is complete
        self.assertEqual(meta["verify_wer"], 0.0)

    def run_service(self, coro_fn, synth, scorer=None, **cfg):
        import asyncio

        async def scenario():
            service = S.TTSService(synth, S.Config(ckpt="/x", ref="/x", cache_dir="off", **cfg),
                                   normalizer=S._load_normalizer(CODE_DIR), scorer=scorer)
            await service.start()
            while service.state != "ready":
                await asyncio.sleep(0.01)
            try:
                return await coro_fn(service)
            finally:
                await service.stop()

        return asyncio.run(scenario())

    def test_ranked_takes_and_cache_tiers(self):
        synth = self.FakeSeedSynth(short_seeds={0})
        scorer = self.SeedScorer(prefer=2)
        text, p = "narahat olmayın, bu problemi həll edəcəyik.", S.Params()  # not the warm-up phrase

        async def scenario(service):
            pcm3, meta3 = await service.chunk_pcm(text, p, best_of=2)
            hit1 = await service.chunk_pcm(text, p, best_of=1)  # a best-of-2 take serves best-of-1
            miss3 = await service.chunk_pcm(text, p, best_of=3)  # ... but not best-of-3
            return pcm3, meta3, hit1, miss3

        pcm, meta, (pcm1, meta1), (_, meta3) = self.run_service(scenario, synth, scorer)
        self.assertEqual([s for t, s in synth.calls if t == text][:3], [0, 1, 2])  # one early stop + two takes
        self.assertEqual(scorer.calls, 2 + 3)  # complete takes only (best-of-2, then best-of-3)
        self.assertEqual((meta["seed"], meta["best_of"], meta["attempts"], meta["verdict"]), (2, 2, 3, "ok"))
        self.assertTrue(meta1["cached"])
        self.assertEqual(pcm1, pcm)
        self.assertFalse(meta3["cached"])
        self.assertEqual(meta3["best_of"], 3)

    def test_without_scorer_first_complete_take_tier_1(self):
        synth = S.FakeSynth(short_seeds={0})

        async def scenario(service):
            return await service.chunk_pcm("bir dəqiqə gözləyin.", S.Params(), best_of=3)

        _, meta = self.run_service(scenario, synth, scorer=None)
        self.assertEqual((meta["best_of"], meta["seed"], meta["attempts"]), (1, 1, 2))

    def test_takes_yield_the_gpu_to_a_live_request(self):
        import asyncio

        synth = S.FakeSynth(rtf=0.2)
        scorer = self.SeedScorer(prefer=1)

        async def scenario(service):
            prewarm = asyncio.create_task(service.chunk_pcm("prewarm ifadəsi burada", S.Params(), best_of=3, background=True))
            await asyncio.sleep(0.05)  # prewarm take 1 is on the GPU
            live = await service.chunk_pcm("canlı zəng cümləsi", S.Params(), use_cache=False)
            await prewarm
            return live

        self.run_service(scenario, synth, scorer)
        order = [t.split()[0] for t, _ in synth.calls[1:]]
        self.assertEqual(order[:2], ["prewarm", "canlı"])  # the live chunk ran after ONE prewarm take, not three
        self.assertEqual(order.count("prewarm"), 3)

    def test_real_rerank_scorer_without_stt(self):
        try:
            sys.path.insert(0, CODE_DIR)
            import rerank
        except ImportError as exc:
            self.skipTest(f"rerank unavailable: {exc}")
        synth = S.ChatterboxSynth(S.Config(ckpt="/x", ref="/x", cache_dir="off", stt_model=""))
        scorer = synth.make_scorer()
        self.assertIsInstance(scorer, rerank.Scorer)
        self.assertIsNone(scorer.stt)

        async def scenario(service):
            return await service.chunk_pcm("narahat olmayın, indi yoxlayıram.", S.Params(), best_of=2)

        _, meta = self.run_service(scenario, S.FakeSynth(), scorer)
        self.assertEqual((meta["best_of"], meta["verdict"]), (2, "ok"))
        self.assertIsNotNone(meta["score"])


class CacheTest(unittest.TestCase):
    def test_key_depends_on_everything(self):
        k = S.AudioCache.key(model="m", text="salam", seed=0)
        self.assertEqual(k, S.AudioCache.key(seed=0, text="salam", model="m"))
        self.assertNotEqual(k, S.AudioCache.key(model="m", text="salam", seed=1))
        self.assertNotEqual(k, S.AudioCache.key(model="m2", text="salam", seed=0))

    def test_service_key_covers_guard_and_tier(self):
        p = S.Params()
        upstream = S.TTSService(S.FakeSynth(), S.Config(ckpt="/x", ref="/x", cache_dir="off", repetition_guard="upstream"))
        relaxed = S.TTSService(S.FakeSynth(), S.Config(ckpt="/x", ref="/x", cache_dir="off", repetition_guard="relaxed"))
        self.assertNotEqual(upstream.cache_key("salam.", p), relaxed.cache_key("salam.", p))  # a toggle never serves old takes
        self.assertNotEqual(upstream.cache_key("salam.", p, 1), upstream.cache_key("salam.", p, 3))
        keys = upstream.cache_keys("salam.", p, 3)
        self.assertEqual(keys, [upstream.cache_key("salam.", p, t) for t in (5, 4, 3)])
        self.assertEqual(len(upstream.cache_keys("salam.", p, 1)), 5)

    def test_get_first(self):
        cache = S.AudioCache(mem_bytes=1000, disk_dir=None)
        cache.put("b", b"bb")
        cache.put("c", b"cc")
        self.assertEqual(cache.get_first(["a", "b", "c"]), ("b", b"bb"))
        self.assertEqual(cache.get_first(["x", "y"]), (None, None))
        self.assertEqual((cache.stats()["hits"]["mem"], cache.stats()["misses"]), (1, 1))  # one miss per lookup

    def test_memory_lru_by_bytes(self):
        cache = S.AudioCache(mem_bytes=250, disk_dir=None)
        cache.put("a", b"x" * 100)
        cache.put("b", b"y" * 100)
        self.assertIsNotNone(cache.get("a"))  # a is now most recent
        cache.put("c", b"z" * 100)  # evicts b
        self.assertIsNone(cache.get("b"))
        self.assertEqual(cache.get("a"), b"x" * 100)
        self.assertEqual(cache.get("c"), b"z" * 100)
        self.assertLessEqual(cache.mem_used, 250)

    def test_disk_persists_and_evicts_oldest(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = S.AudioCache(mem_bytes=1 << 20, disk_dir=tmp, disk_bytes=1000)
            for i in range(4):
                cache.put(f"{i:02d}" + "k" * 10, bytes([i]) * 300)
                time.sleep(0.02)  # distinct mtimes
            fresh = S.AudioCache(mem_bytes=1 << 20, disk_dir=tmp, disk_bytes=1000)
            self.assertLessEqual(fresh.disk_used, 1000)
            self.assertIsNone(fresh.get("00" + "k" * 10))  # oldest evicted
            self.assertEqual(fresh.get("03" + "k" * 10), bytes([3]) * 300)
            self.assertEqual(fresh.stats()["hits"]["disk"], 1)
            self.assertEqual(fresh.get("03" + "k" * 10), bytes([3]) * 300)
            self.assertEqual(fresh.stats()["hits"]["mem"], 1)


class ParseAndAudioTest(unittest.TestCase):
    cfg = S.Config(ckpt="/x", ref="/x", cache_dir="off")

    def test_defaults(self):
        req = S.parse_request({"text": "salam"}, self.cfg)
        self.assertEqual((req.params.exaggeration, req.params.cfg_weight, req.params.temperature), (0.5, 0.5, 0.8))
        self.assertEqual((req.max_words, req.pause_sentence_ms, req.pause_clause_ms, req.lead_ms, req.cache, req.best_of),
                         (14, 300, 150, 180.0, True, 1))

    def test_invalid(self):
        for bad in ({}, {"text": ""}, {"text": "a", "seed": -1}, {"text": "a", "cfg_weight": 3},
                    {"text": "a", "temperature": "hot"}, {"text": "a" * 5000}, {"text": "a", "max_words": True},
                    {"text": "a", "normalize": "false"}, {"text": "a", "cache": 0}, {"text": "a", "seed": 1.5},
                    {"text": "a", "best_of": 2.5}, {"text": "a", "best_of": 6}, {"text": "a", "keep_clause_comma": "yes"}):
            with self.assertRaises(ValueError, msg=bad):
                S.parse_request(bad, self.cfg)
        req = S.parse_request({"text": "a", "seed": 2.0, "normalize": False, "cache": None}, self.cfg)
        self.assertEqual((req.params.seed, req.normalize, req.cache), (2, False, True))

    def test_voices(self):
        with tempfile.TemporaryDirectory() as d:
            ref = Path(d) / "female.wav"
            ref.write_bytes(b"RIFF-female")
            cfg = S.Config(ckpt="/x", ref="/x", cache_dir="off", voices={"aysel": str(ref)})
            self.assertEqual(S.parse_request({"text": "salam", "voice": "aysel"}, cfg).params.voice, "aysel")
            self.assertEqual(S.parse_request({"text": "salam"}, cfg).params.voice, "")
            with self.assertRaises(ValueError):
                S.parse_request({"text": "salam", "voice": "nobody"}, cfg)
            service = S.TTSService(S.FakeSynth(), cfg)
            base = S.Params()
            # the default voice keeps its pre-voices cache key; another voice gets its own
            self.assertEqual(service.cache_key("salam", base),
                             S.AudioCache.key(model=service.model_id, text="salam", retries=cfg.retries,
                                              guard=cfg.repetition_guard, best_of=1,
                                              **{k: v for k, v in S.asdict(base).items() if k != "voice"}))
            self.assertNotEqual(service.cache_key("salam", base), service.cache_key("salam", S.Params(voice="aysel")))

    def test_pcm_and_wav(self):
        pcm = S.to_pcm16(np.array([0.0, 2.0, -2.0, 0.5] * 1000, dtype=np.float32))
        x = np.frombuffer(pcm, dtype="<i2")
        self.assertEqual(len(x), 4000)
        self.assertLessEqual(int(np.abs(x).max()), 32767)
        self.assertEqual((x[0], x[-1]), (0, 0))  # 15 ms raised-cosine fade-in/out
        self.assertEqual(x[2001], 32767)  # clipped, untouched by the fade
        with wave.open(io.BytesIO(S.wav_bytes(pcm))) as w:
            self.assertEqual((w.getframerate(), w.getsampwidth(), w.getnchannels(), w.getnframes()), (24000, 2, 1, 4000))
        self.assertEqual(len(S.silence(300)), 2 * 7200)


def make_app(synth=None, **cfg_overrides):
    tmp = tempfile.mkdtemp(prefix="tts-server-test-")
    cfg = S.Config(ckpt="/x", ref="/x", cache_dir=tmp, **cfg_overrides)
    synth = synth or S.FakeSynth()
    service = S.TTSService(synth, cfg)
    return S.create_app(service), service, synth


def wait_ready(client, timeout=10.0, headers=None):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = client.get("/health", headers=headers or {})
        if r.status_code == 200:
            return r.json()
        time.sleep(0.02)
    raise TimeoutError(r.json())


class ApiTest(unittest.TestCase):
    TEXT = "Bir saniyə gözləyin, məlumatlarınıza baxıram... Hə, tapdım. Sifarişiniz artıq yola çıxıb."

    def setUp(self):
        from fastapi.testclient import TestClient

        self.TestClient = TestClient

    def test_health_tts_and_stream_agree(self):
        app, service, synth = make_app()
        with self.TestClient(app) as client:
            info = wait_ready(client)
            self.assertEqual(info["status"], "ready")
            self.assertEqual(info["sample_rate"], 24000)
            self.assertEqual(info["warmup"]["verdict"], "ok")
            r = client.post("/tts", json={"text": self.TEXT})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.headers["content-type"], "audio/wav")
            with wave.open(io.BytesIO(r.content)) as w:
                wav_pcm = w.readframes(w.getnframes())
            chunks = S.plan_chunks(service.normalizer(self.TEXT))
            expected = sum(round(S.EXPECTED_S_PER_CHAR * len(c.text) * S.SR) for c in chunks) + sum(
                int(S.SR * c.gap_ms / 1000) for c in chunks) + int(S.SR * 0.180)  # + default lead
            self.assertAlmostEqual(len(wav_pcm) / 2, expected, delta=len(chunks) * 2)
            r2 = client.post("/tts/stream", json={"text": self.TEXT})
            self.assertEqual(r2.status_code, 200)
            self.assertTrue(r2.headers["content-type"].startswith("audio/L16"))
            self.assertEqual(r2.content, wav_pcm)  # second request came from the cache, same bytes
            self.assertEqual(service.cache.stats()["hits"]["mem"], len(chunks))

    def test_websocket_events_and_cache(self):
        app, service, synth = make_app()
        with self.TestClient(app) as client:
            wait_ready(client)
            with client.websocket_connect("/ws") as ws:
                for round_ in range(2):
                    ws.send_text(json.dumps({"text": self.TEXT, "id": f"q{round_}"}))
                    start = ws.receive_json()
                    self.assertEqual((start["type"], start["id"], start["sample_rate"]), ("start", f"q{round_}", 24000))
                    frames = []
                    while True:
                        event = ws.receive_json()
                        if event["type"] == "done":
                            break
                        self.assertEqual(event["type"], "chunk")
                        self.assertEqual(event["cached"], round_ == 1)
                        frames.append(ws.receive_bytes())
                        self.assertEqual(len(frames[-1]), 2 * event["samples"])
                    self.assertEqual(len(frames), len(start["chunks"]))
                    self.assertFalse(done_cancelled(event))
            calls_after = len(synth.calls)
            self.assertEqual(calls_after, 1 + len(start["chunks"]))  # warm-up + first round only

    def test_websocket_cancel(self):
        app, service, synth = make_app(S.FakeSynth(rtf=0.3))
        text = ". ".join(["bu cümlə ləğv testi üçün kifayət qədər uzundur"] * 6) + "."
        with self.TestClient(app) as client:
            wait_ready(client)
            with client.websocket_connect("/ws") as ws:
                ws.send_text(json.dumps({"text": text, "id": "c1", "cache": False}))
                start = ws.receive_json()
                self.assertEqual(len(start["chunks"]), 6)
                self.assertEqual(ws.receive_json()["type"], "chunk")
                ws.receive_bytes()
                ws.send_text(json.dumps({"type": "cancel", "id": "c1"}))
                n = 1
                while True:
                    event = ws.receive_json()
                    if event["type"] == "done":
                        break
                    ws.receive_bytes()
                    n += 1
                self.assertTrue(event["cancelled"])
                self.assertLess(n, 6)
                ws.send_text(json.dumps({"text": "salam", "id": "after"}))  # socket still usable
                self.assertEqual(ws.receive_json()["id"], "after")

    def test_retry_and_failed_chunk_not_cached(self):
        app, service, synth = make_app(S.FakeSynth(short_seeds={0}))
        with self.TestClient(app) as client:
            wait_ready(client)
            with client.websocket_connect("/ws") as ws:
                ws.send_text(json.dumps({"text": "Salam, xoş gəlmisiniz.", "seed": 0}))
                ws.receive_json()
                chunk = ws.receive_json()
                self.assertEqual((chunk["attempts"], chunk["verdict"]), (2, "ok"))
        app, service, synth = make_app(S.FakeSynth(short_seeds=set(range(10))))
        with self.TestClient(app) as client:
            wait_ready(client, timeout=20)
            for _ in range(2):
                r = client.post("/tts", json={"text": "Salam, xoş gəlmisiniz."})
                self.assertEqual(r.status_code, 200)
            self.assertEqual(service.counters["failed_chunks"], 2)  # re-synthesised, never served from cache

    def test_model_error_reported_and_socket_survives(self):
        class Flaky(S.FakeSynth):
            def generate(self, text, seed, p):
                if "partla" in text:
                    raise RuntimeError("CUDA out of memory (simulated)")
                return super().generate(text, seed, p)

        app, service, synth = make_app(Flaky())
        with self.TestClient(app) as client:
            wait_ready(client)
            with client.websocket_connect("/ws") as ws:
                ws.send_text(json.dumps({"text": "bu cümlə partla deyir", "id": "bad"}))
                self.assertEqual(ws.receive_json()["type"], "start")
                event = ws.receive_json()
                self.assertEqual((event["type"], event["code"], event["id"]), ("error", 500, "bad"))
                self.assertIn("out of memory", event["message"])
                ws.send_text(json.dumps({"text": "salam", "id": "good"}))
                self.assertEqual(ws.receive_json()["type"], "start")

    def test_short_and_odd_requests(self):
        class Crashy(S.FakeSynth):  # like chatterbox on a <= 5-token text before the guard: the first take raises
            def generate(self, text, seed, p):
                if len(text) <= 2 and seed == 0:
                    raise IndexError("max(): Expected reduction dim 1 to have non-zero size.")
                return super().generate(text, seed, p)

        app, service, synth = make_app(Crashy())
        with self.TestClient(app) as client:
            wait_ready(client)
            for text in ("...", "?", "!!!", "«»", "🙂"):
                r = client.post("/tts", json={"text": text})
                self.assertEqual(r.status_code, 400, text)
                self.assertIn("nothing to say", r.json()["error"])
            r = client.post("/tts", json={"text": "x" * 80})
            self.assertEqual(r.status_code, 400)
            self.assertIn("80-character word", r.json()["error"])
            self.assertEqual(client.post("/tts", json={"text": "ö"}).status_code, 200)
            with client.websocket_connect("/ws") as ws:
                ws.send_text(json.dumps({"text": "ə", "id": "letter"}))
                self.assertEqual(ws.receive_json()["chunks"], ["ə"])
                chunk = ws.receive_json()
                self.assertEqual((chunk["type"], chunk["attempts"], chunk["verdict"], len(chunk["errors"])), ("chunk", 2, "ok", 1))
            self.assertEqual(service.counters["take_errors"], 2)
            self.assertNotIn(".", [t for t, _ in synth.calls])  # punctuation never reaches the model

    def test_all_takes_raise_gives_json_500(self):
        class Broken(S.FakeSynth):
            def generate(self, text, seed, p):
                if "partla" in text:
                    raise RuntimeError("CUDA out of memory (simulated)")
                return super().generate(text, seed, p)

        app, service, synth = make_app(Broken())
        with self.TestClient(app) as client:
            wait_ready(client)
            r = client.post("/tts", json={"text": "bu cümlə partla deyir"})
            self.assertEqual(r.status_code, 500)
            self.assertIn("out of memory", r.json()["error"])
            r = client.post("/tts/stream", json={"text": "bu da partla deyir"})
            self.assertEqual(r.status_code, 500)
            self.assertEqual(client.post("/tts", json={"text": "salam"}).status_code, 200)

    def test_auth(self):
        app, service, synth = make_app(token="s3cret")
        good = {"Authorization": "Bearer s3cret"}
        with self.TestClient(app) as client:
            wait_ready(client, headers=good)
            anonymous = client.get("/health").json()
            self.assertNotIn("ckpt", anonymous)
            self.assertEqual(client.post("/tts", json={"text": "salam"}).status_code, 401)
            self.assertEqual(client.post("/tts", json={"text": "salam"}, headers={"Authorization": "Bearer x"}).status_code, 401)
            self.assertEqual(client.post("/tts", json={"text": "salam"}, headers=good).status_code, 200)
            from starlette.websockets import WebSocketDisconnect

            with self.assertRaises(WebSocketDisconnect):
                with client.websocket_connect("/ws") as ws:
                    ws.receive_json()
            with client.websocket_connect("/ws", headers=good) as ws:
                ws.send_text(json.dumps({"type": "ping"}))
                self.assertEqual(ws.receive_json()["type"], "pong")

    def test_busy_not_ready_and_bad_requests(self):
        app, service, synth = make_app(max_queue=0)
        with self.TestClient(app) as client:
            wait_ready(client)
            r = client.post("/tts", json={"text": "tamamilə yeni cümlə"})
            self.assertEqual(r.status_code, 503)
            self.assertIn("busy", r.json()["error"])
            self.assertEqual(client.post("/tts/stream", json={"text": "başqa yeni cümlə"}).status_code, 503)
            self.assertEqual(client.post("/tts", json={"text": ""}).status_code, 400)
            self.assertEqual(client.post("/tts", json={"text": "a" * 3000}).status_code, 413)
            self.assertEqual(client.post("/tts", content=b"not json").status_code, 400)
            # the warm-up phrase is cached, so it is served even when the GPU queue is full
            self.assertEqual(client.post("/tts", json={"text": "Salam, sizə necə kömək edə bilərəm?"}).status_code, 200)
        app, service, synth = make_app(S.FakeSynth(load_s=1.0))
        with self.TestClient(app) as client:
            self.assertEqual(client.get("/health").status_code, 503)
            self.assertEqual(client.post("/tts", json={"text": "salam"}).status_code, 503)
            with client.websocket_connect("/ws") as ws:
                ws.send_text(json.dumps({"text": "salam", "id": "early"}))
                event = ws.receive_json()
                self.assertEqual((event["type"], event["code"]), ("error", 503))
            wait_ready(client)

    def test_prewarm_fills_cache(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write("# fixed phrases\nBəli, başa düşdüm.\nBir dəqiqə gözləyin, zəhmət olmasa.\n")
        app, service, synth = make_app(prewarm=f.name)
        with self.TestClient(app) as client:
            self.assertTrue(client.get("/health").json()["prewarm"]["running"])  # visible before the model is ready
            wait_ready(client)
            t0 = time.time()
            while client.get("/health").json()["prewarm"]["running"] and time.time() - t0 < 5:
                time.sleep(0.02)
            self.assertEqual(client.get("/health").json()["prewarm"], {"phrases": 2, "chunks": 2, "done": 2, "running": False})
            self.assertEqual(service.counters["prewarmed"], 2)
            with client.websocket_connect("/ws") as ws:
                ws.send_text(json.dumps({"text": "Bəli, başa düşdüm."}))
                ws.receive_json()
                self.assertTrue(ws.receive_json()["cached"])
        os.unlink(f.name)


class FairnessTest(unittest.TestCase):
    def test_two_calls_alternate_chunk_by_chunk(self):
        import asyncio

        async def scenario():
            synth = S.FakeSynth(rtf=0.05)
            service = S.TTSService(synth, S.Config(ckpt="/x", ref="/x", cache_dir="off"),
                                   normalizer=S._load_normalizer(CODE_DIR))
            await service.start()
            while service.state != "ready":
                await asyncio.sleep(0.01)
            a = S.parse_request({"text": "birinci zəng deyir bir. birinci zəng deyir iki. birinci zəng deyir üç.", "cache": False}, service.cfg)
            b = S.parse_request({"text": "ikinci zəng deyir bir. ikinci zəng deyir iki. ikinci zəng deyir üç.", "cache": False}, service.cfg)

            async def consume(req):
                return [e async for e in service.stream(req)]

            await asyncio.gather(consume(a), consume(b))
            await service.stop()
            return [text.split()[0] for text, _ in synth.calls[1:]]  # skip the warm-up call

        order = asyncio.run(scenario())
        self.assertEqual(order, ["birinci", "ikinci"] * 3)


def done_cancelled(event):
    return event.get("cancelled", False)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LiveServerTest(unittest.TestCase):
    """A real uvicorn server (FakeSynth) on a free port, exercised through client.py and bench.py."""

    @classmethod
    def setUpClass(cls):
        import uvicorn

        cls.port = free_port()
        app, cls.service, cls.synth = make_app(S.FakeSynth(rtf=0.05))
        config = uvicorn.Config(app, host="127.0.0.1", port=cls.port, log_level="warning", ws="websockets-sansio",
                                ws_per_message_deflate=False)
        cls.server = uvicorn.Server(config)
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        import bench

        bench.wait_ready(f"http://127.0.0.1:{cls.port}", timeout=20)

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(timeout=10)

    def test_synthesize_stream_ws_and_http_match(self):
        import client

        text = "Kartınız bloklandı. Yeni kart üç iş günü ərzində hazır olacaq, hazır olanda sizə mesaj gələcək."
        ws_parts = list(client.synthesize_stream(f"ws://127.0.0.1:{self.port}", text))
        http_parts = list(client.synthesize_stream(f"http://127.0.0.1:{self.port}", text))
        self.assertEqual(len(ws_parts), 2)
        self.assertTrue(all(len(p) % 2 == 0 for p in ws_parts + http_parts))
        self.assertEqual(b"".join(ws_parts), b"".join(http_parts))

    def test_persistent_client_and_barge_in(self):
        import client

        tts = client.TTSClient(f"ws://127.0.0.1:{self.port}/ws", token="")
        long_text = ". ".join(["bu cümlə müştəri danışanda kəsilməlidir"] * 5) + "."
        stream = tts.stream(long_text, cache=False)
        next(stream)
        stream.close()  # barge-in -> cancel sent, leftovers skipped by id
        pcm = tts.synthesize("Bəli, başa düşdüm.")
        self.assertGreater(len(pcm), 0)
        self.assertEqual(tts.events[-1]["type"], "done")
        self.assertFalse(tts.events[-1]["cancelled"])
        tts.close()
        with self.assertRaises(client.TTSError):
            list(client.synthesize_stream(f"http://127.0.0.1:{self.port}", ""))

    def test_client_cli_writes_wav(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "x.wav"
            r = subprocess.run([sys.executable, str(HERE / "client.py"), "--url", f"ws://127.0.0.1:{self.port}/ws",
                                "Salam, necəsiniz?", "-o", str(out)], capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            stats = json.loads(r.stdout)
            with wave.open(str(out)) as w:
                self.assertEqual(w.getframerate(), 24000)
                self.assertAlmostEqual(w.getnframes() / 24000, stats["audio_s"], places=2)
            r = subprocess.run([sys.executable, str(HERE / "client.py"), "--url", f"http://127.0.0.1:{self.port}",
                                "Bəli, başa düşdüm.", "-o", str(out), "--best-of", "2", "--no-cache"],
                               capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)

    def test_bench_builtin_sentences_match_the_file(self):
        import bench

        path = ROOT / "training/tts/chatterbox/dialogue_sentences.txt"
        if not path.exists():
            self.skipTest("no dialogue_sentences.txt")
        self.assertEqual(bench.load_sentences(None), bench.DIALOGUE)  # keep the fallback copy in sync

    def test_bench_stall_model(self):
        import bench

        self.assertEqual(bench.stalls([(1.0, 2.0), (2.5, 1.0)], 0.0), (0.0, 0))
        total, n = bench.stalls([(1.0, 2.0), (4.0, 1.0)], 0.0)
        self.assertEqual((round(total, 3), n), (1.0, 1))
        self.assertEqual(bench.stalls([(1.0, 2.0), (4.0, 1.0)], 1.0), (0.0, 0))


class BenchSpawnTest(unittest.TestCase):
    def test_spawn_fake_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, AZCALL_TTS_CACHE_DIR=str(Path(tmp) / "cache"))
            r = subprocess.run([sys.executable, str(HERE / "bench.py"), "--spawn", "--server-args", "--fake --fake-rtf 0.02",
                                "--limit", "3", "--cached-pass", "--out", str(Path(tmp) / "out")],
                               capture_output=True, text=True, timeout=120, env=env)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            summary = json.loads((Path(tmp) / "out" / "summary.json").read_text())
            self.assertEqual(summary["device"], "fake")
            self.assertEqual(summary["fresh"]["sentences"], 3)
            self.assertEqual(summary["fresh"]["failed_chunks"], 0)
            self.assertLess(summary["cached"]["ttfc_median_s"], summary["fresh"]["ttfc_median_s"])

    def test_spawn_with_token_and_prewarm(self):
        """The Colab set-up: token only in the environment, prewarm on. The summary must carry the server details and
        the benchmark must start after the prewarm."""
        with tempfile.TemporaryDirectory() as tmp:
            prewarm = Path(tmp) / "prewarm.txt"
            prewarm.write_text("Bəli, başa düşdüm.\nBir dəqiqə gözləyin, zəhmət olmasa.\n", encoding="utf-8")
            sentences = Path(tmp) / "one.txt"
            sentences.write_text("Bəli.\n", encoding="utf-8")
            env = dict(os.environ, AZCALL_TTS_CACHE_DIR=str(Path(tmp) / "cache"), AZCALL_TTS_TOKEN="tok123",
                       AZCALL_TTS_PREWARM=str(prewarm))
            # rtf 1.5: the prewarm (~4.5 s) outlasts bench's 1 s /health polling, so the wait is observable
            r = subprocess.run([sys.executable, str(HERE / "bench.py"), "--spawn", "--server-args", "--fake --fake-rtf 1.5",
                                "--sentences", str(sentences), "--out", str(Path(tmp) / "out")],
                               capture_output=True, text=True, timeout=120, env=env)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            summary = json.loads((Path(tmp) / "out" / "summary.json").read_text())
            self.assertEqual((summary["device"], summary["model"], summary["repetition_guard"]), ("fake", "fake-tone-v1", "upstream"))
            self.assertEqual(summary["prewarm"], {"phrases": 2, "chunks": 2, "done": 2, "running": False})
            self.assertEqual(summary["server_counters"]["prewarmed"], 2)
            self.assertIn("prewarm", r.stderr)  # it waited for it

    def test_spawn_parallel_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, AZCALL_TTS_CACHE_DIR=str(Path(tmp) / "cache"))
            r = subprocess.run([sys.executable, str(HERE / "bench.py"), "--spawn", "--server-args", "--fake --fake-rtf 0.05",
                                "--limit", "4", "--parallel", "3", "--out", str(Path(tmp) / "out")],
                               capture_output=True, text=True, timeout=120, env=env)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            summary = json.loads((Path(tmp) / "out" / "summary.json").read_text())
            self.assertEqual((summary["parallel"], summary["fresh"]["sentences"]), (3, 12))
            rows = [json.loads(l) for l in (Path(tmp) / "out" / "results.jsonl").read_text().splitlines()]
            self.assertEqual(sorted({r["worker"] for r in rows}), [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
