# tools/tts-server — the native Azerbaijani voice as a GPU service

On the M4 the product voice (Chatterbox Multilingual T3 `az-t3-v4` step 10000) runs at RTF ≈ 2.5–4: too slow for a live
call. This directory serves the same voice from a GPU over HTTP and WebSocket, streaming 24 kHz 16-bit mono PCM chunk
by chunk, so the live agent (`tools/live-agent`) can speak it in real time.

| file | what |
|---|---|
| `server.py` | FastAPI service: model load + warm-up, `GET /health`, `POST /tts` (WAV), `POST /tts/stream` (raw PCM), `WS /ws` (streamed PCM + events, cancel), cache, GPU queue, auth |
| `client.py` | `synthesize_stream(url, text)` → iterator of PCM bytes; `TTSClient` (one persistent socket, barge-in `cancel()`); CLI that saves a WAV |
| `bench.py` | TTFC / RTF / playback-stall benchmark on the 10 dialogue sentences (`--spawn` starts a server for the run, `--parallel N` simulates N simultaneous calls; waits for the prewarm; built-in copy of the sentences) |
| `colab_tts_server.ipynb` | Colab GPU runtime: deps, Drive checkpoint + reference + code, server start, smoke test, benchmark (+ optional relaxed-guard A/B) saved to Drive, tunnel docs |
| `test_server.py` | 56 tests without the TTS model (FakeSynth backend; chatterbox's analyzer/tokenizer where installed): chunking, retry, short-text guard, repetition guard, dotless ı, token cap, hook leak, best-of, cache tiers, fairness, protocol, cancel, errors, auth, busy, prewarm, client, bench |

## Product settings (do not change without an owner A/B)
`AZCALL_TTS_CKPT` = `work/tts-eval/ckpt-az-t3-v4-best` (Drive `tts/runs/az-t3-v4/best`), language token `az`, reference
`work/tts-data/chatterbox-v1/refs/arif.wav`, exaggeration 0.5, cfg 0.5, temperature 0.8, repetition penalty 1.2,
native pace (no time-stretching). Text goes through `training/tts/chatterbox/az_tts_text.normalize()` exactly like
training text, then the **chunk rules** of `scripts/local/tts_say.sh` (tts_say.sh itself now also defaults to best-of-3
and the relaxed repetition guard, ~3× the GPU time per chunk; the live server defaults to best-of-1 and the stock guard):

* one chunk per sentence; a sentence over 14 words is cut at commas, a comma-less run at word boundaries (balanced);
* a piece of ≤ 3 words ("Hə, tapdım.") is spoken together with the next piece when the pair fits;
* pieces with no letter or digit ("...", "?", `«»`) are dropped; a request with nothing left is a 400 *nothing to say*
  (before this, such text reached the model as a lone "." and crashed it, see below); a "word" over
  `AZCALL_TTS_MAX_WORD_CHARS` (64) characters after normalisation is a 400, and a chunk over 360 characters is split at
  words, so the 0.042 s/char minimum can always be met below the 40 s T3 cap;
* 300 ms of silence after a sentence, 150 ms after a comma split, 180 ms before the first chunk (owner: "it should start
  a bit slower at the beginning"), 15 ms raised-cosine fade at both ends of every chunk (`cb_models.add_lead_in`);
* early-stop retry: a take shorter than 0.042 s per character (or longer than 2 s + 0.15 s/char, a runaway), or a take
  that raises, is re-generated with the next seed, up to `AZCALL_TTS_RETRIES` (4) times; when every take fails, the one
  closest to the expected 0.058 s/char is kept and **not cached**;
* T3 decoding is capped at the chunk's longest plausible length (`token_cap`, 25 tokens/s) instead of the hard-coded
  1000 tokens (40 s): sampling is unchanged token for token, but a runaway take costs ≤ ~2.5× a normal one instead of
  up to 40 s of GPU. `/health` counts the takes the cap cut short (`cap_hits`).

### chatterbox 0.1.7 problems the server works around
* **Short texts crash the alignment analyzer.** `AlignmentStreamAnalyzer.step()` evaluates
  `A[completed_at:, :-5].max(dim=1)` once the text is read; with ≤ 5 text tokens (sot, `[az]`, letter, ".", eot) that
  slice is empty and it raises `IndexError` — a lone "ə", "ı" or "a" was a 500 (the reviewer's repro; "ö"/"ü" are 6
  tokens after NFKD and were fine). `cb_models` (inference work, 2026-10-14) now finishes such steps without that one
  rule inside `set_repetition_guard()` / `load_engine()`, and the server uses it (`/health` → `short_text_guard:
  "cb_models"`). With an older cb_models (an old Drive copy) the server installs its own equivalent guard
  (`install_short_text_guard()`: a factory where `T3.inference` looks the analyzer up; texts of ≤ 5 tokens get a
  subclass without that rule, longer texts the stock class), so exactly one implementation is active. Independently, a
  take that raises now counts as a failed attempt (next seed) instead of failing the request. Real model, MPS: "ə",
  "ı", "a", "ö", "ü" now all return audio (0.6–0.8 s, 1 take each, no errors). That fixes the crash, not the
  pronunciation: the STT read-back recognises only "a" ("ə" → "Hə", "ı" → "K", "ü" → "Yü"), and a letter list
  "ə, ı, ö, ü" came out as 0.54 s (one syllable) yet passed the 0.042 s/char check. Lone letters stay a front-end job
  (`az_tts_text`'s letter names).
* **Dotless ı at the start of a chunk is read as i.** `engine.generate()` runs `punc_norm()`, which upper-cases the first
  character ("ı" → "I"), and the tokenizer lower-cases with `str.lower()` ("I" → "i"): "ıldırım" is tokenised as
  "ildırım", a lone "ı" or the normaliser's "ı hərfi" as "i". `ChatterboxSynth.model_text()` prefixes such a chunk with a
  space (punc_norm then leaves the case alone and strips the space), so the tokens are the real "ı" ones
  (`AZCALL_TTS_FIX_DOTLESS_I`, default 1; part of the model id, so toggling it never serves old cache entries). Training
  went through the same `punc_norm` (`precompute_tokens.py`), so chunk-initial ı was "i" in training too; the model knows
  the "ı" token from every other position. synth_local.py, tts_say.sh and the live agent still have the stock behaviour.
  Small real-model check (raw takes, same seeds, 3 ı-initial sentences × 2 seeds, MPS, STT read-back): the first word
  was right in 2 of 4 complete takes with the fix ("Ildırım" twice; "Alıq", "Avaksu" wrong) and in 0 of 3 without it
  ("Yındırım", "İlıq" (the predicted i), "Ay hərfi"); 5 of the 12 raw takes stopped early. Too small to be more than a
  hint, so it needs an owner listen; it only changes chunks that start with ı.
* **Repetition guard** (`AZCALL_TTS_REPETITION_GUARD`, default `upstream`; the old `AZCALL_TTS_EOS_FIX=1` means
  `relaxed`). The stock analyzer forces EOS as soon as two consecutive speech tokens are equal (its `self.complete` guard
  is commented out), which causes most raw early stops. The server sets the rule with
  `cb_models.set_repetition_guard()`, the same implementation tts_say.sh, synth_local.py and rerank.py use, so an owner
  A/B of the rule covers exactly what is served (the server's own earlier variant, `install_eos_fix`, is gone). Data so
  far: the inference work measured 26/40 raw early stops with `upstream` and 0/40 with `relaxed` (10 dialogue lines ×
  4 seeds), and my earlier 12-take A/B of a similar rule gave 4/12 → 0/12 early stops but 2 of the 4 rescued takes had
  word errors. Early-stopped takes are short, so `upstream` costs a little latency per retry rather than quality; the
  default stays `upstream` (the product A/B voice and the live agent) until the owner has listened. The Colab notebook
  can benchmark both (`AB_RELAXED_GUARD = True`). The guard and the cache key move together.
* **Hook leak.** Every `t3.inference()` call builds a new analyzer that registers three forward hooks and never removes
  them. `cb_models.load_engine()` now clears the old hooks when the next analyzer is built (another work area's fix);
  the server also removes the hooks a call added when that call returns (`t3_hooks_removed` / `t3_live_hooks` in
  `/health`). The leak **does** cost speed: re-measured with stale hooks planted after each analyzer is built (my first
  A/B was confounded: the cb_models fix removed the hooks it planted, so both arms ran clean), the same take went from
  7.1–7.3 s with 0 stale hooks to 8.1–9.1 s with 30 per layer (+11–29 %) and 10.4–10.9 s with 100 per layer
  (+42–55 %), identical audio (MPS, `work/tts-eval/tts-server-r2/part_b.jsonl`). So a long-lived engine without either
  fix slows down with every take, as the inference work observed.

### best-of-N
`best_of` (1–5, opt-in): the best of N complete takes, ranked with `training/tts/chatterbox/rerank.Scorer` (STT WER via
`AZCALL_TTS_STT_MODEL` + duration + prosody/onset; the tts_say.sh ranking). Every take runs in its own GPU slot, so a
live chunk can run between two takes, and complete takes are scored on a CPU thread while the GPU makes the next one.
Without a scorer (no `rerank.py` on the code path) the first complete take is used. Live chunks stay at 1; the
**prewarm** phrases use `AZCALL_TTS_PREWARM_BEST_OF` (3) because they are synthesised once and heard on every call.

## Run it
```bash
# Mac (MPS; holds the Apple-GPU lock for the server's lifetime, keep it short)
scripts/local/with_mps_lock.sh work/venvs/local-ai/bin/python tools/tts-server/server.py --port 8000
work/venvs/local-ai/bin/python tools/tts-server/client.py --url ws://127.0.0.1:8000/ws "Salam, necəsiniz?" -o /tmp/x.wav --play

# benchmark (starts and stops its own server; on the Mac wrap it in the lock)
scripts/local/with_mps_lock.sh work/venvs/local-ai/bin/python tools/tts-server/bench.py --spawn --limit 3
work/venvs/local-ai/bin/python tools/tts-server/bench.py --url wss://<host>/ws --limit 10 --cached-pass --out work/tts-eval/tts-server-bench-<gpu>

# GPU VM (Linux + CUDA): same deps as the Colab notebook (chatterbox-tts 0.1.7 --no-deps + its deps, fastapi, uvicorn, websockets)
AZCALL_TTS_TOKEN=$(openssl rand -hex 24) AZCALL_TTS_CACHE_DIR=/var/cache/azcall-tts \
  python tools/tts-server/server.py --host 0.0.0.0 --port 8000      # put TLS (Caddy/nginx) or a tunnel in front

# tests (no TTS model, ~30 s; the first chatterbox import alone can take ~15 s)
work/venvs/local-ai/bin/python -m unittest discover -s tools/tts-server -v
```
Colab: open `colab_tts_server.ipynb`, pick a GPU runtime, *Run all*. It needs `tools/tts-server` on Drive at
`AzCall-backup/tts/code/tts-server/` (`rclone copy tools/tts-server gdrive:AzCall-backup/tts/code/tts-server --exclude "__pycache__/**"`)
and the current `training/tts/chatterbox/*.py` + `*.txt` in `AzCall-backup/tts/code/` (the notebook copies both; `bench.py`
falls back to its built-in copy of the 10 dialogue sentences). The notebook was dry-run end to end on the Mac with a fake
Drive and the tone backend (both benchmark JSONs written, also without the `*.txt` files and with the relaxed A/B on).
**Colab's FAQ disallows "web service offerings not related to interactive compute with Colab" on every tier**, and a
runtime dies with its notebook tab: use Colab to measure the GPU path and for short demos, not to serve real calls.

## API
All bodies are JSON; when `AZCALL_TTS_TOKEN` is set every endpoint needs `Authorization: Bearer <token>` (an anonymous
`/health` only returns the status). Audio is always 24 kHz, 16-bit little-endian, mono.

* `GET /health` → 200 when ready, 503 while `loading`/`warming` or on `error`. Body: device/GPU, checkpoint + step, ref
  hash, front-end switches, params, repetition guard, queue (`waiting`, `busy`), cache stats (memory/disk,
  hits/misses), counters (requests, chunks, gpu_chunks, retried_chunks, failed_chunks, take_errors, busy, cancelled,
  prewarmed), `prewarm` progress (`phrases`, `chunks`, `done`, `running`), warm-up timing, `recent_rtf_median` (last
  50 best-of-1 GPU chunks), `cap_hits`.
* `POST /tts` `{"text": "..."}` → `audio/wav` (headers `X-TTS-Audio-S`, `X-TTS-Synth-S`, `X-TTS-Wall-S`).
* `POST /tts/stream` → `audio/L16;rate=24000;channels=1`, chunked; the first bytes arrive when chunk 1 is synthesised.
  Errors before the first chunk are proper HTTP errors (400 / 413 / 503 busy / 503 not ready / 500 JSON); after it the
  status is already sent, so an error can only end the stream early.
* `WS /ws` — many requests per connection, processed in order:
  * client → `{"text": "...", "id": "r1", ...options}`; `{"type": "cancel", "id": "r1"}` (or without id: the current one);
    `{"type": "ping"}` → `{"type": "pong", "status": ...}`
  * server → `{"type": "start", "id", "sample_rate": 24000, "format": "pcm_s16le", "normalized", "chunks": [...]}`, then
    per chunk `{"type": "chunk", "id", "index", "text", "samples", "audio_s", "cached", "attempts", "verdict",
    "durations", "synth_s"}` (+ `errors` when a take raised; + `best_of`, `seed`, `score`, `wer` for best-of) immediately
    followed by **one binary frame** with that chunk's PCM (its trailing pause included), then
    `{"type": "done", "id", "cancelled", "audio_s", "synth_s", "ttfc_s", "wall_s", "rtf"}`; or
    `{"type": "error", "id", "code": 400|503|500, "message"}`. A cancel stops after the chunk in flight.
* Request options (strictly typed: booleans must be JSON booleans, integers integral): `text` (≤
  `AZCALL_TTS_MAX_CHARS` 2000), `id`, `seed` (0), `exaggeration` (0–2), `cfg_weight` (0–1), `temperature` (0.05–1.5),
  `normalize` (true), `cache` (true; false = always a fresh take), `pause_sentence_ms` (300), `pause_clause_ms` (150),
  `lead_ms` (180), `max_words` (14), `keep_clause_comma` (false; true keeps the comma that ends a clause chunk =
  continuing intonation, not yet A/B-tested), `best_of` (1–5).

## Serving behaviour
* **One GPU job at a time.** Every chunk (every take, for best-of) takes a FIFO slot (`asyncio.Lock`) and runs on one
  dedicated thread, so two calls speaking at once alternate chunk by chunk (call B waits for at most one chunk of call
  A, not A's whole reply). More than `AZCALL_TTS_MAX_QUEUE` (16) waiting chunks → 503 `busy` (the live agent should fall
  back, not wait).
* **Cache.** Chunk audio is cached in memory (`AZCALL_TTS_CACHE_MB`, 128) and on disk (`AZCALL_TTS_CACHE_DIR`, default
  `~/AzCallLocal/tts-server-cache`, outside iCloud; `AZCALL_TTS_DISK_CACHE_MB` 1024; LRU by mtime), keyed by checkpoint
  (name, step, size, mtime), reference hash, language, front-end switches (dotless ı), repetition guard,
  exaggeration/cfg/temperature/repetition penalty, seed, retries, the normalised chunk text and the **quality tier**
  (best_of). A request of tier N is served by a cached take of tier ≥ N (a prewarmed best-of-3 take answers live
  best-of-1 requests; a best-of-1 take never answers a best-of-3 request). A cached chunk is served without touching
  the GPU (even when the queue is full). Failed (early-stopped) takes are never cached. The warm-up greeting is cached
  at start-up.
* **Prewarm.** `AZCALL_TTS_PREWARM=<file>` (one phrase per line, `#` comments) is synthesised into the cache after
  start-up (best of 3). Every prewarm take first waits until no request is queued or running, so a live request that
  arrives meanwhile waits for at most one prewarm take (one model call), not a whole best-of-3 chunk. `/health` →
  `prewarm` shows the progress; `bench.py` and the Colab notebook wait for it before measuring. Use it for the agent's
  fixed phrases (greeting, "bir dəqiqə gözləyin", goodbye): this replaces the Mac-only native clip bank of
  `tools/live-agent/native_clips.py`.
* **Start-up.** The model loads and warms up in the background; `/health` answers 503 `loading`/`warming` meanwhile
  and requests get 503 instead of hanging. `--exit-with-parent` stops the server when its launcher dies (bench --spawn).

## Integration with tools/live-agent (design; that file is owned by the live-agent work)
New backend value next to `azure | mms | chatterbox`:

| env | meaning |
|---|---|
| `AZCALL_LIVE_TTS=remote` | speak through this server |
| `AZCALL_LIVE_TTS_URL` | `ws://127.0.0.1:8000/ws` (same host) or `wss://<tunnel or VM>/ws`; `https://…` works too (POST /tts/stream, stdlib only) |
| `AZCALL_TTS_TOKEN` | bearer token of the server |
| `AZCALL_LIVE_TTS_TIMEOUT` | seconds before a request counts as failed (suggest 8) → fall back to Azure/MMS for that piece |

Sketch for `tts(ssml)` in `tools/live-agent/server.py` (it already pipelines sentence pieces through `TTS_POOL`; one
`TTSClient` per worker thread keeps a socket open, so there is no handshake per sentence):
```python
if LOCAL_TTS == "remote":
    return _remote_tts(ssml)

def _remote_tts(ssml: str, first_piece: bool = False) -> bytes:
    sys.path.insert(0, str(HERE.parent / "tts-server"))
    from client import TTSClient, TTSError  # noqa: PLC0415
    c = getattr(_tts_local, "remote", None)
    if c is None:
        c = _tts_local.remote = TTSClient(os.environ["AZCALL_LIVE_TTS_URL"], timeout=envf("AZCALL_LIVE_TTS_TIMEOUT", 8))
    out = []
    for i, (text, pause_ms) in enumerate(_ssml_parts(ssml)):   # the SSML built for Azure -> plain text + breaks
        # 180 ms lead only at the start of a turn; later pieces follow the agent's own pacing
        out.append(c.synthesize(text, lead_ms=180 if (first_piece and i == 0) else 0))
        if pause_ms:
            out.append(b"\x00\x00" * int(OUT_SR * pause_ms / 1000))
    return b"".join(out)          # 24 kHz s16le = OUT_SR, no resampling
```
For lower latency, stream instead of joining: iterate `c.stream(text)` and push each chunk to the caller as it
arrives (the first chunk of a reply is ready after one chunk's synthesis, not the whole reply). On barge-in call
`c.cancel()` (or just stop iterating: the client sends the cancel itself). On `TTSError` 503 / 500 / timeout,
synthesise that piece with the existing Azure/MMS path so the call never goes silent; a 400 *nothing to say* (a piece
that is only "..." or an emoji) means skip the piece, not fall back. Keep `AZCALL_LIVE_NATIVE_CLIPS` off: the server's
prewarmed cache already says the fixed phrases in the same voice.

## Latency and cost
Measured numbers are in `work/tts-eval/wave1-gpuserver.md` and the run folders (`work/tts-eval/tts-server-r2/` for the
current code, `work/tts-eval/tts-server-bench-mps/` for the first version).

**Measured on this Mac (M4, MPS, 2026-10-14 03:00, `az-t3-v4` step 10000, product settings, stock guard, current code):**

| what | number |
|---|---|
| start-up to ready (load 28.0 s + warm-up greeting 6.0 s for 2.34 s of audio) | 37 s |
| `...`, `?`, `«»`, a 90-character "word" | 400 in ≤ 0.01 s, no GPU work |
| lone letters "ə", "ı", "a", "ö", "ü" (WS, fresh, lead 0) | all 200, 1 take each, 0.62–0.82 s audio in 2.8–3.0 s (was a 500 for ə/ı/a) |
| one short sentence via `client.py` (WS, fresh): "Bəli, başa düşdüm, bir dəqiqə gözləyin." | 2.4 s audio, first chunk after 5.2 s, RTF 2.18 |
| `bench.py --limit 3` (3 dialogue turns, 5 chunks, fresh) | TTFC median 8.3 s (max 8.8 s), RTF 2.08 overall, 0 retried and 0 failed chunks, 3.1 s of playback stalls in 2 replies |
| `best_of=2` on one short chunk (per-take slots, rerank.Scorer with the soup-v124 STT) | 4 takes (2 early stops of 0.18 / 0.14 s), 31.3 s, chosen take STT WER 0 |
| the same text again as a best-of-1 request | served from the best-of-2 cache tier in 0.001 s, identical audio |
| STT read-back (soup-v124 CT2 int8, CPU) | CLI sentence WER 0, best-of-2 take WER 0, bench turns 0 / 0 / 0.18 ("saniyə" → "saat niyə", as in the first run) |
| `/health` after the run | `t3_hooks_removed` 84, `t3_live_hooks` 0, `cap_hits` 0, `take_errors` 0 |

First version, same machine (01:07): ready 34 s; one sentence TTFC 6.5 s, RTF 2.71; `bench.py --limit 3` TTFC median
9.3 s, RTF 2.69, 0 retried and 0 failed chunks (an earlier version of this README said "1 early-stop retry": that
retry was the separate best_of=2 request). Run-to-run differences of this size are normal on a shared Mac.

So on the Mac the server works end to end but cannot keep up with a call (RTF ≈ 2–2.7: the caller would wait 5–9 s
and hear gaps). **Expected on a GPU:** RTF ≈ 0.3 on an A100 (earlier Colab synthesis), i.e. a first chunk of 2–3 s of
speech after ≈ 0.6–0.9 s plus the network round trip, and no stalls after it; L4 ≈ 0.4–0.6 and T4 ≈ 0.7–1.0 are
estimates (T3 decoding is launch/bandwidth bound at batch 2), **not measured yet**: run the benchmark cells of
`colab_tts_server.ipynb` on an L4 and a T4 runtime to replace them with numbers.

**Capacity.** One GPU produces `1 / RTF` seconds of speech per second. An agent talks ~40 % of a call and fixed
phrases come from the cache, so at RTF 0.3 one GPU covers roughly `1 / (0.3 × 0.4 × 0.7) ≈ 12` simultaneous calls on
average; latency, not throughput, is the limit — two replies starting together delay the second one by one chunk
(≈ 0.5–1 s at RTF 0.3). Plan ~4–6 concurrent calls per L4 for a good experience (estimate; measure it with
`bench.py --parallel N`, which the Colab notebook runs for N = 3).

**Cost (October 2026 list prices, us-central1; check before buying):**

| option | price | 24/7 month | business hours (10 h × 22 d) | notes |
|---|---|---|---|---|
| GCP g2-standard-4 (1× L4 24 GB, 4 vCPU) on-demand | $0.71/h | ≈ $515 | ≈ $156 | production candidate: Ada GPU, bf16, 24 GB |
| GCP g2-standard-4 spot | ≈ $0.33/h | ≈ $240 | ≈ $73 | can be pre-empted at any time → needs a fallback voice |
| GCP n1-standard-4 + 1× T4 16 GB | ≈ $0.35 GPU + $0.19 VM ≈ $0.54/h | ≈ $390 | ≈ $119 | older/slower GPU (expect RTF ~2× L4) |
| RunPod RTX 4090 (secure cloud) | ≈ $0.69–0.74/h | ≈ $500–540 | ≈ $150–165 | fast consumer GPU, per-second billing |
| Colab Pro | $9.99 / 100 CU; A100 ≈ 5.3 CU/h measured on our account (≈ $0.53/h), T4/L4 fewer CU/h | — | — | **test/demo only** (FAQ: no web services; dies with the tab; no background execution) |

Recommendation: measure on Colab (L4 and T4 runtimes, `colab_tts_server.ipynb` benchmark cells), then run one on-demand L4 VM
during call hours with the disk cache on a persistent disk; keep Azure/MMS as the fallback voice for busy/timeout.

## Next speed-ups (not done; each needs an A/B listen)
* T3 runs in fp32 with `output_attentions=True` in its sampling loop (the multilingual alignment analyzer needs the
  attention maps), which forces eager attention: bf16 weights on L4/A100 and an SDPA path for the layers the analyzer
  does not read are the obvious wins.
* CUDA graphs / `torch.compile` of the per-token decoder step (the loop is launch-bound at batch 2).
* Stream inside a chunk: run S3Gen on the first ~1 s of speech tokens while T3 keeps sampling (Chatterbox has no
  official streaming API in 0.1.7).
* The Perth watermarker runs on every chunk on CUDA (it is a pass-through on the Mac); measure its share of the time.
