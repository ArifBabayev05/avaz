# AzCall own-ASR results (Gold: targeted v05, 30 hard call clips, 808 words, owner reviewer-a)

Scored with `azcall-review-eval` via `score_text_predictions.py`. Text accuracy = 1 − micro WER.

| Model | Words | Numbers | Notes |
|---|---|---|---|
| Production cloud ensemble v3 (paid, 5+ providers) | 60.27% | 65.09% | OpenRouter/Gemini/ElevenLabs/Soniox |
| LocalDoc/azerbaijani-whisper-turbo (open baseline) | 55.82% | 67.92% | best of 6 open checkpoints |
| BuzzASR/azerbaijani | 35.52% | 55.66% | |
| openai/whisper-large-v3 | 35.40% | 48.11% | |
| openai/whisper-large-v3-turbo | 30.69% | 49.06% | |
| Azure Speech az-AZ | 37.38% | 36.79% | |
| Azure gpt-4o-mini-transcribe | 37.87% | 35.85% | |
| **cpu-lora-v1 ckpt-600, HF fp32 + loop guard** | **61.01%** | **78.30%** | LoRA r32 on LocalDoc turbo, 600 CPU steps |
| cpu-lora-v1 ckpt-600, CTranslate2 float32 (deployable) | 61.14% | 75.47% | RTF 0.25 on 16 vCPU |
| cpu-lora-v1 ckpt-600, CTranslate2 int8 | 57.18% | 73.58% | RTF 0.17 on 16 vCPU |

Findings
- Fine-tuning moved numbers +10–13 points (synthetic number-heavy call dialogues + owner number drills).
- One clip (call_24) can fall into a Whisper repetition loop; decoding must keep a compression-ratio guard.
- Training data includes non-Gold time ranges of the same 18 AzCall calls; `cpu-lora-abl-noazcall`
  measures how much of the gain depends on that (possible speaker overlap with Gold).
- Scorer already maps spoken number words to digits; Azerbaijani ITN (`engine/azcall/az_itn.py`) is for
  display/analytics, not for scoring.

Deploy: `AZCALL_WHISPER_MODEL=<path>/azcall-asr-cpu-lora-v1-checkpoint-600-ct2-float16`,
`AZCALL_COMPUTE_TYPE=float32` (CPU) or `float16` (GPU), `AZCALL_CLOUD_ENSEMBLE_ENABLED=false`.
Models live in blob `azcall-data/models/`.

## Full system through the engine (own ASR + Sortformer diarization + Azure sentence-role judges)

`eval_engine_on_packet.py` runs each Gold clip through the live engine API and scores timed,
role-labelled sentences (stricter than the whole-clip text scoring above).

| System (targeted v05) | Words | Numbers | Words + correct role |
|---|---|---|---|
| Production cloud ensemble v3 (paid) | 60.27% | 65.09% | 51.98% |
| Own ASR, engine default decode (n-gram ban, VAD) | 50.87% | 69.81% | 42.82% |
| **Own ASR, `AZCALL_DECODE_PROFILE=plain`** | **58.17%** | **66.98%** | **47.77%** |

- The default engine decode (`no_repeat_ngram_size=3`, VAD, hallucination trimming) corrupts legitimately
  repeated call phrases; own checkpoints must run with `AZCALL_DECODE_PROFILE=plain`.
- Roles: `AZCALL_AZURE_ROLE_JUDGES` (3 Azure deployments, sentence-level majority vote) replaces the
  lexical-only mapping (confidence ~0.2 → 0.6–0.96). Remaining role errors come from mono-call
  diarization merging both speakers.
- representative-v04 cannot be scored: its owner Gold was annotated with model candidates revealed.

## Round 2 (Gold targeted v05, whole-clip text scoring)

| Model | Words | Numbers | Notes |
|---|---|---|---|
| **soup-v1v2** (mean of v1-ckpt600 and v2-ckpt600 weights) | **61.51%** | **76.42%** | deployed to the app engine |
| cpu-lora-v2 ckpt-600 (from v1-600, + 87 h VOA podcasts, owner voice ×2) | 61.51% | 73.58% | |
| cpu-lora-v1 ckpt-600 | 61.01% | 78.30% | |
| cpu-lora-v2 ckpt-900 | 60.52% | 71.70% | |
| cpu-lora-abl-hi ckpt-900 (r64, lr 2e-4, with AzCall calls) | 57.92% | 61.32% | high LR hurts |
| cpu-lora-abl-noazcall ckpt-1200 (r64, lr 2e-4, no AzCall calls) | 57.05% | 58.49% | AzCall calls worth ~1 pt, no sign of Gold leakage |

Weight averaging keeps v2's word gains and most of v1's number accuracy. Best recipe so far: LoRA r32,
lr 1e-4, ~600 steps, then average with the previous round.

## Round 3: LLM fusion in the engine (`engine/azcall/llm_fusion.py`)

Hypotheses: primary (soup) + local v1, v2, LocalDoc base + Azure gpt-4o-transcribe-diarize and
gpt-4o-mini-transcribe; fused by `gpt-5.6-sol` (reasoning_effort high); fused words are realigned onto the
primary word timings so speakers/roles survive. Tuned on representative v04 (dev), reported on v05 (test).

| Full system, targeted v05 (timed, role-labelled) | Words | Numbers | Words + correct role |
|---|---|---|---|
| Production cloud ensemble v3 (paid) | 60.27% | 65.09% | 51.98% |
| Own ASR, plain decode + Azure role judges | 58.17% | 66.98% | 47.77% |
| **+ LLM fusion (6 hypotheses, gpt-5.6-sol high)** | **66.58%** | **79.25%** | **59.03%** |

Whole-clip text on v05: soup 61.51% → 4-hyp fusion 67.33% → 6-hyp high-effort fusion 67.70%.
Dev (v04) oracle analysis: only ~81% of gold words appear in ANY hypothesis, so text fusion alone cannot
reach 80%+ on these clips; the remaining gap is mostly overlapped speech (28% of v04 gold words).

cpu-lora-v3 (+283 h VOA archive pseudo-labels, from the soup) did not help (60.9% → 60.5% words over
training): out-of-domain broadcast pseudo-labels have plateaued CPU LoRA training at ~61%.

## Round 4 (2026-10-11): autonomous data, overlap training, TTS and the live agent

| Model (Gold targeted v05, whole-clip text) | Words | Numbers |
|---|---|---|
| **soup-v124** = mean(soup-v1v2, v4-overlap ckpt-900) | **62.38%** | 73.58% |
| cpu-lora-v4-overlap ckpt-900 (from soup-v1v2, +152 h synthetic overlapped calls) | 61.63% | 71.70% |
| soup-v1v2 (previous best) | 61.51% | 76.42% |

- GPU: Microsoft rejected all three quota tickets for this sponsorship subscription (A100, NC-H100, ND-H100);
  only a pay-as-you-go subscription or a linked startup benefit would unblock it. Everything stays on CPU.
- YouTube: `youtube_collect.py` (runs on the Mac; Azure IPs are bot-blocked) gathers Azerbaijani podcasts,
  talk shows and call-in radio into blob `raw/youtube-az/`, license recorded per video (`cc` flag).
  `pseudo_label_fusion.py` labels it with the full fusion teacher (4 local CT2 + 2 Azure STT + gpt-5.6-sol)
  and keeps only chunks whose fused text agrees >= 0.72 with the closest hypotheses -> `prepared/youtube-az-v1`.
- TTS intelligibility (STT proxy WER on one sentence): Azure az-AZ-Banu/Babek 0.00; Qwen3-TTS az custom
  voice (ughurabbasov, CPU RTF ~1.9) 0.21; Qwen3-TTS-0.6B-Base zero-shot owner clone (az unsupported) 0.43.
  Production voice stays Azure until an own TTS is fine-tuned.
- Live speech-to-speech agent: `tools/live-agent/` (own CT2 STT with incremental VAD pieces -> gpt-5.4-mini
  streamed by sentence -> Azure TTS PCM, barge-in). Runs as systemd `azcall-live` on the app VM, port 8090
  through the owner's SSH tunnel. First measurement: STT 2.6 s, first audio ~4.5 s after speech end (16 vCPU
  shared with the engine); target < 1.5 s needs a dedicated VM or a smaller streaming STT.

## Round 5 (2026-10-11): fusion verification on the test set, YouTube student, owner-voice TTS

Whole-clip text fusion on Gold targeted v05 (`llm_correct.py`, dumps in `work/fusion-dev/v05`, scored by
`score_text_predictions.py`):

| Hypothesis set / prompt (gpt-5.6-sol, effort high) | Words | Numbers |
|---|---|---|
| **engine set, 7 hyps (soup-v1v2, v1, v2, base, soup-v124, Azure diarize, Azure mini), default prompt** | **68.19%** | **78.30%** |
| engine set, 7 hyps, dev-tuned prompt `pr8-balanced-softrep` | 67.45% | 78.30% |
| 11 hyps (+ v4-overlap, buzz, mms, menhior), default prompt | 66.96% | 77.36% |
| 11 hyps, `pr8-balanced-softrep` | 67.08% | 77.36% |
| 11 hyps, `pr8-balanced-softrep`, gpt-6-astra | 66.09% | 77.36% |

- The prompt that won on dev v04 (+2.6 over 20 variants) does **not** transfer to the test set (−0.7): the
  default engine prompt stays. More weak hypotheses (11) also hurt on v05. Adding soup-v124 as a 7th
  hypothesis is the only verified gain (67.70% → 68.19%).
- Engine bug found while re-measuring: when the primary pass returns one segment with mixed word speakers,
  the old fusion rebuild filtered words by the first word's speaker and appended the rest as "leftovers",
  scrambling sentence order (full system fell to 52.97% words / 48.02% words+roles). `llm_fusion.py` now
  rebuilds segments by the source-segment index of each aligned word and recomputes text (rebuild8).
- Data: YouTube collection finished (250 h, 436 videos, 5 CC-licensed, `raw/youtube-az/`). Fusion-teacher
  pseudo-labels: 40.2 h kept from 121 videos at mean agreement 0.914 (`prepared/youtube-az-v1`), labeling
  continues on three VMs (`vm_pseudo_label_loop.sh`, progress shared through blob manifests).
- Students in training from soup-v124 with the YouTube data: `cpu-lora-v5-yt` (900 steps, youtube weight 3)
  and `cpu-lora-v5b-yt` (1200 steps, youtube weight 4, less synthetic TTS). CPU pace ≈ 80–105 s/step.
- Owner-voice TTS: Qwen3-TTS-0.6B-Base SFT on CPU (13 min of owner speech, 8 epochs, loss 13.3 → 1.6)
  produces unintelligible output with `generate_custom_voice` (STT-proxy WER 1.0 at epochs 4 and 7) and
  the fine-tuned checkpoint cannot be used for `generate_voice_clone`. Zero-shot clone of the base model:
  WER 0.20–0.43. Parked; production TTS stays Azure az-AZ-Banu/Babek (WER 0.00).

### Engine first-pass decode options (soup-v1v2 CT2 float32, Gold targeted v05, whole-clip text)

| Plain profile variant | Words | Numbers |
|---|---|---|
| **no initial prompt** (with or without word timestamps) | **61.39%** | 74.53% |
| no prompt + `vad_filter` | 60.77% | 74.53% |
| context prompt + hotwords | 59.28% | 66.98% |
| context prompt (what the engine shipped until rebuild9) | 56.81% | 68.87% |

The generic context prompt ("Azərbaycan dili. Call center danışığı. Terminlər: …") costs the fine-tuned model
4.6 points, so `_primary_options` now passes `initial_prompt=None` under `AZCALL_DECODE_PROFILE=plain`
(hotwords remain in the retry pass only). Full-engine re-measurement after this change: see below.

| Full system, targeted v05 (timed, role-labelled) | Words | Numbers | Words + correct role |
|---|---|---|---|
| Round 3: 4 hypotheses (Azure STT hyps were failing), context prompt | 66.58% | 79.25% | 59.03% |
| 7 hypotheses, context prompt (rebuild8) | 65.22% | 79.25% | 56.31% |
| **7 hypotheses, no context prompt (rebuild9, current)** | **67.20%** | 77.36% | 57.30% |

Mono hard clips: the remaining role errors come from single-channel diarization; production PBX audio is
stereo, where channels define roles.

### Live speech-to-speech agent, rewrite (2026-10-11, workflow of 72 agents: understand → design panel → judges → implement → 3 reviewers → adversarial verify → fix)

`tools/live-agent/` now: webrtcvad end-pointing with adaptive noise floor and three end-point lengths, 400 ms
pre-roll + conditioning, speculative STT at half end-point, pre-synthesised greeting/filler/"unheard" clips
(cached), first-clause flush of the LLM stream, Azerbaijani TTS normaliser (`az_tts_norm.py`: numbers, money,
phone groups, dates, times, vowel-harmony suffixes, register), per-sentence SSML prosody classes, loudness
post-processing, 24 kHz framed audio protocol with gapless client playback and fading barge-in, server-side
playback timeline (barge-in only while audio is really playing), interruption-aware history. 186 unit tests.
Probe (Azure TTS customer voice over the tunnel, 32-vCPU live VM, soup-v124 STT, gpt-5.4-mini minimal):

| Turn | STT | first audio after end of speech (old server) | new server |
|---|---|---|---|
| "Salam, sifarişim hələ gəlməyib…" | exact | 2088 ms | 1466 ms (+ filler) |
| "Sifariş nömrəm dörd beş yeddi iki bir." | exact | 2054 ms | 2178 ms ("4-5-7-2-1, düzdür?") |
| "Hissəli ödənişlə telefon almaq istəyirəm…" | exact | 2145 ms | 1605 ms ("Bir saniyə." filler first) |
| "Yox, sağ olun, başqa sualım yoxdur." | exact | – | 2191 ms |

Server-side time from end-point to first audio is now 440–530 ms; what remains is the end-point wait
(420–500 ms) and the fixed-window Whisper decode (1.0–1.3 s on CPU), so the next lever is a cheaper STT
compute type / model for the live path. Replies changed from "…sifariş nömrənizi yazın" to spoken-register
"Aydındır, baxıram. Sifariş nömrənizi deyə bilərsiniz?".

### Audio-grounded fusion (dev v04, 2026-10-11) — negative result

| Variant (dev v04, 30 clips) | Words | Numbers |
|---|---|---|
| text fusion, gpt-5.6-sol high, 6 hyps (cached run / fresh rerun of the identical command) | 67.69% / 69.54% | 85.7% / 86.7% |
| gpt-audio-1.5 hears the clip + 6 hyps | 65.23% | 76.2% |
| gpt-audio-1.5 audio only (as a transcriber) | 31.08% | 24.8% |
| text fusion + audio-only output as 7th hyp | 68.62% | 83.8% |
| two-stage (audio fusion output as 7th hyp) | 67.54% | 85.7% |
| gpt-4o-transcribe prompted with the soup text (mostly echoes the prompt) | 57.85% | 70.5% |
| text fusion + prompted gpt-4o-transcribe as 7th hyp | 67.38% | 85.7% |

- An audio-capable chat model that hears the clip overrides hypothesis consensus with its own mishearings
  (snobka/knopka, "6 manat" for "46 manat", regrouped digits); as a transcriber it is unusable for Azerbaijani.
  Not adopted; `llm_correct.py` keeps `--audio-packet/--no-hyps` for future audio models.
- Noise floor: two identical gpt-5.6-sol runs differ by 1.9 points on 650 dev words (67.69 vs 69.54), so every
  fusion comparison within ±1 point in this log (prompt variants, 6 vs 7 hypotheses) is within run-to-run noise.
  Only the context-prompt removal (+4.6 on the first pass) and the soup/LoRA model gains are clearly above it.

### Students from soup-v124 with YouTube pseudo-labels (checkpoint-300, whole-clip text, Gold v05)

| Checkpoint | Words | Numbers |
|---|---|---|
| soup-v124 (base of both runs) | 62.38% | 73.58% |
| cpu-lora-v5-yt ckpt-300 (900-step run, youtube weight 3) | 59.90% | 75.47% |
| cpu-lora-v5b-yt ckpt-300 (1200-step run, youtube weight 4) | 59.78% | 72.64% |

Step 300 is still inside the high-LR phase (previous rounds peaked at 600–900); judged again at 600 and 900.

Live agent round 2 (same day): 8 scripted customer calls (`work/live-qa/scenarios.json`, transcripts in
`work/live-qa/round1` vs `round2`) drove four fixes — acknowledgement de-duplication after a filler, no filler before
closings/short answers (decided after the decode for short utterances), telephone-only wording, Russian-loanword
comprehension ("Rasprotika" → hissəli ödəniş) — reviewed by two independent reviewers, 275 unit tests. Round 2 shows
none of the round-1 flaws; first audio 1.3–2.7 s after speech end (median ≈1.75 s).

- Pseudo-label pool after fixing the shared-manifest overwrite (per-host manifests): **170.2 h from 343 videos**
  (23,956 clips, mean agreement 0.914) in `prepared/youtube-az-v1/manifest.jsonl`. Student `cpu-lora-v6-yt170`
  (from soup-v124, youtube weight 3, 900 steps) launched on azcall-train6 (D64s_v5) with this pool; v5/v5b were
  trained on the first 40 h snapshot.
