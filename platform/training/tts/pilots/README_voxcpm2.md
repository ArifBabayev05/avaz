# VoxCPM2 LoRA pilot for Azerbaijani (+ owner voice) — `pilot_voxcpm2.ipynb`

A self-contained Google Colab notebook that fine-tunes **openbmb/VoxCPM2** (2B parameters, Apache-2.0, 48 kHz output,
30 languages — Azerbaijani is **not** among them; Turkish is) with **LoRA** on a ~10 h pilot subset of `chatterbox-v2`
plus every clip of the owner (`arif`), synthesises `test_sentences.txt` and `dialogue_sentences.txt` with the owner's
reference clip, and scores the output (STT-proxy WER with our `azcall-asr-soup-v124` CTranslate2 model, vowels/s as a
speaking-rate proxy). Nothing here was run on a GPU yet; the notebook was validated as nbformat 4 and every code cell
compiles.

## Sources read (2026-10-12) and how claims are marked

| Source | Used for |
|---|---|
| https://voxcpm.readthedocs.io/en/latest/finetuning/walkthrough.html | hardware numbers, rank/epoch advice, text casing |
| https://voxcpm.readthedocs.io/en/latest/finetuning/finetune.html | JSONL format, audio requirements, YAML keys, checkpoint layout, LoRA inference API |
| https://voxcpm.readthedocs.io/en/latest/finetuning/faq.html | new-language advice, overfitting advice |
| https://voxcpm.readthedocs.io/en/latest/reference/api.html | `from_pretrained` / `generate` signatures |
| https://github.com/OpenBMB/VoxCPM at commit `cce58a5b59303c9bd63d12f23afe6a49a4a80c59` (2026-10-08) | files read directly: `README.md`, `conf/voxcpm_v2/voxcpm_finetune_lora.yaml`, `scripts/train_voxcpm_finetune.py`, `scripts/test_voxcpm_lora_infer.py`, `src/voxcpm/core.py`, `src/voxcpm/model/voxcpm2.py`, `src/voxcpm/training/{data,tracker,config}.py`, `pyproject.toml` |
| https://huggingface.co/openbmb/VoxCPM2 (model card + `config.json`) | languages, license, AudioVAE rates, file list |
| PyPI `voxcpm` | latest wheel 2.0.3 (2026-05-11); it contains `voxcpm.training` but **not** `scripts/` or `conf/` |

Markers used below: **[source]** = read in the repository files at the pinned commit; **[docs]** = quoted from the
readthedocs pages as they were returned by the fetch on 2026-10-12 (the pages were read through a text extraction, so
wording is as returned, not screenshot-exact); **[unverified]** = my estimate or assumption, not confirmed by any source.

## What the notebook does (cell by cell)

| # | Cell | What happens / skip rule |
|---|---|---|
| 0 | config | every knob (run name, subset size, LoRA rank, steps, budget, inference settings, pinned commit) |
| 1 | markdown | overview |
| 2 | Drive + paths | `drive.mount('/content/drive')`, GPU detection → `BATCH_SIZE×GRAD_ACCUM` = 16×1 (≥ 38 GB VRAM) or 8×2 |
| 3 | `%%bash` install | clone VoxCPM at the pinned commit, `pip install -e` it with a **constraints file that freezes Colab's torch/torchaudio/torchvision**, plus `tensorboardX faster-whisper jiwer num2words "av>=14,<19"` |
| 4 | base model | `snapshot_download("openbmb/VoxCPM2", local_dir=/content/models/VoxCPM2)` (skipped if present); asserts AudioVAE encoder rate = 16000 |
| 5 | data pass 1 | one sequential read of the 19 GB tar extracting only `manifest.jsonl`, `refs/`, `code/`; cached on Drive under `runs/pilot-voxcpm2/data/` (skipped afterwards) |
| 6 | subset | deterministic (seed 0): all `arif` clips + random other-speaker clips of 3–12 s until 10 h; manifest `split` kept (val topped up to ≥ 64); writes `train.jsonl` / `val.jsonl` in VoxCPM format |
| 7 | data pass 2 | extract only the selected wavs (`tar -xf … -T members.txt`), or restore them from the Drive cache `pilot-wavs.tar` (~1.2 GB) written by the first run |
| 8 | markdown | training notes |
| 9 | training | writes the YAML, restores the newest Drive checkpoint if the local disk is empty, launches `scripts/train_voxcpm_finetune.py`, prints every `[train]`/`[val]` line with an ETA, mirrors complete checkpoints to Drive every 3 min, sends SIGINT at `MAX_TRAIN_MINUTES`; skipped when a checkpoint ≥ `MAX_STEPS` exists |
| 10 | checkpoint choice | lowest `val loss/total` (or `latest` / explicit step) → `best.json` |
| 11 | synthesis | loads base + LoRA, finds the transcript of `refs/arif.wav` by md5 match against the owner's clips, synthesises both lists (+ the first 3 sentences with LoRA disabled), writes `samples/<list>/NN.wav` and `samples/results.jsonl`; existing wavs are skipped |
| 12 | evaluation | faster-whisper (`language="az"`, `beam_size=5`) → WER with jiwer on normalised, punctuation-stripped, lower-cased text; vowels/s; `summary.json` |
| 13 | flush | `drive.flush_and_unmount()` |

## Data

- Input: `/content/drive/MyDrive/AzCall-backup/tts/data/chatterbox-v2.tar` → `chatterbox-v2/manifest.jsonl`
  (`id, text, text_raw, speaker, duration, split`), `chatterbox-v2/wavs/<id>.wav` (16 kHz mono PCM16, 1–30 s),
  `chatterbox-v2/refs/<speaker>.wav`. Member names are detected from the first entries of the tar (`chatterbox-v2/...`
  or `./chatterbox-v2/...`), so both layouts work.
- Pilot rule: all 156 `arif` clips (~13 min) + a seeded random sample of the other speakers' 3–12 s clips until ~10 h.
  `OWNER_REPEAT = 3` repeats the owner's rows in `train.jsonl` (same device as the project's Chatterbox recipe `arif=3`);
  the manifest's `split` field is honoured; `val.jsonl` is topped up to ≥ 64 clips from unused val rows.
- VoxCPM fine-tuning manifest **[docs, Fine-Tuning Guide → Data Preparation]**:

  ```
  {"audio": "path/to/audio1.wav", "text": "Transcript of audio 1."}
  {"audio": "path/to/audio2.wav", "text": "Transcript of audio 2.", "ref_audio": "path/to/audio1.wav"}
  {"audio": "path/to/audio3.wav", "text": "Optional fields.", "duration": 3.5, "dataset_id": 1}
  ```
  `audio` (required, relative paths resolve from the manifest directory), `text` (required), `ref_audio`, `duration`,
  `ref_duration`, `dataset_id` (optional). The loader (`src/voxcpm/training/data.py`) casts `audio` with
  `datasets.Audio(sampling_rate=16000)` **[source]**, i.e. it resamples itself; our wavs are already 16 kHz mono, so no
  librosa/soundfile resampling step is needed (the notebook prints the sample rate of one file and warns if it differs).
- We write absolute paths, `text` = the manifest's `text` field (TTS-normalised, lower-case, numbers spelled out — switch
  `TEXT_FIELD = "text_raw"` for cased text with digits), `duration` (float, so the length filter needs no file reads),
  and for 40 % of the train rows a same-speaker `ref_audio`/`ref_duration` because the guide says
  "We recommend that 30–50% of your training samples include ref_audio, so the model retains both zero-shot and
  reference-based voice cloning abilities." **[docs]**
- Casing: the walkthrough says "VoxCPM's pre-training corpus uses sentence-cased text. Feeding ALL-CAPS transcripts can
  degrade text adherence at inference time." **[docs]** — lower-case is not ALL-CAPS, and the same normaliser runs on
  the evaluation sentences, so train and inference text match. Whether sentence case would be better is **[unverified]**.
- Audio advice **[docs]**: "3–30 seconds per clip is the practical sweet spot. Very short clips (< 1s) produce unstable
  results." and "Trim trailing silence to < 0.5 seconds." — `chatterbox-v2` clips are silence-trimmed by
  `prepare_data.py`, and the 3–12 s window keeps sequences short.

## Exact VoxCPM commands and config keys the notebook relies on

Install **[source, README.md]**: `pip install voxcpm` with "Requirements: Python ≥ 3.10 (<3.13), PyTorch ≥ 2.5.0,
CUDA ≥ 12.0". `pyproject.toml` declares `torch>=2.5.0`, `torchaudio>=2.5.0`, `datasets>=3,<4`, `transformers>=4.36.2`,
`gradio>=6,<7`, … **[source]**. Because the PyPI wheel has no `scripts/` or `conf/` and the training script does
`sys.path.insert(0, project_root / "src")` **[source]**, the notebook installs the pinned checkout
(`pip install -e /content/VoxCPM`, `SETUPTOOLS_SCM_PRETEND_VERSION=2.0.3` because the package version is derived from
git tags) and keeps Colab's torch via a constraints file. `tensorboardX` is imported by the script but is not a declared
dependency **[source]**, so it is installed explicitly.

Training launch **[source, README.md § Fine-tuning]**:

```bash
# LoRA fine-tuning (parameter-efficient, recommended)
python scripts/train_voxcpm_finetune.py \
    --config_path conf/voxcpm_v2/voxcpm_finetune_lora.yaml
```

The official `conf/voxcpm_v2/voxcpm_finetune_lora.yaml` **[source]** (the notebook's YAML uses exactly these keys; our
values in the right column):

```yaml
pretrained_path: /path/to/VoxCPM2/          # -> /content/models/VoxCPM2 (snapshot of openbmb/VoxCPM2)
train_manifest: /path/to/train.jsonl        # -> /content/runs/pilot-voxcpm2/train.jsonl
val_manifest: null                           # -> /content/runs/pilot-voxcpm2/val.jsonl
sample_rate: 16000        # AudioVAE encoder input rate; must match audio_vae_config.sample_rate   (16000, asserted)
out_sample_rate: 48000    # AudioVAE decoder output rate; used for TensorBoard audio logging        (48000)
batch_size: 2                                # -> 16 (A100 40 GB) or 8 (L4 24 GB)
grad_accum_steps: 8  # effective batch size = batch_size × grad_accum_steps = 16   # -> 1 or 2 (effective 16 either way)
num_workers: 8                               # -> min(8, CPUs)
preprocessing_num_workers: 8  # Metadata reading and text tokenization workers      # -> min(8, CPUs)
num_iters: 1000                              # -> MAX_STEPS (1500)
log_interval: 10                             # 10
valid_interval: 500                          # -> 250
save_interval: 500                           # -> 250
learning_rate: 0.0001                        # 1e-4
weight_decay: 0.01                           # 0.01
warmup_steps: 100                            # 100
max_steps: 1000                              # -> MAX_STEPS (1500)
max_batch_tokens: 8192                       # 8192
max_grad_norm: 1.0        # gradient clipping max norm; 0 = disabled                # 1.0
save_path: /path/to/checkpoints/finetune_lora   # -> /content/runs/pilot-voxcpm2/ckpt (mirrored to Drive)
tensorboard: /path/to/logs/finetune_lora        # -> /content/runs/pilot-voxcpm2/logs
lambdas:
  loss/diff: 1.0
  loss/stop: 1.0
lora:
  enable_lm: true
  enable_dit: true
  enable_proj: false
  r: 32                                      # -> 64
  alpha: 32                                  # -> 64
  dropout: 0.0
# hf_model_id: "openbmb/VoxCPM2"             # -> set, with distribute: true, so lora_config.json records the HF id
# distribute: true
```

Facts verified in `scripts/train_voxcpm_finetune.py` **[source]** that the notebook depends on:

- `train(...)` accepts exactly the keys above (plus `config_path`); the YAML is loaded with `load_yaml_config` and passed
  as `train(**yaml_args)`.
- The loop is `for step in range(start_step, num_iters)`; `max_steps` is only used as `num_training_steps` of
  `get_cosine_schedule_with_warmup`. Hence the notebook sets `num_iters = max_steps = MAX_STEPS`.
- Every `save_interval` steps (including step 0) and once more after the loop (`step == num_iters`) it writes
  `save_path/step_XXXXXXX/` with `lora_weights.safetensors`, `lora_config.json`
  (`{"base_model": ..., "lora_config": {...}}`), `optimizer.pth`, `scheduler.pth`, `training_state.json` (`{"step": N}`),
  and then copies that folder to `save_path/latest/` with `shutil.copytree` (a real directory, not a symlink — so it
  would also work on the Drive FUSE mount).
- `load_checkpoint` resumes from `save_path/latest` if it exists (weights, optimizer, scheduler, step) — resuming is
  automatic when the same `save_path` is used; there is no `--resume` flag.
- `SIGINT`/`SIGTERM` trigger a checkpoint save at the current step and `os._exit(0)` — this is how the notebook's
  `MAX_TRAIN_MINUTES` guard stops a run without losing progress.
- `sample_rate` is asserted against `audio_vae.sample_rate`; with `max_batch_tokens > 0` samples longer than
  `max_batch_tokens // batch_size` estimated tokens are dropped. VoxCPM2's AudioVAE has `encoder_rates [2, 5, 8, 8]`
  (hop 640 → 25 frames/s) and `patch_size 4` **[source, config.json]**, so a 12 s clip is ~75 audio tokens + text —
  nothing in the pilot is dropped at 8192/16 = 512.
- Validation runs every `valid_interval` on at most 10 batches (`max_val_batches = 10`), logs
  `[val] step N: loss/total: …, loss/diff: …, loss/stop: …` and renders 2 TensorBoard audio samples; training lines look
  like `[train] step N: loss/diff: …, loss/stop: …, lr: …, epoch: …, grad_norm: …, log interval: …s`
  (`TrainingTracker.log_metrics`), written to stderr and to `save_path/train.log`.
- Mixed precision: `Accelerator(amp=True)` with `autocast(dtype=torch.bfloat16)`.

LoRA / training advice quoted from the docs:

- Walkthrough **[docs]**: `r: 8 # r=8 for speaker adaptation; r=32–64 for new languages`; guide **[docs]**: "`r`: LoRA
  rank (32 for speaker cloning, 64 for style/language)", "`alpha`: Scaling factor (usually `r` or `2*r`)",
  "`enable_dit`: … (recommended: `true`)". The notebook uses r = alpha = 64.
- Walkthrough **[docs]**: "1–2 epochs is almost always enough for TTS fine-tuning. The best checkpoint is often not the
  final one." and "always provide a `val_manifest`, use `valid_interval: 50`, and stop when `val/loss` turns upward.
  Keeping training within 1–3 epochs generally avoids this problem entirely." → the notebook validates and checkpoints
  every 250 steps and picks the checkpoint with the lowest val loss (`USE_CKPT = "best"`). 1500 steps × 16 ≈ 4 epochs of
  ~5.5 k rows is deliberately more than the speaker-adaptation advice, because a new language has to be learnt; lower
  `MAX_STEPS` if val loss turns upward early.
- FAQ **[docs]**: "For languages not yet supported by VoxCPM, we recommend full fine-tuning with 500+ hours of
  target-language data, mixed with some Chinese/English data to reduce forgetting. Use conservative learning rates
  (`1e-5`)." and "Increase `r` (LoRA rank) — try 32 or 64 for harder tasks like style or language adaptation." — this
  pilot deliberately tests the cheap LoRA route on 10 h; an accent is to be expected.
- FAQ **[docs]**: "Keep `training_cfg_rate=0.1` (do NOT set it to 0). Keep `weight_decay=0.01`." — both untouched.

Inference **[source, `src/voxcpm/core.py` and `scripts/test_voxcpm_lora_infer.py`]**:

```python
from voxcpm import VoxCPM
model = VoxCPM.from_pretrained(hf_model_id="/content/models/VoxCPM2", load_denoiser=False, optimize=False,
                               lora_weights_path="<ckpt dir>")     # lora_config is read from <ckpt dir>/lora_config.json
wav = model.generate(text=..., prompt_wav_path=ref, prompt_text=ref_transcript, reference_wav_path=ref,
                     cfg_value=2.0, inference_timesteps=10, normalize=False, denoise=False,
                     retry_badcase=True, retry_badcase_max_times=3, retry_badcase_ratio_threshold=6.0, seed=42)
sf.write(out, wav, model.tts_model.sample_rate)                     # 48000 for VoxCPM2
model.set_lora_enabled(False)   # baseline without the adapter;  model.load_lora(path) / model.unload_lora() also exist
```

`generate` signature **[source]**: `text, prompt_wav_path=None, prompt_text=None, reference_wav_path=None,
cfg_value=2.0, inference_timesteps=10, min_len=2, max_len=4096, normalize=False, denoise=False, retry_badcase=True,
retry_badcase_max_times=3, retry_badcase_ratio_threshold=6.0, seed=None`; `prompt_wav_path` and `prompt_text` must both
be given or both be None; `reference_wav_path` is VoxCPM2-only. The README's "Ultimate Cloning" section **[source]**:
"Provide both the reference audio and its exact transcript for audio-continuation-based cloning … For maximum cloning
similarity, pass the same reference clip to both `reference_wav_path` and `prompt_wav_path`". The notebook does exactly
that when it can recover the transcript of `refs/arif.wav`: `prepare_data.py` copies `wavs/<id>.wav` to
`refs/<speaker>.wav` unchanged, so the md5 of the ref is matched against the owner's clips and that row's `text` becomes
`prompt_text`; otherwise only `reference_wav_path` is used. `normalize=False` because VoxCPM's built-in normaliser
(`wetext` + `inflect`) is for Chinese/English; the project's `az_tts_text.normalize` (numbers, money, clock times, phone
numbers → words; looked up in Drive `tts/code/` or the tar's `code/`, with a minimal num2words fallback) runs on the
evaluation sentences instead, exactly as on the training text. The official CLI equivalent is
`python scripts/test_voxcpm_lora_infer.py --lora_ckpt <ckpt dir> --text "..." --prompt_audio ref.wav --prompt_text "..." --output out.wav` **[source]**.

## VRAM and time expectations

- VRAM **[docs, walkthrough prerequisites]**: with `batch_size=16, max_batch_tokens=8192` — "LoRA | ~20 GB VRAM",
  "SFT (full fine-tuning) | ~40 GB VRAM". The pilot's clips are ≤ 12 s (≈ 75 audio tokens + ≤ ~100 text tokens), far
  below the LibriSpeech lengths behind that number, so usage should be lower **[unverified]**. A100 40 GB runs 16×1;
  L4 24 GB runs 8×2 (auto-detected). Inference: the 2B model in bf16 plus AudioVAE, a few GB.
- Time: the docs give no throughput. **[unverified]** estimates: install ~5 min, model download ~3 min (4.6 GB),
  tar passes ~5–10 min each (19 GB read from Drive; the second run restores a 1.2 GB cache instead), training
  ~0.7–1.2 s/step on an A100 → 1500 steps ≈ 20–30 min plus ~1–2 min per validation (7×) and checkpoint writes; an L4 is
  roughly 2.5–4× slower (1–2 h). Synthesis of 23 sentences (+6 baseline) without `torch.compile` ≈ 5–10 min; evaluation
  ≈ 2 min. Total ≈ 1.5–3 GPU hours. `MAX_TRAIN_MINUTES = 150` stops training cleanly (checkpoint saved) if it runs long.
- Disk: each LoRA checkpoint (r = 64) is roughly 150 MB of adapter weights + ~2× that of AdamW state **[unverified
  size]**; 6 mirrored checkpoints ≈ 2–3 GB on Drive. Step 0 (the untrained adapter) is not mirrored.

## Evaluation protocol

- STT proxy: `faster_whisper.WhisperModel("/content/models/asr", device="cuda", compute_type="float16")` on a local copy
  of Drive `models/azcall-asr-soup-v124-ct2-float16`; `transcribe(wav, language="az", beam_size=5)`.
- WER: `jiwer.wer(words(text_model), words(hyp))` with `words(t) = " ".join(re.sub(r"[^\w\s]", " ", normalize(t)).split())`
  — the same scoring text as `training/tts/chatterbox/synth_local.py`, so numbers are compared as words on both sides and
  the figures are comparable with the Chatterbox runs (v2@2250: 0.031 on `test_sentences.txt`).
- Speaking-rate proxy: count of `aeəıioöuü` in the model's input text / seconds of audio (vowels ≈ syllables);
  real Baku conversational speech measured 6.2 syl/s (`training/tts/PLAN.md`).
- `samples/results.jsonl` rows: `list, index, lora, ckpt, file, text, text_model, prompt_text, seed, audio_seconds,
  synth_seconds, rtf, hyp, wer, vowels_per_s`; `samples/summary.json` has per-list means (and `<list>-base` for the
  LoRA-disabled baseline), the chosen checkpoint, subset stats and the GPU.

## Re-running, resuming, outputs

Every stage is idempotent: the tar passes are skipped once `runs/pilot-voxcpm2/data/` holds the manifest/refs and
`pilot-wavs.tar`; training is skipped when a checkpoint ≥ `MAX_STEPS` exists and otherwise resumes (the newest complete
Drive checkpoint is copied to the local `save_path/latest` first); synthesis skips existing wavs; evaluation skips rows
that already have `wer`. Raising `MAX_STEPS` and running again continues training (the cosine schedule is rebuilt for the
new length, so the learning rate jumps once at the resume step).

Drive layout `AzCall-backup/tts/runs/pilot-voxcpm2/`: `data/` (manifest copy, refs, `train.jsonl`, `val.jsonl`,
`subset_stats.json`, `pilot-wavs.tar`), `ckpt/step_XXXXXXX/` (+ `ckpt/train.log`), `train_config.yaml`,
`train_stdout.log`, `best.json`, `samples/<list>/NN.wav`, `samples/<list>-base/NN.wav`, `samples/results.jsonl`,
`samples/summary.json`. The adapter is portable: `VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False,
lora_weights_path="<ckpt dir>")` **[docs, guide § LoRA Inference — Python API]**.

## Uncertainties and things that could not be verified

1. **Docs vs. code drift.** The readthedocs pages were read through a text extraction (quotes are as returned); the
   repository files were read directly at commit `cce58a5b` (2026-10-08). PyPI 2.0.3 (2026-05-11) is older than that
   commit; the notebook therefore installs the pinned checkout rather than the wheel. If the maintainers change the
   script's config keys, bump `VOXCPM_COMMIT` only after re-checking `scripts/train_voxcpm_finetune.py`.
2. **Throughput and Drive read speed** are estimates; the notebook prints an ETA from the script's own `log interval`
   after the first 10 steps. Budget guard: `MAX_TRAIN_MINUTES`.
3. **Colab environment**: VoxCPM wants Python < 3.13 and the heavy dependencies (`gradio>=6,<7`, `funasr`,
   `modelscope`, `datasets<4`) may take a few minutes to resolve; the constraints file keeps Colab's torch, but if Colab's
   `datasets` is a 4.x build it will be downgraded to 3.x (the loader decodes audio through `datasets.Audio`). The cell
   after the install prints Python/torch/CUDA/voxcpm/datasets/av versions so a mismatch is visible immediately.
   Local checks done without a GPU: nbformat validation, `py_compile` of every cell, `bash -n` of the install cell, and a
   dry run of the subset selection, checkpoint mirror/restore/skip logic, checkpoint choice and text pipeline on fake data
   (`scratchpad/dryrun_pilot_voxcpm2.py`, not part of the repo).
4. **LoRA for a new language on 10 h** is against the FAQ's recommendation (full SFT, 500+ h); this is a pilot to
   measure how far LoRA r = 64 gets. Expect an accent; judge by listening, not only WER.
5. **`prompt_text` concatenation**: the model builds `prompt_text + target_text` with no separator **[source]**, so the
   notebook appends a space to the prompt transcript; whether that is optimal is untested.
6. **Owner oversampling (`OWNER_REPEAT = 3`) and `REF_AUDIO_FRACTION = 0.4`** are project choices; the docs only give the
   30–50 % `ref_audio` recommendation for cloning retention, not for language learning.
7. **Tar layout**: member prefix (`chatterbox-v2/` vs `./chatterbox-v2/`) is detected from the first entries; the
   `code/` directory inside the tar is optional (the normaliser is also looked up in Drive `tts/code/`, then a minimal
   num2words fallback is used — `num2words` has an `az` table, checked locally).
8. **Validation loss as checkpoint selector** is the toolkit's recommendation but was a weak proxy in the project's
   Chatterbox runs (eval CE vs. WER disagreed); `USE_CKPT` can be set to `"latest"` or a step number.
9. **Checkpoint sizes** and the exact VRAM at 12 s clips are not measured.
10. The step-0 validation gives the untouched model's val loss (printed as a baseline); the step-0 checkpoint is written
    by the script but deliberately not mirrored.
