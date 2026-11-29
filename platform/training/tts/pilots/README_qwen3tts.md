# Pilot: Qwen3-TTS 12Hz fine-tune on ~10 h Azerbaijani + the owner's voice

`pilot_qwen3tts.ipynb` is a self-contained Colab notebook (A100 40 GB, Colab Pro) that fine-tunes
**Qwen3-TTS-12Hz-1.7B-Base** (QwenLM/Qwen3-TTS, Apache-2.0; `0.6B-Base` as the memory fallback) on a pilot subset of
`chatterbox-v2` plus all owner (`arif`) clips, synthesises `test_sentences.txt` / `dialogue_sentences.txt` in the owner's
voice and scores them with the project's STT-proxy WER. Written 2026-10-12 from the sources listed below; nothing in it has
been run on a GPU yet, so treat every number as an estimate and every item marked **unverified** as such.

Run it: open the notebook in Colab (account with Colab Pro), runtime A100, edit the first cell if needed, *Runtime → Run all*,
keep the tab open in your own browser (an idle/closed tab kills the runtime; the notebook resumes from Drive when re-run).
Set `SMOKE_TEST = True` for a ~15 min end-to-end check (64 rows, 6 steps) before the real run.

## Sources that were read (verified on 2026-10-12)

| What | Where |
|---|---|
| Model list, install, inference API, languages | https://github.com/QwenLM/Qwen3-TTS (README) |
| Official fine-tuning guide | https://github.com/QwenLM/Qwen3-TTS/blob/main/finetuning/README.md |
| Codec extraction script | https://raw.githubusercontent.com/QwenLM/Qwen3-TTS/main/finetuning/prepare_data.py |
| Training script | https://raw.githubusercontent.com/QwenLM/Qwen3-TTS/main/finetuning/sft_12hz.py |
| Dataset / collate (prompt layout) | https://raw.githubusercontent.com/QwenLM/Qwen3-TTS/main/finetuning/dataset.py |
| Package source (inference wrapper, modeling, config) | `qwen-tts==0.1.1` wheel from PyPI (`qwen_tts/inference/qwen3_tts_model.py`, `core/models/modeling_qwen3_tts.py`) |
| Base model card + `config.json` + file list | https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base (also `0.6B-Base`, `1.7B-CustomVoice`, `Qwen3-TTS-Tokenizer-12Hz`) |
| Community Azerbaijani fine-tune | https://huggingface.co/ughurabbasov/qwen3-tts-azerbaijani-female (`config.json`, file list; its README is a copy of the base card) |
| Community new-language fine-tune (recipe documented) | https://huggingface.co/vadimbelsky/qwen3.5-TTS-Emirati (README + `infer.py`) |
| Our earlier CPU attempt | `scripts/azure/vm_tts_finetune_owner.sh` |

## The official recipe, verbatim

From `finetuning/README.md` ("The Qwen3-TTS-12Hz-1.7B/0.6B-Base model series currently supports single-speaker fine-tuning
... Multi-speaker fine-tuning and other advanced fine-tuning features will be supported in future releases."):

1. Input JSONL, one object per line with `audio` (target wav), `text` (transcript), `ref_audio` (reference speaker wav);
   "Strongly recommended: use the same `ref_audio` for all samples."
2. Codec extraction:
   ```bash
   python prepare_data.py \
     --device cuda:0 \
     --tokenizer_model_path Qwen/Qwen3-TTS-Tokenizer-12Hz \
     --input_jsonl train_raw.jsonl \
     --output_jsonl train_with_codes.jsonl
   ```
   (`prepare_data.py` loads every `audio` with `Qwen3TTSTokenizer.encode` in batches of 32 and appends `audio_codes`,
   a `(frames, 16)` list, to each input line; the tokenizer resamples to 24 kHz itself, `dataset.py` however asserts 24 kHz
   for `ref_audio`.)
3. Training:
   ```bash
   python sft_12hz.py \
     --init_model_path Qwen/Qwen3-TTS-12Hz-1.7B-Base \
     --output_model_path output \
     --train_jsonl train_with_codes.jsonl \
     --batch_size 32 \
     --lr 2e-6 \
     --num_epochs 10 \
     --speaker_name speaker_test
   ```
   The README's one-click script uses `--batch_size 2 --lr 2e-5 --num_epochs 3`. `sft_12hz.py` has exactly these
   arguments (`--init_model_path`, `--output_model_path`, `--train_jsonl`, `--batch_size`, `--lr`, `--num_epochs`,
   `--speaker_name`), uses `Accelerator(gradient_accumulation_steps=4, mixed_precision="bf16")`, loads the model in bf16 with
   `attn_implementation="flash_attention_2"`, `AdamW(lr, weight_decay=0.01)`, grad-clip 1.0,
   `loss = talker_loss + 0.3 * sub_talker_loss`, prints the loss every 10 steps and writes `output/checkpoint-epoch-N`
   (a `shutil.copytree` of the init directory, so `--init_model_path` must be a **local directory** — an HF id fails there;
   our VM script passed an HF id), with `config.json` changed to `tts_model_type = "custom_voice"` and
   `talker_config.spk_id = {speaker_name: 3000}`, the speaker embedding of the first training batch written into
   `codec_embedding.weight[3000]`, and all `speaker_encoder.*` weights dropped.
4. Inference with the fine-tuned checkpoint:
   ```python
   tts = Qwen3TTSModel.from_pretrained("output/checkpoint-epoch-2", device_map="cuda:0", dtype=torch.bfloat16,
                                       attn_implementation="flash_attention_2")
   wavs, sr = tts.generate_custom_voice(text="...", speaker="speaker_test")
   ```

Install (README): `pip install -U qwen-tts` (PyPI 0.1.1 pins `transformers==4.57.3`, `accelerate==1.12.0`, pulls `gradio`,
and its 25 Hz tokenizer module imports `sox` and `onnxruntime` at import time), optional
`pip install -U flash-attn --no-build-isolation`.

## What the notebook does differently (and why)

The notebook keeps the official data format, the codec extraction script, the prompt layout of `dataset.py`, the loss and the
checkpoint format, but trains with its own `qwen3tts_azcall_sft.py` (written into `/content` by a `%%writefile` cell and
copied to `runs/pilot-qwen3tts/code/`). Everything below is **not official** and **unverified** until the pilot has run.

| Topic | Official `sft_12hz.py` | Pilot trainer |
|---|---|---|
| Speakers | one `ref_audio` for all rows; `ref_mels` of a batch are `torch.cat`-ed, so references must have identical length; one `spk_id` row | per-row speaker embedding from each row's own `ref_audio` (precomputed once with the frozen speaker encoder, the model's native 3 s-clone conditioning); speaker registry `arif` → row 3000 (+ the 8 most frequent dataset speakers, rows 3001…) written into the checkpoint |
| Reference clip | same clip for the whole set | per speaker the dataset's `refs/<speaker>.wav` (5–10 s, best SNR, fixed); when that clip is the row's own audio, the speaker's other clip closest to 6 s (deterministic) |
| Language | none (prefix `nothink, think_bos, think_eos`, i.e. `language="Auto"`) | `LANGUAGE_MODE="new_id"`: adds `codec_language_id["azerbaijani"] = 2075`, embedding row initialised with the mean of the 10 language rows, prefix `think, think_bos, 2075, think_eos`, speaker slot at position 7 (offsets +9 instead of +8) — the Emirati/ughurabbasov recipe; `"auto"` = official |
| Text channel | `talker.model.text_embedding(ids)` fed directly | `talker.text_projection(talker.model.text_embedding(ids))` — every inference path (`generate`, ICL prompt, trailing text) applies `text_projection`; the public SFT skips it (shapes coincide on 1.7B: 2048→2048). `TEXT_PROJECTION="off"` restores the official behaviour. Which one the pre-training used is **unverified**; the inference code is the only ground truth available |
| Precision | bf16 weights, bf16 AdamW states | fp32 master weights + bf16 autocast (`MODEL_DTYPE="float32"`): with lr 2e-6…1e-5 and bf16 weights (8-bit mantissa) most updates round to zero; `"bfloat16"` reproduces the official behaviour |
| Optimizer | AdamW fp32/bf16 states | `bitsandbytes` AdamW8bit (`OPTIMIZER="adamw8bit"`), or plain AdamW |
| Memory | none | gradient checkpointing (non-reentrant), `sdpa` attention (no flash-attn build on Colab), the 12 Hz codec is unloaded during training; `FINETUNE_MODE="lora"` (peft, r=32 on q/k/v/o/gate/up/down + trainable `codec_embedding`) as the OOM fallback — the LoRA path is the least tested part |
| Checkpoints | one full copy per epoch | `last/` (weights in training dtype + optimizer + `trainer_state.json`, every `SAVE_EVERY` steps, resumed automatically), `best/` (lowest eval loss), `final/`; all exported in bf16 in the official layout, **with** `speaker_encoder.*` kept so a checkpoint can be fine-tuned again (pass B) and used for voice cloning (load with `config.tts_model_type="base"`) |
| Schedule | constant lr, epochs | linear warm-up then constant, `MAX_STEPS`, `MAX_TRAIN_MINUTES` (saves and stops), eval loss on the held-out rows, loss log every 10 steps + `train_log.jsonl` |
| Two passes | — | pass A: multi-speaker + owner ×3; pass B (optional, `OWNER_PASS_EPOCHS=2`, lr 5e-6): owner-only continuation from `passA/best` |

Continuing from the community checkpoint `ughurabbasov/qwen3-tts-azerbaijani-female` (0.6B, saved by the official script,
therefore without `speaker_encoder.*`) is possible with `INIT_MODEL` set to it and
`SPEAKER_ENCODER_FROM="Qwen/Qwen3-TTS-12Hz-0.6B-Base"`; its `codec_language_id` already contains `azerbaijani: 2075`, which the
trainer keeps. Untested.

## How the language is handled

Qwen3-TTS conditions the codec stream with a language token taken from `talker_config.codec_language_id`
(`chinese 2055, english 2050, german 2053, italian 2070, portuguese 2071, spanish 2054, japanese 2058, korean 2064,
french 2061, russian 2069`; the CustomVoice model adds `beijing_dialect 2074`, `sichuan_dialect 2062`). At inference
`language="Auto"` (the default when `language` is omitted) produces the 3-token prefix `codec_nothink_id, codec_think_bos_id,
codec_think_eos_id`; a named language produces `codec_think_id, codec_think_bos_id, <language id>, codec_think_eos_id`
(`modeling_qwen3_tts.py: Qwen3TTSForConditionalGeneration.generate`). The wrapper validates the name against
`get_supported_languages()`, so an unregistered language raises `ValueError: Unsupported languages: [...]`.
The official `dataset.py` reads a `language` field but ignores it: official SFT always trains the `Auto` layout.

Azerbaijani is not among the 10 languages. Both community fine-tunes of unsupported languages registered a new id:
the Emirati Arabic model documents it ("Arabic was assigned codec token ID 2072 ... set to the mean of all existing language
embeddings ... a 4-token block was introduced ... `codec_embedding_mask[7] = False` ... adjusting the sequence offsets ...
(the +9 vs. the original +8 offset)"), and `ughurabbasov/qwen3-tts-azerbaijani-female`'s `config.json` carries
`"azerbaijani": 2075` with speaker `azerbaijani_speaker: 3000` on `tts_model_type: custom_voice` (its README states nothing
about the recipe). The notebook defaults to that recipe (`LANGUAGE_MODE="new_id"`, `AZ_LANGUAGE_ID=2075`, row initialised with
the mean of the ten language rows); at inference `generate_custom_voice(..., language="azerbaijani")`. Whether row 2075 was
unused during pre-training is unknown (ids 2050–2074 are the released languages/dialects); it is overwritten anyway.
`LANGUAGE_MODE="auto"` trains the official layout without a language token (`language="Auto"` at inference) for an A/B.

The text itself is the dataset's TTS-normalised lower-case Azerbaijani Latin (numbers spelled out); the same front-end
(`tts/code/az_tts_text.py` on Drive, `num2words` lang `az`) normalises the evaluation sentences before synthesis.

## Data

* Source: `MyDrive/AzCall-backup/tts/data/chatterbox-v2.tar` (19 GB; `chatterbox-v2/manifest.jsonl`, `wavs/<id>.wav`
  16 kHz mono, `refs/<speaker>.wav`). The manifest is extracted with `tar --occurrence=1`, the selection is written to
  `runs/pilot-qwen3tts/data/selection.jsonl`, the selected members (`members.txt`) are extracted in one pass with `tar -T`,
  resampled to 24 kHz (`librosa.resample(res_type="soxr_hq")`, PCM16) and cached as `data/pilot-wav24.tar` (~1.7 GB), so a
  recycled runtime restores the audio in about a minute.
* Selection (seed 0): all `arif` rows (156, ~13 min) + random other-speaker rows with 3–12 s until 10 h total; the
  manifest's `split` is kept and topped up to 40 held-out other-speaker rows (`TOP_UP_VAL_ROWS`) for the eval loss.
* `data/pilot_raw.jsonl` rows: `{"audio", "text", "ref_audio", "speaker", "id", "duration", "split", "language"}`;
  `data/pilot_with_codes.jsonl` is the official `prepare_data.py` output (cached); the trainer reads the local splits
  `train_codes.jsonl` / `val_codes.jsonl` / `owner_codes.jsonl`.

## VRAM and time (estimates, A100 40 GB)

* 1.7B Base = 2.0 B parameters (talker 28 layers × 2048 + code predictor + speaker encoder, 3.86 GB bf16 safetensors,
  plus `speech_tokenizer/` 0.68 GB). Default config (`full`, fp32 master, AdamW8bit, grad checkpointing, batch 8×2):
  weights 8 GB + grads 8 GB + 8-bit states ~4 GB + activations 2–4 GB ≈ **22–25 GB**. `OPTIMIZER="adamw"` adds ~12 GB (tight);
  `MODEL_DTYPE="bfloat16"` + AdamW8bit ≈ 12 GB; `0.6B-Base` ≈ 9 GB; LoRA ≈ 6–8 GB.
* Sequences are short (text ~40 tokens + 12 Hz codes: 7 s ≈ 84 frames, 30 s = 360), so a step of 16 clips should take
  well under a second; ~5,500 rows (+312 oversampled owner rows) ≈ 365 steps/epoch, 4 epochs ≈ 1,460 steps ≈ **1–1.7 h**;
  `MAX_TRAIN_MINUTES=100` caps pass A. Pass B ≈ 20 steps. Data preparation (19 GB tar scan, resampling, codec extraction,
  model download) ≈ 20–30 min on the first run; synthesis + STT evaluation ≈ 10 min. Total ≈ **3 GPU hours** (Colab Pro:
  roughly 12 compute units per A100 hour).
* Drive writes: `best/` 3.9 GB bf16 per improvement (+0.7 GB `speech_tokenizer/` once per checkpoint dir), `last/` 7.7 GB fp32
  + ~4 GB optimizer every 400 steps; `drive.flush_and_unmount()` at the end is mandatory (Drive FUSE uploads asynchronously).

## Outputs (`MyDrive/AzCall-backup/tts/runs/pilot-qwen3tts/`)

```
config.json                      notebook config of the run
data/                            manifest.jsonl, selection.jsonl, members.txt, pilot_raw.jsonl, pilot_with_codes.jsonl,
                                 pilot-wav24.tar, owner_ref.json
code/qwen3tts_azcall_sft.py      trainer copy
passA/{last,best,final}/         checkpoints (official layout: config.json, model.safetensors, tokenizer files, speech_tokenizer/)
passA/train.log, train_log.jsonl, summary.json
passB/final/ (+ train.log, summary.json)
samples/<list>/NN.wav + results.jsonl (+ eval.jsonl)        owner voice, best fine-tuned checkpoint (passB/final if run)
samples-passA/<list>/            pass A best (only when pass B ran)
samples-base/<list>/             untouched Base model cloning refs/arif.wav, language Auto (A/B reference)
eval_summary.json                mean WER / vowels per second / RTF per sample set and list
```

`results.jsonl` rows: `idx, list, text_raw, text, wav, audio_sec, synth_sec, rtf, retries, checkpoint, sample_rate`.
`eval.jsonl` adds `hyp, wer, vowels, vowels_per_sec, vowels_per_sec_trimmed`.

## Evaluation

STT-proxy WER with `faster-whisper==1.2.1` on `models/azcall-asr-soup-v124-ct2-float16` (`language="az"`, `beam_size=5`,
`compute_type="float16"`); `jiwer.wer` on `words(x) = normalize(x)` with punctuation removed (lower-case, numbers spelled out —
the same function as `training/tts/chatterbox/synth_local.py`, so numbers compare equally whether the ASR writes digits or
words). Speaking rate: vowels (`aeəıioöuü`) per second of audio (also silence-trimmed); Azerbaijani has one vowel per syllable,
real Baku conversational speech measured ≈ 6.2 syl/s (`training/tts/PLAN.md`), Chatterbox v2 ≈ 7.5. Listening by the owner
decides; the A/B is `samples/` vs `samples-base/` vs the Chatterbox v3 samples.

Inference with the fine-tuned checkpoint outside the notebook:

```python
from qwen_tts import Qwen3TTSModel
tts = Qwen3TTSModel.from_pretrained(".../passB/final", device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa")
wavs, sr = tts.generate_custom_voice(text=normalize("Salam, sizə necə kömək edə bilərəm?"), speaker="arif",
                                     language="azerbaijani", max_new_tokens=600)   # language="Auto" for LANGUAGE_MODE="auto"
```
`generate_custom_voice` defaults to `non_streaming_mode=True`, which is the layout the collate trains (whole text, then codes).
Voice cloning with the fine-tuned weights: load with `Qwen3TTSConfig.from_pretrained(ckpt)` + `tts_model_type = "base"` passed
as `config=` (the checkpoint keeps `speaker_encoder.*`), then `generate_voice_clone(..., x_vector_only_mode=True)`.

## Earlier attempt and community models

* `scripts/azure/vm_tts_finetune_owner.sh` (CPU VM): resampled the owner clips to 24 kHz, wrote `{audio, text, ref_audio}` with
  one 4–9 s reference, ran the official `prepare_data.py --device cpu` and a `sed`-patched `sft_12hz.py`
  (`torch.bfloat16 → float32`, `flash_attention_2 → sdpa`, `mixed_precision="no"`) with
  `--init_model_path ughurabbasov/qwen3-tts-azerbaijani-female --batch_size 2 --lr 2e-5 --num_epochs 8 --speaker_name arif`.
  Two things would break it: the HF id in `--init_model_path` (the script `copytree`s a local directory) and the missing
  `speaker_encoder` weights in that community checkpoint (random speaker encoder → meaningless speaker embedding).
* `ughurabbasov/qwen3-tts-azerbaijani-female`: 0.6B Base, `custom_voice`, language id `azerbaijani: 2075`, one speaker
  `azerbaijani_speaker` (row 3000), full copy of the base files incl. `speech_tokenizer/`; no data, hours or hyper-parameters stated.
* `vadimbelsky/qwen3.5-TTS-Emirati`: 1.7B Base, `sft_12hz.py` recipe with the 4-token language block, AdamW lr 2e-6,
  weight decay 0.01, bf16, grad-accum 4 (effective batch ~32), clip 1.0, 10 epochs, full fine-tune, speaker encoder frozen;
  `infer.py` calls `generate_custom_voice(text=..., speaker="emirati_speaker", language="arabic", max_new_tokens=2048,
  temperature=0.9)` with `attn_implementation="sdpa"`. Its training scripts are not published.

## Uncertainties / things to watch on the first run

1. `text_projection` in the text channel (on by default) — a deliberate deviation from the public SFT script; if pass A
   diverges or sounds worse than expected, rerun with `TEXT_PROJECTION="off"` (the Emirati model was trained without it).
2. `pip install transformers==4.57.3` downgrades Colab's transformers (the package pins it); other Colab packages may warn.
   Colab's torch is kept (the package does not pin torch).
3. Step time and therefore the epoch budget are estimates; `MAX_TRAIN_MINUTES` and `MAX_STEPS` keep the run inside ~3 GPU
   hours whatever the speed. Watch the first `max mem` print: if it exceeds ~36 GB, lower `BATCH_SIZE` to 4 or switch to
   `FINETUNE_MODE="lora"` / `0.6B-Base`.
4. Multi-speaker training with per-row references is how the Base model is conditioned, but the official script was only
   published for one speaker; the registered speaker row (`arif` = mean embedding of its reference) is the same mechanism the
   official save uses, so `generate_custom_voice(speaker="arif")` should work; `samples-base/` shows what the untouched model
   does with the same reference.
5. Codec row 2075 for Azerbaijani: free in all released configs but its pre-training use is unknown.
6. `prepare_data.py` is silent until it finishes and holds all lines in memory (fine for ~5,500 rows).
7. The LoRA path (peft `modules_to_save=["talker.model.codec_embedding"]`, adapter resume, merge at export) is untested.
8. The eval loss is measured on other speakers' held-out rows; pass B (owner-only) has no eval and keeps `final/`.
9. Early-EOS outputs are retried up to twice with another seed (`0.12 s × words` threshold), a pattern needed with Chatterbox;
   whether Qwen3-TTS needs it is unknown.
