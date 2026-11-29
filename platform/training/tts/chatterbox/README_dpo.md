# DPO stage for the Chatterbox [az] T3 fine-tune

Item 4 of `work/tts-research/naturalness_techniques_2026-10.md`: preference optimisation on top of a `train_t3.py` checkpoint so
the voice gets fewer STT errors, a native pace (~6.2 syl/s), a natural pitch range (~13 st) and no early stops. Only **T3**
is touched; S3Gen, the voice encoder and the tokenizer stay frozen, so the exported `best/` is sampled exactly like any
other run (`synth_local.py`, `scripts/local/tts_sample_best.sh`).

## Pipeline

```
best/  --gen_candidates.py-->  N samples/sentence  --score-->  reward  --pairs-->  pairs.jsonl  --dpo_t3.py-->  best/  --synth_local.py-->  listen
```

1. **generate** (`gen_candidates.py`): for every sentence x seed the T3 sampler is run the way `ChatterboxMultilingualTTS.generate()`
   runs it (same exaggeration / cfg / temperature / repetition penalty / min-p), but the raw T3 output - the speech-token
   sequence including the EOS it emitted - is kept next to the 24 kHz wav S3Gen makes from it. The tokens are the DPO target;
   every candidate records `tokens_exact` (S3Gen got exactly the saved tokens minus the final EOS) and a candidate where they
   differ (an invalid id mid-sequence) is never paired. Sampling uses the **relaxed repetition guard** by default
   (`--repetition-guard relaxed`, see below); the text goes through the `punc_norm` that `engine.generate()` uses
   (`cb_models.fix_punc_norm_case`, off unless `AZCALL_CB_FIX_DOTLESS_I=1`; recorded as `fix_dotless_i` in each `.pt`).
2. **score**: STT-proxy WER (faster-whisper CT2 soup, `synth_local.py` normalisation), `prosody_stats.stats` (F0 range in
   semitones, pause ratio), syllables/s = vowels / speech seconds, the early-stop rule (< 0.042 s per character), optional MOS.
   `r = -2*WER - min(|syl_s - 6.2|, 6)/2 - max(0, f0_range_st - 14)/6 - 3*early_stop (+ w_mos*MOS, w_mos = 0 by default)`;
   every weight is a flag (`--w-wer --w-syl --target-syl --syl-dev-cap --w-f0 --f0-cap --w-early --w-mos`).
3. **pairs**: per (reference, sentence) chosen = argmax r, rejected = argmin r, kept when `r_chosen - r_rejected >= --min-margin`
   (0.15). `--pairs-only` re-weights / re-pairs an existing `candidates.jsonl` without loading a model.
4. **dpo** (`dpo_t3.py`): policy = T3 from `--init-t3` (trainable); reference = the same weights frozen (log-probs computed once
   before the first update; `--live-ref` keeps a real frozen copy). Loss `-logsigmoid(beta * ((lp_pol_w - lp_ref_w) - (lp_pol_l - lp_ref_l)))`,
   beta 0.05, AdamW lr 3e-7, grad clip 1.0, bf16 autocast on CUDA / fp32 on MPS and CPU, `--batch-pairs` x `--grad-accum`
   pairs per step. Logs loss, implicit reward margin and accuracy (fraction of pairs with margin > 0) per step to `log.jsonl`,
   exports `<out>/best/` with `train_t3.export()` (`t3_mtl23ls_v2.safetensors` + tokenizer json + `export.json` with step and the
   DPO settings) every `--save-every` steps and at the end; `summary.json` holds the final accuracy over all pairs.
5. **sample**: `synth_local.py --ckpt <out>/best ...` unchanged.

## Repetition guard: why the candidates are sampled with `relaxed` (2026-10-14)

chatterbox 0.1.7's `AlignmentStreamAnalyzer` forces EOS as soon as the same speech token is sampled twice in a row, anywhere in
the utterance. Silence/breath tokens repeat naturally, so 60-65 % of raw v4 takes stopped early (wave 1, `training/tts/PLAN.md`)
and the takes that survived were biased towards an instant, pause-less, rushed delivery. For DPO this is doubly wrong: the
forced EOS is a logit edit of the sampler, not a token the model chose, so an early-stopped `rejected` sample pushes down an
EOS the model never wanted, and every `chosen` sample comes from the rushed survivors - the pairs teach the sampler's artefact
instead of the model's real quality. `cb_models.set_repetition_guard("relaxed")` forces EOS on a repeated token only once
the alignment says the text is read (run of 3) or after a 25-token stuck run (1 s); the other analyzer rules are kept.

- `gen_candidates.py --repetition-guard {relaxed,upstream}` (default **relaxed**) records the guard per candidate
  (`candidates.jsonl`, the `.pt` sampling dict, `summary.json`) and refuses to resume an `--out` made with another guard
  (rows without the field are the old upstream ones), so forced-EOS and relaxed candidates are never mixed.
- `dpo_colab.ipynb` therefore writes to new places: candidates `dpo/<RUN>-relaxed-cands` (the old `dpo/<RUN>-cands` were made
  with the forced-EOS rule) and `OUT_RUN = az-t3-v4-dpo-r`; the listening cells sample both checkpoints with
  `synth_local.py --repetition-guard relaxed --best-of 1` (raw takes, no lead-in), so the DPO-vs-init comparison is not
  masked by early stops or reranking. `LIMIT = 120` is unchanged.
- Sample the DPO checkpoint with the guard it was trained on (`tts_say.sh` already defaults to relaxed).

## Commands

Mac smoke test (what was verified, MPS; ~15-25 s per candidate, ~20 s per DPO step, all under `work/tts-eval/dpo-smoke/`):

```
PY=work/venvs/local-ai/bin/python
scripts/local/with_mps_lock.sh $PY training/tts/chatterbox/gen_candidates.py --ckpt work/tts-eval/ckpt-az-t3-v4-best \
    --out work/tts-eval/dpo-smoke-relaxed/cands --sentences training/tts/chatterbox/dialogue_sentences.txt --limit 2 --n 2 \
    --device auto --language-token az --exaggeration 0.5 --cfg-weight 0.5 --repetition-guard relaxed
    # --stt-model defaults to work/azure-mirror/models/azcall-asr-soup-v124-ct2-float16
$PY training/tts/chatterbox/dpo_t3.py --pairs work/tts-eval/dpo-smoke/cands/pairs.jsonl --init-t3 work/tts-eval/ckpt-az-t3-v2-best \
    --out work/tts-eval/dpo-smoke/dpo --device auto --max-steps 2 --batch-pairs 1 --grad-accum 2 --save-every 0 --train-last-layers 4
$PY training/tts/chatterbox/dpo_t3.py --pairs ... --init-t3 ... --out ... --verify-layout   # teacher-forced vs. incremental logits
$PY training/tts/chatterbox/synth_local.py --ref arif=work/tts-data/chatterbox-v1/refs/arif.wav --ckpt work/tts-eval/dpo-smoke/dpo/best \
    --language-token az --out work/tts-eval/dpo-smoke/sample --device auto --exaggeration 0.3 --cfg-weight 0.5 \
    --sentences <one-line file> --stt-model work/azure-mirror/models/azcall-asr-soup-v124-ct2-float16
```

If no pair clears the margin on a tiny run, re-pair with `--pairs-only --min-margin 0`. `--train-last-layers 4` is the Mac
setting: full-parameter AdamW (536 M fp32 params + grads + moments = 8.6 GB) pushed the 16 GB Mac into swap; with only the last
4 backbone layers + norm + speech_head trainable the run needs ~3 GB. On the A100 leave it at 0 (all parameters).

Full run (Colab A100, paths as in `train_colab.ipynb`; `BASE=/content/drive/MyDrive/AzCall-backup/tts`, code copied from
`$BASE/code/` like the notebook does, same pip cell as the notebook plus `faster-whisper jiwer`; `speechmos` is optional):

```
RUN=az-t3-v4; CODE=/content/data/code; BASE=/content/drive/MyDrive/AzCall-backup/tts
# 1-3) 300-500 sentences x 6-8 samples. Sentences: one per line, several files allowed. Write to local disk, then copy to Drive.
python $CODE/gen_candidates.py --ckpt $BASE/runs/$RUN/best --model-dir $BASE/base-model --language-token az --device cuda \
    --sentences $CODE/dpo_sentences.txt --sentences $CODE/dialogue_sentences.txt --n 6 \
    --ref arif=/content/data/chatterbox-v3/refs/arif.wav --exaggeration 0.5 --cfg-weight 0.5 --repetition-guard relaxed \
    --stt-model /content/stt/azcall-asr-soup-v124-ct2-float16 --out /content/dpo/$RUN-relaxed-cands
rsync -a /content/dpo/$RUN-relaxed-cands $BASE/dpo/    # ~250 KB per candidate: 2400 candidates ~ 0.6 GB
# 4) a few hundred steps, 4 pairs per step
python $CODE/dpo_t3.py --pairs /content/dpo/$RUN-relaxed-cands/pairs.jsonl --init-t3 $BASE/runs/$RUN/best --model-dir $BASE/base-model \
    --out $BASE/runs/$RUN-dpo-r --device cuda --beta 0.05 --lr 3e-7 --max-steps 300 --batch-pairs 2 --grad-accum 2 --save-every 100
# 5) listen / WER, same as the notebook's cell 8
python $CODE/synth_local.py --ref arif=... --ckpt $BASE/runs/$RUN-dpo-r/best --model-dir $BASE/base-model --language-token az \
    --device cuda --exaggeration 0.5 --cfg-weight 0.5 --repetition-guard relaxed --best-of 1 \
    --out $BASE/runs/$RUN-dpo-r/samples-best --stt-model /content/stt/...
```

Drive paths: checkpoints are `$BASE/runs/<run>/best` (what `tts_sample_best.sh <run>` pulls to `work/tts-eval/ckpt-<run>-best`),
the DPO output goes to `$BASE/runs/<run>-dpo-r/best` in the same layout, candidates to `$BASE/dpo/<run>-relaxed-cands/`
(`<run>-cands/` / `<run>-dpo` are the old forced-EOS generation; do not resume into them). The CT2 STT model
(`work/azure-mirror/models/azcall-asr-soup-v124-ct2-float16`, 1.5 GB) exists only on the Mac; Drive has the HF-format soup
(`AzCall-backup/models/azcall-asr-soup-v124-hf`, per `work/azure-mirror/gdrive_done.txt`). On Colab either convert it on the
runtime (`ct2-transformers-converter --model <hf dir> --output_dir /content/stt/azcall-asr-soup-v124-ct2-float16 --quantization float16`,
package `ctranslate2` comes with faster-whisper) or upload the CT2 dir once (Mac uplink ~0.6 MB/s: ~45 min). Keep the model on
local disk, not on the Drive FUSE. `--no-stt` runs without the WER term (not recommended: WER is the main intelligibility
signal). The reference wav lives in the dataset tar (`<DATASET>/refs/arif.wav`) and in `work/tts-data/chatterbox-v1/refs/arif.wav`.
Also keep `prosody_stats.py` next to the chatterbox scripts' parent dir (the scripts import it from `training/tts/`); when
copying code to Drive copy `training/tts/prosody_stats.py` into `$BASE/code/` too and run from a layout where
`../prosody_stats.py` resolves, or add its directory to `PYTHONPATH`.

## Expected runtime

- Mac M4, MPS (measured in the smoke test): candidate = ~8-15 s T3 sampling + 2 s S3Gen + 5-10 s STT on CPU + ~1 s pyin/DNSMOS
  = ~15-30 s; one DPO step with 2 pairs (B = 2 sequences, ~250 tokens) = ~20 s with all parameters (before the machine ran
  out of RAM) and a few seconds with `--train-last-layers 4`. Smoke tests only; full runs on the A100.
- Colab A100: T3 sampling ~ 2 s per 5 s sentence, S3Gen 0.3 s, STT (CT2 float16 on the GPU) 0.5 s, pyin + DNSMOS ~1 s on the
  CPU -> ~4-5 s per candidate, i.e. 400 sentences x 6 = 2400 candidates in ~3 h (the script resumes, so it can be split across
  sessions). DPO: ~1200 pair-forwards (bf16, B = 2, ~400 tokens) with backward ~0.3-0.5 s each -> 300 steps in ~10-15 min plus
  ~1 min reference pre-computation and ~1 min per export (2.1 GB to Drive).

## What the T3 log-probability is (assumptions, verified with `--verify-layout`)

All references are into `work/venvs/local-ai/lib/python3.14/site-packages/chatterbox/` (chatterbox-tts 0.1.7).

- **Sequence layout.** `T3.prepare_input_embeds` (`models/t3/t3.py:103-131`) concatenates `[cond | text | speech]` embeddings
  and feeds them to the Llama backbone as `inputs_embeds`. `cond` = `prepare_conditioning` (`t3.py:93-101`,
  `modules/cond_enc.py:64-97`): 1 speaker vector (voice encoder 256-d -> linear), 32 perceiver outputs of the 150 prompt
  speech tokens (`modules/perceiver.py:173-212`, prompt tokens embedded with `speech_emb + speech_pos_emb`), 1 emotion vector
  (`emotion_adv_fc(exaggeration)`): **34 positions**. Text = `SOT [az] graphemes EOT` with `text_pos_emb` (positions
  0..len_text-1). The speech block therefore starts at index `34 + len_text` (115 for the first smoke sentence).
- **Inference feeds BOS twice.** `T3.inference` embeds `initial_speech_tokens = [BOS]` inside `prepare_input_embeds`
  (`t3.py:259-268`, position 0) and then appends `bos_embed` again with `get_fixed_embedding(0)` (`t3.py:319-327`). The token
  sampled at loop step `i` is embedded with position `i + 1` (`t3.py:392-394`). `dpo_t3.py --bos-mode inference` (default)
  reproduces this: speech block `[BOS, BOS, s1 .. sT, (EOS)]`, positions `[0, 0, 1 .. T, (T+1)]`. `--bos-mode single` is the
  `T3.forward` / `train_t3.py` layout `[BOS, s1 ..]`, positions `[0, 1 ..]` (`t3.py:117-120`) - the layout the SFT stage used.
- **Which logits.** Final-layer hidden states (`hidden_states[-1]`, `t3.py:161`, `inference/t3_hf_backend.py:103`; equal to
  `last_hidden_state`, checked) of the speech block go through `speech_head` (`t3.py:86`); the logits at block index `k`
  predict `ids[k+1]`. The log-prob of a candidate is the sum of `log_softmax` at the positions predicting `s1 .. sT` and,
  when the sampler emitted it, `EOS` (6562, `modules/t3_config.py:12`); the first `BOS -> BOS` step is never scored. The
  sampler's logit edits - CFG `cond + w*(cond - uncond)` (`t3.py:355-358`), the alignment analyzer's EOS suppression / forced
  EOS (`inference/alignment_stream_analyzer.py:169-178`), repetition penalty, temperature, min-p / top-p (`t3.py:369-378`) -
  shape only the proposal distribution and are not part of the scored model. `--verify-layout` compares these teacher-forced
  logits with the incremental KV-cache path of `T3.inference` on the first pair: max |diff| 5e-5 at logit scale 13, argmax
  agreement 1.0, prefix embeddings identical.
- **Returned tokens.** `T3.inference` appends the sampled token before testing for EOS (`t3.py:384-390`), so the sequence it
  returns ends with EOS whenever the model stopped by itself; `generate()` strips SOS/EOS (`models/s3tokenizer/__init__.py:16-30`)
  and vocodes (`mtl_tts.py:305-315`) but never returns the tokens, which is why `gen_candidates.sample_tokens()` /
  `tokens_to_wav()` replay those exact lines (minus the Perth watermark). Speech tokens are 25 Hz S3 tokens, vocab 6561
  (`models/s3tokenizer/s3tokenizer.py:17-19`); SOS = 6561, EOS = 6562.
- **Conditioning at sampling time** (`mtl_tts.py:222-247`): voice-encoder embedding of the whole reference, prompt tokens = the
  first 6 s (`ENC_COND_LEN`, 150 tokens), `emotion_adv = exaggeration`. `gen_candidates.py` saves exactly these tensors to
  `conds/<ref>.pt` and `dpo_t3.py` rebuilds `T3Cond` from them, so policy and reference see bit-identical conditioning;
  gradients flow into the conditioning path (speech_emb, perceiver, emotion/speaker projections) as in `train_t3.py`.
- **Text tokens.** `sample_tokens` calls `chatterbox.mtl_tts.punc_norm` as installed by `cb_models.load_engine`, i.e. exactly
  what `generate()` would tokenise. By default that is chatterbox's own (a first letter ı becomes "I" -> "i", as in the SFT
  tokens of `precompute_tokens.py`); with `AZCALL_CB_FIX_DOTLESS_I=1` it keeps ı (`cb_models.chatterbox_text`). Only texts that
  start with ı differ - none of `dpo_sentences.txt` / `dialogue_sentences.txt`.
- **Dropout.** The backbone has none (`models/t3/llama_configs.py:16`); the perceiver attention has 0.1 (`perceiver.py:56-63, 98`).
  `dpo_t3.py` zeroes it (`--dropout` keeps it) so the DPO margin starts at exactly 0 and the reference log-probs can be
  pre-computed once (identical to a frozen copy since the reference never changes).
- **Hook leak.** Every `T3.inference` call registers three attention forward hooks for the alignment analyzer and never removes
  them (`alignment_stream_analyzer.py:63-84`); `cb_models.fix_alignment_hook_leak()` (installed by `load_engine`, the same fix
  every product path uses) clears a layer's old hook when the next analyzer adds its own - the same hooks
  `gen_candidates.reset_alignment_hooks()` used to clear before each call - so a 2000-candidate run does not slow down. The analyzer also switches the backbone to eager attention with
  `output_attentions=True` for the rest of the process (only the generator process).
- **Padding.** chosen and rejected share the prefix and run as one batch of 2 with right padding and no attention mask: the
  backbone is causal, so real positions never attend to the padding (same assumption as `T3.forward` / `train_t3.py`).

## Caveats

- UTMOS22 is not installed; the `speechmos` package in the venv is Microsoft's DNSMOS/PLCMOS, so the optional MOS is
  **DNSMOS OVRL** (offline ONNX), reported per candidate and off in the reward (`--w-mos 0`) by default.
- The reward uses a single ASR family (the CT2 soup); the plan asks for a cross-family ASR - add a second STT and average WER
  if one is available on the runtime.
- Only the conditional sequence log-prob is optimised; the CFG-unconditional branch (text embedding zeroed, `t3.py:114-115`)
  is left as the SFT stage trained it. Inference mixes both with `cfg_weight`, so keep sampling at the same cfg/exaggeration
  the candidates were generated with (the notebook: 0.5 / 0.5).
- With the upstream guard most early stops were the alignment analyzer forcing EOS after a two-token repetition - an EOS the
  model did not choose, scored as if it had; that is why candidates are now sampled with the relaxed guard (section above).
  Early stops that remain under relaxed are the model's own EOS and are legitimate `rejected` samples, but a handful of pairs
  with a huge reward margin (early stop vs. a good sample) can still dominate a small set - use 120+ sentences so pace/pitch
  pairs are represented too.
- Candidate wavs carry no Perth watermark (they bypass `generate()`); they are training data, not product audio.
- Running DPO on the Mac is a smoke-test facility only (AdamW over 536 M fp32 parameters on MPS); use the A100.
