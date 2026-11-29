# Chatterbox Multilingual → Azerbaijani (native-sounding TTS)

Base: `ResembleAI/chatterbox` multilingual (MIT). Only **T3** (text → speech tokens) is fine-tuned; S3Gen (vocoder) and
the voice encoder stay frozen, so any reference voice (owner, dataset speaker) still works by zero-shot cloning.
Precedent: `Tohirju/chatterbox-mtl-uzbek` (119 h, lr 1e-5, [tr] token, best at ~6k steps).

## Runbook
1. **Score + select speakers (Mac):**
   `work/venvs/local-ai/bin/python training/tts/score_clips.py --manifest work/tts-data/youtube-az-v1/manifest.jsonl --root work/tts-data --out work/tts-data/scores --dnsmos --shards 4 --shard N --threads 2` (one process per shard), then
   `training/tts/select_speakers.py --scores work/tts-data/scores --out work/tts-data/tts-v1`.
2. **Build the dataset (Mac):**
   `training/tts/chatterbox/prepare_data.py --manifest work/tts-data/tts-v1/manifest.jsonl --manifest work/tts-data/owner-voice-v1/manifest.jsonl --root work/tts-data --out work/tts-data/chatterbox-v1 --keep-all arif --pack`
   → `work/tts-data/chatterbox-v1.tar` (wavs 16 kHz, manifest, metadata.csv, refs/, code/).
3. **Upload:** `rclone copy work/tts-data/chatterbox-v1.tar gdrive:AzCall-backup/tts/data/`.
4. **Train (Colab, A100/L4):** open `train_colab.ipynb`, set `DATASET`/`RUN`, Run all. Features are precomputed on the GPU
   (`precompute_tokens.py`), then `train_t3.py` trains with eval + checkpoint every 500 steps into
   `MyDrive/AzCall-backup/tts/runs/<RUN>/` (`best/` and `final/` hold `t3_mtl23ls_v2.safetensors` + tokenizer).
   A cut session is resumed by running the cells again. Expected: ~5k–12k steps; A100 ≈ 8–15 h, L4 ≈ 3× longer.
5. **Evaluate / use (Mac):** `training/tts/chatterbox/synth_local.py --ref arif=<ref.wav> --ckpt <runs/RUN/best> --out work/tts-eval/<name> --stt-model work/azure-mirror/models/azcall-asr-soup-v124-ct2-float16`
   (STT-proxy WER + real-time factor on MPS). Listening by native speakers decides.
6. **Stage B (target voice):** `train_t3.py --init-t3 runs/<RUN>/best --oversample <speaker>=5 --lr 5e-6 --max-steps 2000`
   on the same data; keeps the language while adapting prosody to one voice.

Text normalisation (`az_tts_text.py`) runs on training text and at inference — numbers, money, dates, times, phone
numbers, ordinals, ə look-alikes. Test sentences: `test_sentences.txt`.
