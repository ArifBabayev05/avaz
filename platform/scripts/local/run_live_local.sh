#!/bin/bash
# Run the AzCall live voice agent fully on this Mac, without Azure:
#   STT  = our fine-tuned Whisper (CTranslate2, CPU)
#   LLM  = local model on the Apple GPU via mlx_lm.server (OpenAI-compatible, port 8181)
#   TTS  = AZCALL_LIVE_TTS (default mms):
#     mms        Meta MMS Azerbaijani (CPU) for dynamic replies. AZCALL_LIVE_NATIVE_CLIPS=1 plays the fixed clips
#                (greeting, "bir saniyə", "eşitmədim", ...) in our native voice from the v4 clip bank.
#     chatterbox our product voice for everything: Chatterbox Multilingual T3 fine-tune az-t3-v4 step 10000, reference
#                arif.wav, exaggeration 0.5, cfg 0.5, temperature 0.8, native pace (owner blind A/B 2026-10-13).
#                Each reply is streamed chunk by chunk (sentences/clauses <= 14 words, early-stop retry at
#                < 0.042 s audio/char), 150 ms lead-in before the first chunk (AZCALL_LIVE_CB_LEAD_MS), 15 ms fade-in
#                (AZCALL_LIVE_CB_FADE_MS), chunk cache in ~/AzCallLocal/liveagent/cb-chunks (AZCALL_LIVE_CB_CACHE):
#                a repeated phrase is instant. The server then holds the Apple-GPU lock for its whole life.
#                A chunk with nothing to say (an LLM emoji, "…", "—") is skipped, never synthesised or cached; a
#                barge-in stops the chunk in synthesis after its current attempt; takes outside 0.042-0.12 s/char
#                (early stop / babble) are retried and never cached.
#                Purge the chunk cache (e.g. after a bad take was cached or the base model changed):
#                  rm -rf ~/AzCallLocal/liveagent/cb-chunks      (or run with AZCALL_LIVE_CB_CACHE=off)
#                Opt-in, not owner-approved yet: AZCALL_LIVE_CB_REPETITION_GUARD=relaxed (no early-stop retries, see
#                below), AZCALL_LIVE_CB_CLAUSE_COMMA=1 (continuation intonation on clause chunks).
# Clip bank in the product voice (STT-verified, re-synthesised while WER > 0.15), once per checkpoint/settings; the
# accepted takes are recorded in tools/live-agent/cache/native-clips.json, so re-running it costs no GPU takes:
#   scripts/local/with_mps_lock.sh work/venvs/local-ai/bin/python tools/live-agent/native_clips.py
#   work/venvs/local-ai/bin/python tools/live-agent/native_clips.py --dry-run   (what it would do; no TTS model)
# The clip files do not depend on the venv: an MMS agent with AZCALL_LIVE_NATIVE_CLIPS=1 finds the same bank (and
# plays its own voice for a missing clip instead of loading Chatterbox).
# Measured on this Mac (M4, 16 GB, MPS, 2026-10-14, other agents' GPU jobs queued; bench:
#   scripts/local/with_mps_lock.sh work/venvs/local-ai/bin/python tools/live-agent/test_chatterbox_path.py --bench \
#     --guards upstream,relaxed
# fake LLM at 25 ms/token, typical 2-sentence operator replies A "Aydındır, sifarişinizi yoxladım. Kuryer bu gün saat
# altıya qədər çatdıracaq, gecikmə olsa, sizə zəng edəcəyik." and B "Bəli, hissəli ödəniş var. 3, 6 və 12 aya ..."):
#   model load 35 s + warm-up chunk and clip bank 8.6 s at server start (15 clips from cache, none synthesised).
#   product voice (upstream guard):
#     A cold: first audio after 19.4 s (the first chunk needed 4 attempts: 3 early stops forced by chatterbox's
#       2x-token-repetition EOS rule; reproducible, seeds 0-2), synthesis 32.9 s for 7.4 s audio -> RTF 4.6,
#       10.8 s silent gap mid-reply, STT WER 0.067 ("gecikmə" -> "gecimə").
#     B cold: first audio after 7.4 s (1 attempt per chunk), RTF 3.5, 11.8 s gap, STT WER 0.125 ("ilkin" -> "il üçün").
#     A again from the chunk cache: first audio after 0.10 s (heard after 0.25 s with the 150 ms lead-in), no gaps.
#   AZCALL_LIVE_CB_REPETITION_GUARD=relaxed: A cold 9.4 s to first audio (1 attempt), RTF 3.4, STT WER 0.000;
#     B is bit-identical to upstream (7.7 s, its takes never early-stopped).
#   per-chunk RTF on MPS 2.5-4.6 -> 9-12 s gaps inside every cold multi-chunk reply.
# => on the Mac the chatterbox voice is a demo (fillers cover part of the wait); live calls need a GPU (tools/tts-server).
# Usage: [AZCALL_LIVE_TTS=chatterbox] scripts/local/run_live_local.sh [mlx model id]   -> open http://localhost:8095
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$PWD
PY=$ROOT/work/venvs/local-ai/bin
MODEL="${1:-${AZCALL_LOCAL_LLM:-mlx-community/gemma-3-4b-it-4bit}}"
STT_DIR="${AZCALL_LIVE_STT:-$ROOT/work/azure-mirror/models/azcall-asr-soup-v124-ct2-float16}"
TTS="${AZCALL_LIVE_TTS:-mms}"
LOG=$ROOT/work/local-stack; mkdir -p "$LOG"

if ! curl -s -m 2 http://127.0.0.1:8181/v1/models >/dev/null; then
  echo "starting local LLM $MODEL"
  nohup "$PY/mlx_lm.server" --model "$MODEL" --host 127.0.0.1 --port 8181 > "$LOG/mlx-server.log" 2>&1 &
  for _ in $(seq 1 60); do sleep 2; curl -s -m 2 http://127.0.0.1:8181/v1/models >/dev/null && break; done
fi

cd "$ROOT/tools/live-agent"
export AZCALL_LLM_BASE_URL=http://127.0.0.1:8181/v1 AZCALL_LIVE_LLM="$MODEL" AZCALL_LIVE_TTS="$TTS" \
       AZCALL_LIVE_STT="$STT_DIR" AZCALL_LIVE_COMPUTE=float32 AZCALL_LIVE_THREADS=6 AZCALL_LIVE_BEAMS=1
echo "live agent on http://localhost:8095 (LLM $MODEL, TTS $TTS, STT $(basename "$STT_DIR"))"
if [ "$TTS" = chatterbox ]; then
  export PYTORCH_ENABLE_MPS_FALLBACK=1
  exec "$ROOT/scripts/local/with_mps_lock.sh" "$PY/uvicorn" server:app --host 127.0.0.1 --port 8095 --log-level info
fi
exec "$PY/uvicorn" server:app --host 127.0.0.1 --port 8095 --log-level info
