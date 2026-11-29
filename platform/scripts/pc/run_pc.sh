#!/bin/bash
# AzCall Studio backend on the owner's home PC (WSL2 Ubuntu, RTX 4070 SUPER): the same four services as
# scripts/local/run_demo.sh on the Mac, but every model on the NVIDIA GPU:
#   tts-server  127.0.0.1:8000  product voice (Avaz = ~/azcall/models/avaz-4-dpo-pm-s100, arif.wav, relaxed guard), CUDA
#   live agent  127.0.0.1:8095  STT soup-v124 (CT2 float16 on CUDA) + Claude brain + replies via the tts-server
#   demo app    127.0.0.1:8900  anonymous test sessions with IP limits, jobs, STT/roles, call analysis
#   tunnel      cloudflared quick tunnel -> :8900, its URL is published to the studio Worker (POST /__origin with the
#               shared proxy secret), re-created when it dies. The studio URL never changes.
# Secrets (chmod 600) in ~/azcall/demo: .password .proxy-secret .anthropic-key
# Layout: ~/azcall/{repo,models,venv,demo,logs}. Every service is started with setsid so it outlives the SSH session.
# Usage: run_pc.sh [start|stop|status]
set -u
A=$HOME/azcall
R=$A/repo
PY=$A/venv/bin
DEMO=$A/demo
LOGS=$A/logs
RUN=$DEMO/run
STUDIO=${AZCALL_STUDIO_URL:-https://azcall-studio.babayevv-arif05.workers.dev}
mkdir -p "$LOGS" "$RUN" "$DEMO/uploads"

# pip-installed CUDA libraries (cuBLAS/cuDNN for CTranslate2) + the WSL driver
NV=$($PY/python -c 'import nvidia, os; print(os.path.dirname(nvidia.__file__))' 2>/dev/null || true)
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$NV/cublas/lib:$NV/cudnn/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME=$A/hf
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# GPU memory (12 GB) is shared with background jobs run under scripts/pc/gpu_yield.sh: the live agent's STT and the
# tts-server's read-back STT (chunk verify + best-of-3 rerank; fp16 on CUDA since 2026-10-17: verify on the CPU made
# studio TTS ~3x slower) are on the GPU; call analysis STT runs int8 on the CPU (28 threads). Three fp16
# copies of the same model plus a DPO generator spilled into shared memory: one TTS request took 126 s instead of 1.9 s.

up() { curl -s -m 2 -o /dev/null -w '%{http_code}' "$1" 2>/dev/null | grep -q '^200$'; }
wait_for() {  # name url seconds
  for _ in $(seq 1 "$3"); do up "$2" && return 0; sleep 1; done
  echo "$1 did not become ready in $3 s (log: $LOGS/$1.log)" >&2; return 1
}
start() {  # name cmd...
  local name=$1; shift
  setsid nohup "$@" > "$LOGS/$name.log" 2>&1 < /dev/null &
  echo $! > "$RUN/$name.pid"
}
stop_all() {
  for name in tunnel live orproxy demo diar tts; do
    f=$RUN/$name.pid; [ -f "$f" ] || continue
    pid=$(cat "$f"); rm -f "$f"
    kill -0 "$pid" 2>/dev/null && { echo "stopping $name ($pid)"; kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid"; }
  done
}

case "${1:-start}" in
  stop) stop_all; exit 0;;
  status)
    for u in tts:http://127.0.0.1:8000/health live:http://127.0.0.1:8095/ demo:http://127.0.0.1:8900/login; do
      up "${u#*:}" && echo "${u%%:*} up" || echo "${u%%:*} DOWN"; done
    cat "$DEMO/backend_origin" 2>/dev/null; exit 0;;
esac

for s in .password .proxy-secret .anthropic-key; do
  [ -s "$DEMO/$s" ] || { echo "missing $DEMO/$s" >&2; exit 1; }
done
export AZCALL_DEMO_PASSWORD="$(cat "$DEMO/.password")"
export AZCALL_DEMO_PUBLIC=1
export AZCALL_DEMO_PROXY_SECRET="$(cat "$DEMO/.proxy-secret")"
export AZCALL_DEMO_DIR=$DEMO AZCALL_DEMO_BRAIN=claude AZCALL_ANTHROPIC_KEY_FILE=$DEMO/.anthropic-key
# Live-agent brain (2026-10-25): $DEMO/.brain = anthropic (direct API, $DEMO/.anthropic-key) or openrouter (Claude through
# the spend-capped local proxy $A/bin/openrouter-proxy.py, key $DEMO/.openrouter-key). The Anthropic org hit its monthly
# usage limit on 2026-10-25 (resets 2026-11-01), so openrouter is the current setting.
BRAIN=$(cat "$DEMO/.brain" 2>/dev/null || echo anthropic)
# product voice: owner blind A/B 2026-10-17 (Avaz-5 step 1250 68 % vs Avaz-4.5 53 %); Avaz-4.5 = $A/models/avaz-4-dpo-pm-s100
CKPT=${AZCALL_TTS_CKPT:-$A/models/avaz-5-s1250}
# Studio voices 2026-10-17: male = arif-hybrid (DNSMOS 3.05 vs 2.18, slips 4.8 vs 4.1 = noise), female = female2 (3.38,
# slips 3.7-3.9). extra voices of the same model (request field "voice"): the owner's cleaner reference and female candidates from FLEURS
# az_az (CC-BY 4.0, read speech recorded for ML; one FLEURS speaker each, picked by ECAPA clusters + DNSMOS)
VOICES=""
for v in $R/work/tts-data/chatterbox-v1/refs/arif-clean.wav $A/voices/female/female[0-9].wav; do
  [ -f "$v" ] && VOICES="${VOICES:+$VOICES,}$(basename "$v" .wav)=$v"
done
# hybrid male: T3 conditioning from the product reference (slips), S3Gen sound from the owner's cleanest recordings
[ -f $R/work/tts-data/chatterbox-v1/refs/arif-clean.wav ] && \
  VOICES="$VOICES,arif-hybrid=$R/work/tts-data/chatterbox-v1/refs/arif.wav|$R/work/tts-data/chatterbox-v1/refs/arif-clean.wav"
STT=${AZCALL_STT:-$A/models/asr-soup-v124-ct2}
# second T3 for non-owner voices (2026-10-26: avaz-5 gabbles with female refs, Avaz-7 = v3 base + 51 h Söhbətgah
# voices them at a human pace). Off unless $DEMO/.alt_voices lists the voices (e.g. "female0,female1,female2").
ALT_VOICES=$(tr -d " \n" < "$DEMO/.alt_voices" 2>/dev/null || true)
ALT_CKPT=""; [ -n "$ALT_VOICES" ] && [ -f "$A/models/avaz-7-v3/t3_mtl23ls_v2.safetensors" ] && ALT_CKPT=$A/models/avaz-7-v3
[ -f "$CKPT/t3_mtl23ls_v2.safetensors" ] || { echo "voice checkpoint missing: $CKPT" >&2; exit 1; }
[ -f "$STT/model.bin" ] || { echo "STT model missing: $STT" >&2; exit 1; }

cat > "$RUN/quiet-logging.json" <<'EOF'
{"version": 1, "disable_existing_loggers": false,
 "formatters": {"f": {"format": "%(asctime)s %(levelname)s %(name)s: %(message)s"}},
 "handlers": {"h": {"class": "logging.StreamHandler", "formatter": "f"}},
 "root": {"level": "WARNING", "handlers": ["h"]},
 "loggers": {"uvicorn.access": {"level": "WARNING"}, "azcall.live": {"level": "INFO"}}}
EOF

if up http://127.0.0.1:8000/health; then echo "tts already up"; else
  echo "starting tts-server (CUDA)"
  AZCALL_TTS_CKPT=$CKPT AZCALL_TTS_REF=$R/work/tts-data/chatterbox-v1/refs/arif.wav AZCALL_TTS_DEVICE=cuda \
  AZCALL_TTS_REPETITION_GUARD=relaxed AZCALL_TTS_CACHE_DIR=$A/tts-cache AZCALL_TTS_STT_MODEL=$STT AZCALL_TTS_STT_DEVICE="${AZCALL_TTS_STT_DEVICE:-cuda}" \
  AZCALL_TTS_VOICES="${AZCALL_TTS_VOICES:-$VOICES}" \
  AZCALL_TTS_ALT_CKPT="$ALT_CKPT" AZCALL_TTS_ALT_VOICES="$ALT_VOICES" \
  AZCALL_RERANK_SCORING="${AZCALL_RERANK_SCORING:-v2}" \
  AZCALL_TTS_FAST_T3="${AZCALL_TTS_FAST_T3:-bf16}" \
    start tts "$PY/python" "$R/tools/tts-server/server.py" --host 127.0.0.1 --port 8000 --log-level warning
fi
# Sortformer speaker diarization for call analysis (tools/demo/diar_server.py, own NeMo venv), opt-in AZCALL_PC_DIAR=1:
# on the owner's 8 kHz gold clips it did not beat ECAPA + Claude per-turn roles (role DER 0.27/0.29 vs 0.27/0.27)
DIAR_URL=""
if [ "${AZCALL_PC_DIAR:-0}" = 1 ] && [ -x $A/venv-nemo/bin/uvicorn ] && [ -f $A/models/diar_streaming_sortformer_4spk-v2.1.nemo ]; then
  DIAR_URL=http://127.0.0.1:8097
  if up $DIAR_URL/health && curl -s $DIAR_URL/health | grep -q ready; then echo "diar already up"; else
    echo "starting sortformer diarization"
    (cd "$R/tools/demo" && AZCALL_SORTFORMER=$A/models/diar_streaming_sortformer_4spk-v2.1.nemo \
       start diar "$A/venv-nemo/bin/uvicorn" diar_server:app --host 127.0.0.1 --port 8097 --log-level warning)
  fi
fi
if up http://127.0.0.1:8900/login; then echo "demo already up"; else
  echo "starting demo app"
  AZCALL_DEMO_VOICES="${AZCALL_DEMO_VOICES:-male=arif-hybrid,female=female2}" AZCALL_DEMO_DIAR_URL="$DIAR_URL" \
  AZCALL_DEMO_STT=$STT AZCALL_DEMO_STT_DEVICE=cpu AZCALL_DEMO_STT_COMPUTE=int8 AZCALL_DEMO_STT_THREADS=12 AZCALL_DEMO_ECAPA_DIR=$A/models/ecapa \
    start demo "$PY/python" "$R/tools/demo/server.py" --port 8900
fi
wait_for demo http://127.0.0.1:8900/login 60 || exit 1
wait_for tts http://127.0.0.1:8000/health 600 || exit 1
if [ "$BRAIN" = openrouter ]; then
  if ! up http://127.0.0.1:8181/health; then
    echo "starting openrouter proxy"
    OPENROUTER_KEY_FILE=$DEMO/.openrouter-key PROXY_BUDGET_USD=${PROXY_BUDGET_USD:-12} start orproxy python3 "$A/bin/openrouter-proxy.py" 8181
    wait_for orproxy http://127.0.0.1:8181/health 30 || exit 1
  fi
  LLM_ENV="AZCALL_LLM_BASE_URL=http://127.0.0.1:8181/v1 AZCALL_LIVE_LLM=${AZCALL_OR_MODEL:-anthropic/claude-sonnet-5.5}"
else
  LLM_ENV="AZCALL_LIVE_LLM_PROVIDER=anthropic AZCALL_LIVE_CLAUDE_MODEL=${AZCALL_LIVE_CLAUDE_MODEL:-claude-sonnet-5-5} AZCALL_LIVE_CLAUDE_THINKING_OFF=${AZCALL_LIVE_CLAUDE_THINKING_OFF:-1} AZCALL_LIVE_CLAUDE_EFFORT=${AZCALL_LIVE_CLAUDE_EFFORT:-low} AZCALL_LLM_BASE_URL=${AZCALL_LOCAL_LLM_URL:-http://127.0.0.1:8191/v1} AZCALL_LIVE_LLM=gemma4-avaz"
fi
if up http://127.0.0.1:8095/; then echo "live already up"; else
  echo "starting live agent"
  (cd "$R/tools/live-agent" && export $LLM_ENV && \
   AZCALL_LIVE_TTS=chatterbox AZCALL_LIVE_CB_REMOTE=http://127.0.0.1:8000 AZCALL_LIVE_CB_REPETITION_GUARD=relaxed \
   AZCALL_LIVE_CB_CKPT=$CKPT AZCALL_LIVE_CB_REF=$R/work/tts-data/chatterbox-v1/refs/arif.wav \
   AZCALL_LIVE_CB_VOICE="${AZCALL_LIVE_VOICE:-arif-hybrid}" \
   AZCALL_LIVE_PERSONA_FILE=$R/tools/demo/persona.kontakt-open.az.txt AZCALL_LIVE_FEWSHOT=0 \
   AZCALL_LIVE_STT=$STT AZCALL_LIVE_STT_DEVICE=cuda AZCALL_LIVE_COMPUTE=float16 AZCALL_LIVE_THREADS=8 AZCALL_LIVE_BEAMS=1 \
   start live "$PY/uvicorn" server:app --host 127.0.0.1 --port 8095 --log-config "$RUN/quiet-logging.json")
fi
wait_for live http://127.0.0.1:8095/ 300 || exit 1
if [ -f "$RUN/tunnel.pid" ] && kill -0 "$(cat "$RUN/tunnel.pid")" 2>/dev/null; then echo "tunnel keeper already up"; else
  echo "starting tunnel keeper"
  start tunnel "$R/scripts/pc/tunnel_keeper.sh" "$STUDIO"
fi
echo "AzCall PC backend running ($(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo GPU))"
