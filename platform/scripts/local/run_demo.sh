#!/bin/zsh
# AzCall Demo on this Mac: one password-protected page on http://127.0.0.1:8900 with the four owner features
# (Mətn → Səs, Səs → Mətn, Zəng yüklə, Səsdən səsə). Starts what is missing, in this order:
#   1. local LLM      mlx_lm.server 127.0.0.1:8181 (gemma-3-4b-it-4bit; AZCALL_LOCAL_LLM to change)    [Apple GPU, mlx]
#   2. product voice  tools/tts-server 127.0.0.1:8000 (Chatterbox az-t3-v4, arif.wav, ex 0.5, cfg 0.5, relaxed
#                     repetition guard) under scripts/local/with_mps_lock.sh: it holds the Apple-GPU lock for its whole
#                     life (model load ~35 s once), so it is the ONLY Chatterbox process; other GPU jobs (tts_say.sh,
#                     training) wait until the demo stops. If another job holds the lock, the server waits for it.
#   3. live agent     tools/live-agent 127.0.0.1:8095, AZCALL_LIVE_TTS=chatterbox with AZCALL_LIVE_CB_REMOTE -> the
#                     same tts-server (no second model), local STT soup-v124 (CPU), the LLM above, persona
#                     tools/demo/persona.kontakt-open.az.txt (Kontakt.az operator Aysel, any topic; AZCALL_DEMO_PERSONA
#                     to change; the order-dialogue few-shot examples are off: AZCALL_DEMO_FEWSHOT=1 turns them on)
#   4. demo app       tools/demo/server.py 127.0.0.1:8900 (login, job queue, STT/roles on the CPU, proxies to 2 and 3)
# Logs (no texts/transcripts): ~/AzCallLocal/demo/logs. Uploads: ~/AzCallLocal/demo/uploads (deleted after each job).
# Ctrl-C stops everything this script started (an LLM that was already running is left alone).
# Usage:  AZCALL_DEMO_PASSWORD='...' scripts/local/run_demo.sh        (refuses to start without a password)
#         scripts/local/run_demo.sh stop                               (stop a demo started in the background)
# Share:  scripts/local/share_demo.sh  (Cloudflare quick tunnel to port 8900)
# Env:    AZCALL_DEMO_PORT (8900), AZCALL_DEMO_LIVE_COMPUTE (int8: STT of the live agent, steadier when the Mac swaps; float32 = run_live_local.sh, ~2 s faster on an idle Mac but
#         ~2 GB more RAM; measured 4 s and 26 s per turn while swapping vs 9-11 s for int8), AZCALL_DEMO_LIVE_TTS (chatterbox = product voice for every reply;
#         mms = Meta MMS on the CPU for replies, much faster on this Mac, fixed clips still in the product voice),
#         AZCALL_DEMO_NO_LIVE=1 (skip LLM + live agent: TTS/STT/calls only, saves ~6 GB RAM).
set -u
cd "$(dirname "$0")/../.."
ROOT=$PWD
PY=$ROOT/work/venvs/local-ai/bin
DEMO=$HOME/AzCallLocal/demo
LOGS=$DEMO/logs RUN=$DEMO/run
mkdir -p "$LOGS" "$RUN" "$DEMO/uploads"
# shared secret with the Cloudflare studio Worker (tools/studio/worker): only requests carrying it may name the viewer's IP
if [[ -z "${AZCALL_DEMO_PROXY_SECRET:-}" && -f "$DEMO/.proxy-secret" ]]; then export AZCALL_DEMO_PROXY_SECRET="$(cat "$DEMO/.proxy-secret")"; fi
PORT=${AZCALL_DEMO_PORT:-8900}
MODEL=${AZCALL_LOCAL_LLM:-mlx-community/gemma-3-4b-it-4bit}
# product voice = work/tts-eval/.best-run (owner's blind A/B winner; 2026-10-15: az-t3-v4-dpo-pm-s100), unless overridden
BEST_RUN=$(cat "$ROOT/work/tts-eval/.best-run" 2>/dev/null || echo az-t3-v4)
export AZCALL_TTS_CKPT="${AZCALL_TTS_CKPT:-$ROOT/work/tts-eval/ckpt-$BEST_RUN-best}"
export AZCALL_LIVE_CB_CKPT="${AZCALL_LIVE_CB_CKPT:-$AZCALL_TTS_CKPT}"
[[ -f "$AZCALL_TTS_CKPT/t3_mtl23ls_v2.safetensors" ]] || { echo "product checkpoint missing: $AZCALL_TTS_CKPT" >&2; exit 1; }

# stop: every pid file (a demo started elsewhere); the traps below: only what THIS run started (a second run_demo.sh
# that starts right after a stop must not be killed by the first one's exit trap)
MINE=()
stop_all() {  # [mine]
  local name f pid
  for name in demo live tts llm; do
    f=$RUN/$name.pid
    [[ -f $f ]] || continue
    pid=$(cat "$f")
    [[ ${1:-} == mine && ${MINE[(Ie)$pid]} -eq 0 ]] && continue
    rm -f "$f"
    if kill -0 "$pid" 2>/dev/null; then
      echo "stopping $name (pid $pid)"
      pkill -TERM -P "$pid" 2>/dev/null; kill -TERM "$pid" 2>/dev/null
    fi
  done
}
if [[ ${1:-} == stop ]]; then stop_all; exit 0; fi

if [[ ${#${AZCALL_DEMO_PASSWORD:-}} -lt 8 ]]; then
  echo "AZCALL_DEMO_PASSWORD is not set (min 8 characters) - refusing to start." >&2
  echo "  AZCALL_DEMO_PASSWORD='...' $0" >&2
  exit 1
fi
if curl -s -m 2 -o /dev/null "http://127.0.0.1:$PORT/login"; then
  echo "something already listens on port $PORT (a demo already running? '$0 stop')" >&2; exit 1
fi
trap 'echo; stop_all mine; exit 0' INT TERM
trap 'stop_all mine' EXIT

wait_for() {  # name url seconds
  local i
  for i in $(seq 1 $3); do curl -s -m 2 -o /dev/null -w '%{http_code}' "$2" 2>/dev/null | grep -q '^200$' && return 0; sleep 1; done
  echo "$1 did not become ready in $3 s (log: $LOGS/$1.log)" >&2; return 1
}

# live-agent + mlx logs: warnings only (the INFO lines carry what the caller said)
cat > "$RUN/quiet-logging.json" <<'EOF'
{"version": 1, "disable_existing_loggers": false,
 "formatters": {"f": {"format": "%(asctime)s %(levelname)s %(name)s: %(message)s"}},
 "handlers": {"h": {"class": "logging.StreamHandler", "formatter": "f"}},
 "root": {"level": "WARNING", "handlers": ["h"]},
 "loggers": {"uvicorn.access": {"level": "WARNING"}}}
EOF

NO_LIVE=${AZCALL_DEMO_NO_LIVE:-0}
# the agent's brain: Claude when an Anthropic key file exists (AZCALL_DEMO_BRAIN=local forces the mlx model)
KEY_FILE=${AZCALL_ANTHROPIC_KEY_FILE:-$DEMO/.anthropic-key}
BRAIN=${AZCALL_DEMO_BRAIN:-$([[ -s $KEY_FILE ]] && echo claude || echo local)}
export AZCALL_DEMO_BRAIN=$BRAIN
echo "agent brain: $BRAIN"
# 1. LLM (local brain only)
if [[ $NO_LIVE != 1 && $BRAIN == local ]]; then
  if curl -s -m 2 -o /dev/null http://127.0.0.1:8181/v1/models; then
    echo "LLM already running on :8181"
  else
    echo "starting local LLM $MODEL (:8181)"
    nohup "$PY/mlx_lm.server" --model "$MODEL" --host 127.0.0.1 --port 8181 --log-level WARNING > "$LOGS/llm.log" 2>&1 &
    echo $! > "$RUN/llm.pid"; MINE+=($!)
  fi
fi

# 2. product voice (holds the Apple-GPU lock for its lifetime)
if curl -s -m 2 http://127.0.0.1:8000/health | grep -q '"ready"'; then
  echo "tts-server already running on :8000 (its own lock)"
else
  echo "starting the product voice (tts-server :8000; waits for the Apple-GPU lock if another job holds it)"
  PYTORCH_ENABLE_MPS_FALLBACK=1 AZCALL_TTS_REPETITION_GUARD=relaxed \
    nohup "$ROOT/scripts/local/with_mps_lock.sh" "$PY/python" "$ROOT/tools/tts-server/server.py" \
      --host 127.0.0.1 --port 8000 --log-level warning > "$LOGS/tts.log" 2>&1 &
  echo $! > "$RUN/tts.pid"; MINE+=($!)
fi

# 4. demo app first (so the page answers while the models load); it never touches the GPU
echo "starting the demo app (:$PORT)"
AZCALL_DEMO_PORT=$PORT nohup "$PY/python" "$ROOT/tools/demo/server.py" --port "$PORT" > "$LOGS/demo.log" 2>&1 &
echo $! > "$RUN/demo.pid"; MINE+=($!)
wait_for demo "http://127.0.0.1:$PORT/login" 30 || exit 1
echo "  demo page: http://127.0.0.1:$PORT  (password = AZCALL_DEMO_PASSWORD)"

wait_for tts http://127.0.0.1:8000/health 600 || exit 1
echo "  product voice ready"

# 3. live agent (needs the voice for its clip bank, and the LLM)
if [[ $NO_LIVE != 1 ]]; then
  if [[ $BRAIN == local ]]; then
    wait_for llm http://127.0.0.1:8181/v1/models 180 || exit 1
    BRAIN_ENV=(AZCALL_LLM_BASE_URL=http://127.0.0.1:8181/v1 AZCALL_LIVE_LLM="$MODEL")
  else
    BRAIN_ENV=(AZCALL_LIVE_LLM_PROVIDER=anthropic AZCALL_ANTHROPIC_KEY_FILE="$KEY_FILE"
               AZCALL_LIVE_CLAUDE_MODEL="${AZCALL_LIVE_CLAUDE_MODEL:-claude-opus-5-5}" AZCALL_LIVE_CLAUDE_EFFORT="${AZCALL_LIVE_CLAUDE_EFFORT:-low}")
  fi
  LIVE_TTS=${AZCALL_DEMO_LIVE_TTS:-chatterbox}
  if [[ $LIVE_TTS == mms ]]; then  # fast CPU voice for the replies, fixed clips (greeting, fillers) in the product voice
    TTS_ENV=(AZCALL_LIVE_TTS=mms AZCALL_LIVE_NATIVE_CLIPS=1)
  else
    TTS_ENV=(AZCALL_LIVE_TTS=chatterbox AZCALL_LIVE_CB_REMOTE=http://127.0.0.1:8000)
  fi
  echo "starting the live agent (:8095, reply voice: $LIVE_TTS)"
  (cd "$ROOT/tools/live-agent" && \
   env "${TTS_ENV[@]}" "${BRAIN_ENV[@]}" \
   AZCALL_LIVE_CB_REPETITION_GUARD=relaxed \
   AZCALL_LIVE_PERSONA_FILE="${AZCALL_DEMO_PERSONA:-$ROOT/tools/demo/persona.kontakt-open.az.txt}" \
   AZCALL_LIVE_FEWSHOT="${AZCALL_DEMO_FEWSHOT:-0}" \
   AZCALL_LIVE_STT="${AZCALL_LIVE_STT:-$ROOT/work/azure-mirror/models/azcall-asr-soup-v124-ct2-float16}" \
   AZCALL_LIVE_STT_MLX="${AZCALL_LIVE_STT_MLX:-$([[ -f $HOME/AzCallLocal/models/azcall-asr-soup-v124-mlx/weights.safetensors ]] && echo $HOME/AzCallLocal/models/azcall-asr-soup-v124-mlx)}" \
   AZCALL_LIVE_COMPUTE="${AZCALL_DEMO_LIVE_COMPUTE:-int8}" AZCALL_LIVE_THREADS=6 AZCALL_LIVE_BEAMS=1 \
   nohup "$PY/uvicorn" server:app --host 127.0.0.1 --port 8095 --log-config "$RUN/quiet-logging.json" \
     > "$LOGS/live.log" 2>&1) &
  echo $! > "$RUN/live.pid"; MINE+=($!)
  wait_for live http://127.0.0.1:8095/ 300 || exit 1
  echo "  live agent ready"
fi
echo
echo "AzCall Demo is running: http://127.0.0.1:$PORT   (Ctrl-C stops it; share: scripts/local/share_demo.sh)"
wait
