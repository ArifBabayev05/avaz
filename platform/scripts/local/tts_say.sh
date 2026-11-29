#!/bin/zsh
# Say any Azerbaijani text with the current best AzCall voice on this Mac (owner's reference voice), then play it.
# Chunking (rerank.plan_chunks): one chunk per sentence, long sentences cut at commas into balanced pieces of <= 14
# normalised words (the T3 decoder stops early on long inputs); a sentence of <= 3 words ("Hə, tapdım.", "Sağ olun.")
# is spoken together with the next sentence, or the previous one when it is the last or the next one is too long (up
# to 15 words); a sentence without words ("...") stays with its neighbour. Chunks are synthesised separately (best of
# N takes each, STT-reranked: training/tts/chatterbox/rerank.py) and joined with pauses:
# AZCALL_TTS_SENT_PAUSE after a sentence end, the shorter AZCALL_TTS_CLAUSE_PAUSE after a comma split. The voice starts
# after AZCALL_TTS_LEAD_MS of silence with a 15 ms fade-in (owner: "start a bit slower").
# Apple-GPU lock: this script takes scripts/local/with_mps_lock.sh itself for the synthesis (and says so when it has to
# wait). Wrapping it in with_mps_lock.sh as well is detected (the caller's lock is reused, no deadlock); a caller that
# holds the lock some other way sets AZCALL_MPS_LOCK_HELD=1.
# Usage: scripts/local/tts_say.sh "Salam, bankın dəstək xidmətidir." [run]   (run = az-t3-v4 | az-t3-v3 | ...)
# Env: AZCALL_TTS_BEST_OF (3; 1 = one take per chunk, ~3x faster), AZCALL_TTS_EARLY_ACCEPT (1; 0 = always make all
#      takes), AZCALL_TTS_LEAD_MS (200), AZCALL_TTS_SENT_PAUSE (0.3), AZCALL_TTS_CLAUSE_PAUSE (0.15),
#      AZCALL_TTS_REPETITION_GUARD (relaxed | upstream; cb_models.set_repetition_guard), AZCALL_TTS_EXAGGERATION (0.5),
#      AZCALL_TTS_CFG (0.5), AZCALL_TTS_TEMPO (1.0), AZCALL_TTS_NO_PLAY=1 (do not play).
#      The pre-2026-10-14 takes need AZCALL_TTS_BEST_OF=1 AZCALL_TTS_REPETITION_GUARD=upstream AZCALL_TTS_LEAD_MS=0
#      AZCALL_TTS_CLAUSE_PAUSE=0.3 (BEST_OF=1 alone still uses the relaxed guard and the lead-in).
# Output: work/tts-say/<timestamp>/say.wav (+ arif/NN.wav per chunk, results.jsonl with STT read-back and WER, synth.log)
set -e
cd "$(dirname "$0")/../.."
TEXT=${1:?text}; RUN=${2:-$(cat work/tts-eval/.best-run 2>/dev/null || echo az-t3-v4)}
OUT="work/tts-say/$(date +%Y%m%d-%H%M%S)"; mkdir -p "$OUT"
CKPT="work/tts-eval/ckpt-$RUN-best"
[ -f "$CKPT/export.json" ] || { echo "no local checkpoint for $RUN - run scripts/local/tts_sample_best.sh $RUN first"; exit 1; }
BEST_OF=${AZCALL_TTS_BEST_OF:-3}
TEXT="$TEXT" SENT_PAUSE="${AZCALL_TTS_SENT_PAUSE:-0.3}" CLAUSE_PAUSE="${AZCALL_TTS_CLAUSE_PAUSE:-0.15}" \
  work/venvs/local-ai/bin/python - "$OUT/sentence.txt" "$OUT/gaps.txt" <<'PY' || { rm -f "$OUT"/*.txt(N); rmdir "$OUT" 2>/dev/null; exit 1; }
import os, sys
sys.path.insert(0, "training/tts/chatterbox")
from rerank import plan_chunks  # the chunk rules, shared with anything that wants the product's chunking

plan = plan_chunks(os.environ["TEXT"], sent_pause=float(os.environ["SENT_PAUSE"]), clause_pause=float(os.environ["CLAUSE_PAUSE"]))
if not plan:
    sys.exit("tts_say: nothing to say (the text has no words)")
open(sys.argv[1], "w", encoding="utf-8").write("\n".join(c for c, _ in plan) + "\n")
open(sys.argv[2], "w").write("\n".join(str(g) for _, g in plan) + "\n")
print(f"{len(plan)} chunk(s)")
PY

# Apple-GPU lock. with_mps_lock.sh is not re-entrant: if a process that started us already holds it (the caller wrapped
# tts_say in with_mps_lock.sh), taking it again would block forever, so reuse the caller's lock.
LOCK=/tmp/azcall-mps.lock
lock_held_by_caller() {
  # with_mps_lock.sh exports the holder pid; only a live holder counts (a stale or legacy "1" value is ignored)
  [[ -n "$AZCALL_MPS_LOCK_HELD" && "$AZCALL_MPS_LOCK_HELD" != 1 ]] && kill -0 "$AZCALL_MPS_LOCK_HELD" 2>/dev/null && return 0
  local holders pid=$PPID
  holders=" $(lsof -t "$LOCK" 2>/dev/null | tr '\n' ' ') "
  [[ "$holders" == *[0-9]* ]] || return 1
  while [[ -n "$pid" && "$pid" -gt 1 ]]; do
    [[ "$holders" == *" $pid "* ]] && return 0
    pid=$(ps -o ppid= -p "$pid" 2>/dev/null | tr -d ' ')
  done
  return 1
}
if lock_held_by_caller; then
  echo "tts_say: the calling process holds the Apple-GPU lock - using it" >&2
  SYNTH=(work/venvs/local-ai/bin/python)
else
  if ! python3 -c 'import fcntl, sys; fcntl.flock(open(sys.argv[1], "a"), fcntl.LOCK_EX | fcntl.LOCK_NB)' "$LOCK" 2>/dev/null; then
    echo "tts_say: waiting for the Apple-GPU lock ($LOCK; another TTS/training job is running). Processes using it:" >&2
    for p in $(lsof -t "$LOCK" 2>/dev/null); do ps -o pid=,etime=,command= -p "$p" 2>/dev/null | cut -c1-160 >&2; done
  fi
  SYNTH=(scripts/local/with_mps_lock.sh work/venvs/local-ai/bin/python)
fi
EXTRA=()
if (( BEST_OF > 1 )); then
  EXTRA+=(--reuse-rerank-stt)
  [[ "${AZCALL_TTS_EARLY_ACCEPT:-1}" != 0 ]] && EXTRA+=(--early-accept)
fi
"${SYNTH[@]}" training/tts/chatterbox/synth_local.py \
  --ref arif=work/tts-data/chatterbox-v1/refs/arif.wav --ckpt "$CKPT" --language-token az --sentences "$OUT/sentence.txt" \
  --out "$OUT" --device auto --retries 4 --best-of "$BEST_OF" --repetition-guard "${AZCALL_TTS_REPETITION_GUARD:-relaxed}" \
  --exaggeration "${AZCALL_TTS_EXAGGERATION:-0.5}" --cfg-weight "${AZCALL_TTS_CFG:-0.5}" --tempo "${AZCALL_TTS_TEMPO:-1.0}" \
  --stt-model work/azure-mirror/models/azcall-asr-soup-v124-ct2-float16 "${EXTRA[@]}" 2>&1 \
  | tee "$OUT/synth.log" | grep --line-buffered -E '"hyp"|wer_mean|mps-lock|Error|error:' | cut -c1-300
rc=${pipestatus[1]}
if (( rc != 0 )); then
  echo "tts_say: synthesis failed (exit $rc); last lines of $OUT/synth.log:" >&2
  tail -n 12 "$OUT/synth.log" >&2
  exit 1
fi
wavs=("$OUT"/arif/*.wav(N)); n_chunks=$(grep -c . "$OUT/sentence.txt"); n_wavs=${#wavs}
(( n_chunks == n_wavs )) || { echo "tts_say: only $n_wavs of $n_chunks chunks were synthesised - not joining" >&2; exit 1; }
work/venvs/local-ai/bin/python - "$OUT" "${AZCALL_TTS_LEAD_MS:-200}" <<'PY'
import glob, sys
import soundfile as sf
sys.path.insert(0, "training/tts/chatterbox")
from cb_models import join_chunks
out, lead_ms = sys.argv[1], float(sys.argv[2])
files = sorted(glob.glob(f"{out}/arif/*.wav"))
gaps = [float(g) for g in open(f"{out}/gaps.txt").read().split()]
wavs, sr = [], 24000
for f in files:
    y, sr = sf.read(f, dtype="float32"); wavs.append(y)
sf.write(f"{out}/say.wav", join_chunks(wavs, sr, gaps, lead_ms=lead_ms, fade_ms=15.0), sr)
PY
echo "model: $RUN -> $OUT/say.wav"
[ -z "$AZCALL_TTS_NO_PLAY" ] && command -v afplay >/dev/null && afplay "$OUT/say.wav"
true
