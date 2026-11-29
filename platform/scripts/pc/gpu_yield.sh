#!/bin/bash
# Runs a background GPU job (DPO candidates, eval synthesis, labelling) on the home PC so that the AzCall Studio demo always
# wins: the job's process group is frozen (SIGSTOP) while the demo is in use - a live-agent WebSocket is open, or the
# tts-server is busy / got a request in the last IDLE_S seconds - and resumed (SIGCONT) after IDLE_S quiet seconds.
# A frozen job keeps its GPU memory but uses no GPU time, so demo latency is unchanged (measured: an unfrozen
# gen_candidates.py next to the demo pushed one TTS request from 1.9 s to 126 s).
# Gentle mode (owner, 2026-10-16: no BIOS/hardware changes; the PC hard-reset 3x under sustained GPU+CPU load): with
# DUTY_RUN_S / DUTY_PAUSE_S the job also runs in bursts (e.g. 20 s on, 10 s frozen), lowering average and peak power.
# Usage: gpu_yield.sh <command> [args...]      Env: IDLE_S (60), DUTY_RUN_S (0 = off), DUTY_PAUSE_S (10)
set -u
IDLE_S=${IDLE_S:-60}
DUTY_RUN_S=${DUTY_RUN_S:-0}; DUTY_PAUSE_S=${DUTY_PAUSE_S:-10}; cycle_t0=$(date +%s); paused=0
setsid "$@" &
PID=$!
trap 'kill -CONT -- -$PID 2>/dev/null; kill -TERM -- -$PID 2>/dev/null; exit 143' INT TERM
last_req=-1; last_busy=0; frozen=0
log() { echo "$(date '+%F %T') gpu_yield: $*"; }
while kill -0 $PID 2>/dev/null; do
  h=$(curl -s -m 2 http://127.0.0.1:8000/health 2>/dev/null)
  req=$(echo "$h" | python3 -c 'import json,sys
try:
    d=json.load(sys.stdin); print(d["counters"]["requests"], int(d["queue"]["busy"] or d["queue"]["waiting"] > 0))
except Exception: print("-1 0")' 2>/dev/null)
  n=${req% *}; b=${req#* }
  live=$(ss -Htn state established '( sport = :8095 )' 2>/dev/null | wc -l)
  now=$(date +%s)
  if [ "$b" = 1 ] || [ "$live" -gt 0 ] || { [ "$n" != "$last_req" ] && [ "$last_req" != -1 ]; }; then last_busy=$now; fi
  last_req=$n
  # duty cycle: "paused" = inside the pause part of a run/pause cycle
  if [ "$DUTY_RUN_S" -gt 0 ]; then
    el=$(( (now - cycle_t0) % (DUTY_RUN_S + DUTY_PAUSE_S) ))
    [ $el -ge "$DUTY_RUN_S" ] && paused=1 || paused=0
  fi
  if [ $((now - last_busy)) -lt "$IDLE_S" ] || [ $paused = 1 ]; then
    [ $frozen = 0 ] && { kill -STOP -- -$PID 2>/dev/null; frozen=1; [ $paused = 0 ] && log "demo active: job frozen"; }
  else
    [ $frozen = 1 ] && { kill -CONT -- -$PID 2>/dev/null; frozen=0; }
  fi
  sleep 1
done
wait $PID
