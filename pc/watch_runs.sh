#!/bin/bash
# Runs in WSL (rclone has the Drive token there): every 10 min checks the Colab runs on Drive. When a run has
# finished (final/export.json), its best/ checkpoint is copied to the Windows work tree and the matching eval job is
# moved from queue/hold into the GPU queue. Progress lines (eval steps) go to logs/watch_runs.log.
# Start: wsl -d Ubuntu-24.04 -e bash /mnt/c/Users/user/Desktop/Projects/Avaz/watch_runs.sh  (avaz-resume.ps1 does it)
W=/mnt/c/Users/user/Desktop/Projects/Avaz
RC=$HOME/azcall/bin/rclone
RUNS="gdrive:AzCall-backup/tts/runs"
LOG=$W/logs/watch_runs.log
declare -A CKPT=([az-t3-v6]=ckpt-avaz6 [az-t3-v7v3]=ckpt-avaz7v3 [az-t3-v6b]=ckpt-avaz6b [az-t3-v7b]=ckpt-avaz7b)
declare -A JOB=([az-t3-v6]=05-avaz6-eval [az-t3-v7v3]=05b-avaz7-eval [az-t3-v6b]=05c-avaz6b-eval [az-t3-v7b]=05d-avaz7b-eval)
log() { echo "$(date +%FT%T) $*" >> "$LOG"; }
exec 9>/tmp/avaz_watch_runs.lock
flock -n 9 || exit 0  # one watcher per WSL boot
log "watch_runs started (pid $$)"
while true; do
  for run in "${!CKPT[@]}"; do
    dst=$W/models/${CKPT[$run]}
    [ -f "$dst/t3_mtl23ls_v2.safetensors" ] && continue
    # latest eval step for progress (checkpoint-N directories)
    last=$($RC lsf "$RUNS/$run/" --dirs-only 2>/dev/null | grep -o 'checkpoint-[0-9]*' | sort -t- -k2 -n | tail -1)
    [ -n "$last" ] && [ "$last" != "$(cat "$W/logs/.watch_$run" 2>/dev/null)" ] && { log "$run at $last"; echo "$last" > "$W/logs/.watch_$run"; }
    if $RC lsf "$RUNS/$run/final/export.json" >/dev/null 2>&1 && [ -n "$($RC lsf "$RUNS/$run/final/export.json" 2>/dev/null)" ]; then
      log "$run finished: copying best/ -> models/${CKPT[$run]}"
      mkdir -p "$dst.part" && $RC copy "$RUNS/$run/best" "$dst.part" 2>>"$LOG" && mv "$dst.part" "$dst" && {
        log "$run best: $(grep -o '"step": [0-9]*\|"eval_loss": [0-9.]*' "$dst/export.json" | tr '\n' ' ')"
        [ -f "$W/queue/hold/${JOB[$run]}.ps1" ] && mv "$W/queue/hold/${JOB[$run]}.ps1" "$W/queue/" && log "released ${JOB[$run]}"
      }
    fi
  done
  sleep 600
done
