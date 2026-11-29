#!/bin/zsh
# Söhbətgah -> v5s orchestration, detached from the Claude session. Log: ~/AzCallLocal/sohbetgah/pipeline.log
cd /Users/arif/Desktop/Projects/AzCall
source scripts/local/kaggle_env.sh
K=work/venvs/local-ai/bin/kaggle; KID=arifbabayev0520025/azcall-label-sohbetgah
S=~/AzCallLocal/sohbetgah
log() { echo "$(date '+%F %T') $*"; }
ndrive() { rclone lsf gdrive:AzCall-backup/raw/sohbetgah/audio/ 2>/dev/null | wc -l | tr -d ' '; }
kstatus() { $K kernels status $KID 2>&1 | tail -1; }
wait_kernel() {
  sleep 120
  while true; do
    st=$(kstatus); case "$st" in *COMPLETE*|*ERROR*|*CANCEL*) log "kernel: $st"; break;; esac
    sleep 300
  done
}
all_uploaded() { [ -z "$(ls $S/audio 2>/dev/null)" ] && [ -z "$(ls $S/audio16 2>/dev/null | grep -v tmp)" ]; }
until [ "$(ndrive)" -ge 40 ]; do sleep 120; done
log "run 1: $(ndrive) episodes on Drive"; $K kernels push -p training/tts/kaggle/sohbetgah 2>&1 | tail -1
wait_kernel
until all_uploaded; do sleep 120; done
log "run 2: all $(ndrive) episodes on Drive"; $K kernels push -p training/tts/kaggle/sohbetgah 2>&1 | tail -1
wait_kernel
rclone cat gdrive:AzCall-backup/prepared/sohbetgah-v1/stats.json 2>/dev/null
log "post-label: scoring + selection + training kernel"
~/AzCallLocal/post_label_sohb.sh
log "pipeline done"
