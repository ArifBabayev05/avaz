#!/bin/zsh
cd /Users/arif/Desktop/Projects/AzCall
LOG=~/AzCallLocal/watch-dpo-i.log
scripts/local/tts_watch_eval.sh az-t3-v4-dpo-i chatterbox-v4-dpo-i > $LOG 2>&1 &
W=$!
stopped=0
while kill -0 $W 2>/dev/null; do
  if (( !stopped )) && grep -qE "mps-lock\] waiting|waiting for the Apple-GPU|waiting for another GPU" $LOG; then
    echo "$(date +%H:%M) eval waits for the GPU -> stopping the demo"; scripts/local/run_demo.sh stop; stopped=1
  fi
  sleep 15
done
wait $W; rc=$?
echo "$(date +%H:%M) watcher exit $rc"
if (( stopped )); then
  (AZCALL_DEMO_PASSWORD=$(cat ~/AzCallLocal/demo/.password) nohup scripts/local/run_demo.sh > ~/AzCallLocal/demo/logs/run_demo.out 2>&1 &)
  until grep -qE "Demo is running|did not become ready" ~/AzCallLocal/demo/logs/run_demo.out 2>/dev/null; do sleep 5; done
  echo "$(date +%H:%M) demo: $(tail -1 ~/AzCallLocal/demo/logs/run_demo.out)"
fi
tail -5 $LOG
