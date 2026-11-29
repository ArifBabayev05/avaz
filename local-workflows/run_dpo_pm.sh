#!/bin/zsh
cd /Users/arif/Desktop/Projects/AzCall
OUT=~/AzCallLocal/runs/az-t3-v4-dpo-pm
echo "$(date +%H:%M) stopping demo"; scripts/local/run_demo.sh stop; sleep 3
echo "$(date +%H:%M) DPO"
PYTORCH_ENABLE_MPS_FALLBACK=1 scripts/local/with_mps_lock.sh work/venvs/local-ai/bin/python training/tts/chatterbox/dpo_t3.py \
  --pairs ~/AzCallLocal/dpo-cands-v4/pairs-pm.jsonl --init-t3 work/tts-eval/ckpt-az-t3-v4-best --out $OUT --device mps \
  --beta 0.05 --lr 3e-7 --max-steps 150 --batch-pairs 2 --grad-accum 2 --save-every 50 --keep-steps --language-token az > ~/AzCallLocal/dpo-pm.log 2>&1
rc=$?; echo "$(date +%H:%M) DPO exit $rc"; tail -3 ~/AzCallLocal/dpo-pm.log
if [ $rc = 0 ] && [ -f $OUT/best/export.json ]; then
  for s in best step-100; do
    n=chatterbox-v4-dpo-pm; [ $s = step-100 ] && n=chatterbox-v4-dpo-pm-s100
    scripts/local/tts_eval_suite.sh --name $n --ckpt $OUT/$s --profile baseline --repetition-guard relaxed --note "Mac MPS DPO, pace-matched pairs (85), $s" > ~/AzCallLocal/eval-$n.log 2>&1
    echo "$(date +%H:%M) eval $n exit $?"; grep -E "^\| $n " work/tts-eval/suite/leaderboard.md | cut -c1-110
  done
fi
echo "$(date +%H:%M) restarting demo"
(AZCALL_DEMO_PASSWORD=$(cat ~/AzCallLocal/demo/.password) nohup scripts/local/run_demo.sh > ~/AzCallLocal/demo/logs/run_demo.out 2>&1 &)
sleep 20; until grep -qE "Demo is running|did not become ready|refusing" ~/AzCallLocal/demo/logs/run_demo.out; do sleep 5; done
tail -1 ~/AzCallLocal/demo/logs/run_demo.out
U=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' ~/AzCallLocal/demo/logs/share.out | head -1); echo "public $(curl -s -m 15 -o /dev/null -w '%{http_code}' $U/login) $U"
