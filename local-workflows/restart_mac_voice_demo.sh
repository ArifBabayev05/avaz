#!/bin/zsh
# Restart the Mac fallback's tts-server and demo app with the studio voices (same as the home PC: male = arif-hybrid,
# female = female2) + chunk verification + Claude call roles. The live agent and the tunnel keeper are left running.
cd /Users/arif/Desktop/Projects/AzCall
D=$HOME/AzCallLocal/demo; R=work/tts-data/chatterbox-v1/refs
for s in tts demo; do f=$D/run/$s.pid; [ -f $f ] && { P=$(cat $f); pkill -TERM -P $P 2>/dev/null; kill -TERM $P 2>/dev/null; rm -f $f; }; done
sleep 8
export AZCALL_TTS_CKPT=$PWD/work/tts-eval/ckpt-$(cat work/tts-eval/.best-run)-best
AZCALL_TTS_VOICES="arif-hybrid=$PWD/$R/arif.wav|$PWD/$R/arif-clean.wav,female2=$HOME/AzCallLocal/voices/female2.wav" \
PYTORCH_ENABLE_MPS_FALLBACK=1 AZCALL_TTS_REPETITION_GUARD=relaxed DETACH_LOG=$D/logs/tts.log \
  ~/AzCallLocal/bin/detach scripts/local/with_mps_lock.sh work/venvs/local-ai/bin/python tools/tts-server/server.py --host 127.0.0.1 --port 8000 --log-level warning
AZCALL_DEMO_PASSWORD="$(cat $D/.password)" AZCALL_DEMO_PROXY_SECRET="$(cat $D/.proxy-secret)" AZCALL_DEMO_BRAIN=claude \
AZCALL_DEMO_VOICES="male=arif-hybrid,female=female2" AZCALL_DEMO_PORT=8900 DETACH_LOG=$D/logs/demo.log \
  ~/AzCallLocal/bin/detach work/venvs/local-ai/bin/python tools/demo/server.py --port 8900
sleep 5
pgrep -f "tools/demo/server.py --port 8900" | head -1 > $D/run/demo.pid
until curl -s -m 2 http://127.0.0.1:8000/health | grep -q '"ready"'; do sleep 5; done
pgrep -f "tools/tts-server/server.py --host 127.0.0.1 --port 8000" | tail -1 > $D/run/tts.pid
curl -s http://127.0.0.1:8000/health | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['status'], d['voices'])"
curl -s -o /dev/null -w "demo %{http_code}\n" http://127.0.0.1:8900/login
