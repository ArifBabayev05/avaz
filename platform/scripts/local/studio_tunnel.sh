#!/bin/zsh
# Keeps the AzCall Studio backend reachable for the Cloudflare Worker (tools/studio/worker): runs a cloudflared quick tunnel
# to the demo server (127.0.0.1:8900), writes its https URL into the Worker's KV (key "origin"), checks the tunnel every
# 60 s and replaces it when it dies (Cloudflare drops quick tunnels after some hours: "Tunnel not found"). The studio URL
# (azcall-studio.<account>.workers.dev) therefore never changes. Start it detached so it outlives the Claude session:
#   DETACH_LOG=~/AzCallLocal/demo/logs/studio_tunnel.log ~/AzCallLocal/bin/detach scripts/local/studio_tunnel.sh
# Stop: pkill -f studio_tunnel.sh; pkill -f "cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8900"
set -u
cd "$(dirname "$0")/../.."
CF=$HOME/AzCallLocal/bin/cloudflared
KV_ID=${AZCALL_STUDIO_KV_ID:-74aad0edbbb048568aae63f1c76344d4}
PORT=${AZCALL_DEMO_PORT:-8900}
LOGS=$HOME/AzCallLocal/demo/logs; mkdir -p "$LOGS"
TLOG=$LOGS/studio_cloudflared.log
log() { echo "$(date '+%F %T') $*"; }
pkill -f "share_demo.sh" 2>/dev/null; pkill -f "cloudflared tunnel --no-autoupdate --url http://127.0.0.1:$PORT" 2>/dev/null; sleep 1
TPID=""; URL=""
cleanup() { [[ -n $TPID ]] && kill $TPID 2>/dev/null; exit 0; }
trap cleanup INT TERM
start_tunnel() {
  [[ -n $TPID ]] && kill $TPID 2>/dev/null
  : > "$TLOG"
  "$CF" tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" > "$TLOG" 2>&1 &
  TPID=$!
  URL=""
  for i in {1..60}; do
    URL=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' "$TLOG" | head -1)
    [[ -n $URL ]] && break
    sleep 1
  done
  [[ -z $URL ]] && { log "no tunnel URL after 60 s"; return 1; }
  for i in {1..30}; do  # DNS of a fresh quick tunnel needs a few seconds
    [[ $(curl -s -m 10 -o /dev/null -w '%{http_code}' "$URL/login") == 200 ]] && break
    sleep 3
  done
  if npx --no-install wrangler kv key put --namespace-id "$KV_ID" --remote origin "$URL" >/dev/null 2>>"$LOGS/studio_wrangler.err"; then
    log "tunnel up, origin published to KV"
    echo "$URL" > "$HOME/AzCallLocal/demo/backend_origin"
  else
    log "WARNING: could not write the origin to KV (wrangler login expired?) - see $LOGS/studio_wrangler.err"
  fi
}
start_tunnel
fails=0
while true; do
  sleep 60
  if ! kill -0 $TPID 2>/dev/null; then log "cloudflared exited - restarting"; start_tunnel; fails=0; continue; fi
  if ! curl -s -m 5 -o /dev/null "http://127.0.0.1:$PORT/login"; then continue; fi  # demo itself down: nothing to tunnel
  code=$(curl -s -m 15 -o /dev/null -w '%{http_code}' "$URL/login")
  if [[ $code == 200 ]]; then fails=0; else
    fails=$((fails + 1)); log "tunnel check $code ($fails)"
    (( fails >= 3 )) && { log "tunnel dead - replacing"; start_tunnel; fails=0; }
  fi
done
