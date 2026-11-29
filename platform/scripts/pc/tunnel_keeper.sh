#!/bin/bash
# Keeps a cloudflared quick tunnel to the PC demo app (127.0.0.1:8900) alive and publishes its URL to the AzCall Studio
# Worker (POST <studio>/__origin, authenticated with the shared proxy secret), so the studio URL never changes.
# Checks every 60 s; replaces the tunnel when it stops answering. Usage: tunnel_keeper.sh <studio-url>
set -u
STUDIO=$1
A=$HOME/azcall
CF=$A/bin/cloudflared
SECRET=$(cat "$A/demo/.proxy-secret")
TLOG=$A/logs/cloudflared.log
log() { echo "$(date '+%F %T') $*"; }
TPID=""; URL=""
trap '[ -n "$TPID" ] && kill $TPID 2>/dev/null; exit 0' INT TERM
publish() {
  curl -s -m 15 -o /dev/null -w '%{http_code}' -X POST -A "Mozilla/5.0 AzCallPC" -H "content-type: application/json" \
    -H "x-azcall-proxy: $SECRET" -d "{\"origin\":\"$URL\"}" "$STUDIO/__origin"
}
start_tunnel() {
  [ -n "$TPID" ] && kill $TPID 2>/dev/null
  : > "$TLOG"
  "$CF" tunnel --no-autoupdate --url http://127.0.0.1:8900 >> "$TLOG" 2>&1 &
  TPID=$!; URL=""
  for _ in $(seq 1 60); do URL=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' "$TLOG" | head -1); [ -n "$URL" ] && break; sleep 1; done
  [ -z "$URL" ] && { log "no tunnel URL after 60 s"; return 1; }
  for _ in $(seq 1 30); do [ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' "$URL/login")" = 200 ] && break; sleep 3; done
  code=$(publish)
  if [ "$code" = 200 ]; then log "tunnel up, origin published"; echo "$URL" > "$A/demo/backend_origin"
  else log "WARNING: publishing the origin failed (HTTP $code)"; fi
}
start_tunnel
fails=0
while true; do
  sleep 60
  if [ "$(curl -s -m 15 -o /dev/null -w '%{http_code}' "$URL/login")" = 200 ] && kill -0 $TPID 2>/dev/null; then fails=0; continue; fi
  fails=$((fails + 1))
  [ $fails -ge 2 ] && { log "tunnel dead, replacing"; start_tunnel; fails=0; }
done
