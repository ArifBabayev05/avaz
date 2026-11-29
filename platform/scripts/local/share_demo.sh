#!/bin/zsh
# Share the running AzCall Demo (scripts/local/run_demo.sh) through a Cloudflare quick tunnel and print its public URL
# (https://<random>.trycloudflare.com). The tunnel lives as long as this script: Ctrl-C closes it and the URL dies.
# Refuses to do anything unless AZCALL_DEMO_PASSWORD is set AND the demo on the port accepts that password (so the
# public URL never points at an unprotected page). The URL is new every time; give it only to the people who should test.
# Usage:  AZCALL_DEMO_PASSWORD='...' scripts/local/share_demo.sh        (port: AZCALL_DEMO_PORT, default 8900)
# Binary: ~/AzCallLocal/bin/cloudflared (AZCALL_CLOUDFLARED to override). Log: ~/AzCallLocal/demo/logs/tunnel.log
set -u
PORT=${AZCALL_DEMO_PORT:-8900}
CF=${AZCALL_CLOUDFLARED:-$HOME/AzCallLocal/bin/cloudflared}
LOG=$HOME/AzCallLocal/demo/logs/tunnel.log
mkdir -p "${LOG:h}"
if [[ ${#${AZCALL_DEMO_PASSWORD:-}} -lt 8 ]]; then
  echo "AZCALL_DEMO_PASSWORD is not set - not sharing anything." >&2; exit 1
fi
[[ -x $CF ]] || { echo "cloudflared not found at $CF" >&2; exit 1; }
# the demo must be up, password-protected, and accept exactly this password
code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/api/status")
[[ $code == 401 ]] || { echo "no password-protected demo on port $PORT (got HTTP $code) - start scripts/local/run_demo.sh first" >&2; exit 1; }
loc=$(curl -s -m 5 -o /dev/null -w '%{redirect_url}' --data-urlencode "password=$AZCALL_DEMO_PASSWORD" "http://127.0.0.1:$PORT/login")
[[ $loc == */ && $loc != *login* ]] || { echo "the demo on port $PORT does not accept AZCALL_DEMO_PASSWORD - not sharing" >&2; exit 1; }

: > "$LOG"
"$CF" tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" > "$LOG" 2>&1 &
CF_PID=$!
trap 'kill $CF_PID 2>/dev/null; echo; echo "tunnel closed"; exit 0' INT TERM EXIT
for _ in $(seq 1 60); do
  url=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' "$LOG" | head -1)
  [[ -n $url ]] && break
  kill -0 $CF_PID 2>/dev/null || { echo "cloudflared exited; see $LOG" >&2; exit 1; }
  sleep 1
done
[[ -n ${url:-} ]] || { echo "no tunnel URL after 60 s; see $LOG" >&2; exit 1; }
echo "AzCall Demo public URL: $url"
echo "(password protected; Ctrl-C closes the tunnel)"
wait $CF_PID
