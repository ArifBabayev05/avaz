#!/bin/bash
# Push the live agent (tools/live-agent) to the dedicated live VM and restart the systemd service.
# Usage: scripts/azure/deploy_live_agent.sh [host]   (default azcall@74.241.242.222)
set -euo pipefail
HOST="${1:-azcall@74.241.242.222}"
cd "$(dirname "$0")/../.."
FILES=(tools/live-agent/server.py tools/live-agent/index.html tools/live-agent/az_tts_norm.py tools/live-agent/facts.az.txt)
scp -q -o StrictHostKeyChecking=no "${FILES[@]}" "$HOST:/tmp/"
ssh -o StrictHostKeyChecking=no "$HOST" 'set -e
  sudo /opt/live/venv/bin/pip install -q webrtcvad-wheels >/dev/null 2>&1 || true
  for f in server.py index.html az_tts_norm.py facts.az.txt; do sudo cp /tmp/$f /opt/live/$f; done
  sudo mkdir -p /opt/live/cache && sudo chmod 755 /opt/live/cache
  sudo systemctl restart azcall-live
  for i in $(seq 1 40); do sleep 3; code=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8090/ || true); [ "$code" = 200 ] && break; done
  echo "live http $code after $((i*3)) s"; systemctl is-active azcall-live
  sudo journalctl -u azcall-live --since "-3 min" --no-pager | tail -15 | cut -c1-200'
