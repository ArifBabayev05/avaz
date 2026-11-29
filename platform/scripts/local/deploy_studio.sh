#!/bin/zsh
# Deploy AzCall Studio (tools/studio/public + tools/studio/worker) to Cloudflare Workers:
#   https://azcall-studio.babayevv-arif05.workers.dev
# The backend (tools/demo/server.py via scripts/local/run_demo.sh) and the tunnel keeper (scripts/local/studio_tunnel.sh)
# run on the Mac; the Worker reads the current tunnel origin from KV. --config is explicit because the repo root has a
# .wrangler/deploy/config.json of the dashboard app.
set -e
cd "$(dirname "$0")/../../tools/studio/worker"
[ -f ../public/index.html ] || { echo "tools/studio/public/index.html missing"; exit 1; }
npx --no-install wrangler deploy --config wrangler.jsonc
