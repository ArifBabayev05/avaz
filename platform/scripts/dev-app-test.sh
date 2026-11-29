#!/bin/bash
# Run the AzCall dashboard locally against the test engine on Azure (azcall-app VM).
# Opens an SSH tunnel 127.0.0.1:8080 -> VM:8080, so no engine port is exposed to the internet,
# then starts the dashboard with the test tenant keys from .env.app-test.
set -euo pipefail
cd "$(dirname "$0")/.."
VM_IP="${AZCALL_APP_VM_IP:-20.91.142.250}"
# Local end of the tunnel: 18080 by default, because 8080 is often taken by other local software (a java process held it on
# 2026-10-15, answered /health with "Not Found", and the dashboard was silently pointed at it).
ENGINE_PORT="${AZCALL_APP_ENGINE_PORT:-18080}"
engine_ok() { curl -s --max-time 2 "http://127.0.0.1:${ENGINE_PORT}/health" | grep -q '"status"'; }
if ! engine_ok; then
  if ! ssh -f -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ConnectTimeout=8 \
      -L "${ENGINE_PORT}:127.0.0.1:8080" "azcall@${VM_IP}"; then
    echo "WARNING: no SSH tunnel to the test engine on ${VM_IP} (VM stopped? Azure subscription read-only since 2026-10-11)." >&2
    echo "         The dashboard starts anyway; its engine calls will fail until the VM is back." >&2
  fi
fi
set -a; source .env.app-test; set +a
export ENGINE_PORT
# The Cloudflare dev runtime reads worker env from .dev.vars (and then ignores .env), so write the
# test keys there for the lifetime of this server only; the normal `npm run dev` keeps using .env.
python3 - <<'EOF'
import json, os
api = next(iter(json.loads(os.environ["AZCALL_TENANT_KEYS_JSON"]).values()))
pii = next(iter(json.loads(os.environ["AZCALL_TENANT_PII_KEYS_JSON"]).values()))
with open(".dev.vars", "w") as handle:
    handle.write(f"AZCALL_API_URL=http://127.0.0.1:{os.environ['ENGINE_PORT']}\nAZCALL_DASHBOARD_API_KEY={api}\nAZCALL_DASHBOARD_PII_API_KEY={pii}\n")
os.chmod(".dev.vars", 0o600)
EOF
trap 'rm -f .dev.vars' EXIT
npx vinext dev --port "${PORT:-3000}"
