#!/bin/bash
# Set up a dedicated AzCall Live VM: pulls the production STT model from blob, installs the agent as the
# systemd service `azcall-live` on 127.0.0.1:8090 (reach it through an SSH tunnel). Expects /tmp/server.py,
# /tmp/index.html and /tmp/live.env (AZURE_* keys) to be copied first.
set -euo pipefail
export AZCOPY_AUTO_LOGIN_TYPE=MSI
B=https://azcallmlstorage13197c0ed.blob.core.windows.net/azcall-data
apt-get update -qq && apt-get install -y -qq python3-venv >/dev/null
command -v azcopy >/dev/null || { curl -sSL https://aka.ms/downloadazcopy-v10-linux | tar -xz -C /tmp && cp /tmp/azcopy_linux_amd64_*/azcopy /usr/local/bin/; }
mkdir -p /opt/live /opt/live-model && cd /opt/live
cp /tmp/server.py /tmp/index.html . && cp /tmp/live.env .env && chmod 600 .env
MODEL="${LIVE_MODEL:-azcall-asr-soup-v1v2-ct2-float16}"
[ -f /opt/live-model/model.bin ] || azcopy copy "$B/models/$MODEL/*" /opt/live-model/ --recursive --log-level ERROR >/dev/null
grep -q '^AZCALL_LIVE_STT=' .env || echo "AZCALL_LIVE_STT=/opt/live-model" >> .env
grep -q '^AZCALL_LIVE_THREADS=' .env || echo "AZCALL_LIVE_THREADS=$(( $(nproc) - 2 ))" >> .env
[ -d venv ] || { python3 -m venv venv; venv/bin/pip install -q fastapi "uvicorn[standard]" faster-whisper numpy certifi soundfile; }
cat > /etc/systemd/system/azcall-live.service <<EOF
[Unit]
Description=AzCall Live voice agent
After=network.target
[Service]
WorkingDirectory=/opt/live
EnvironmentFile=/opt/live/.env
ExecStart=/opt/live/venv/bin/uvicorn server:app --host 127.0.0.1 --port 8090 --log-level warning
Restart=always
RestartSec=3
[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload && systemctl enable --now azcall-live >/dev/null 2>&1 && systemctl restart azcall-live
sleep 30 && systemctl is-active azcall-live && curl -s -o /dev/null -w "live http %{http_code}\n" http://127.0.0.1:8090/
