"""Local OpenAI-compatible proxy: http://127.0.0.1:8181/v1/chat/completions -> OpenRouter (adds the Bearer key).

The live agent's local-LLM mode speaks plain HTTP without auth, so this shim keeps the key out of the agent code.
Cost guard: max_tokens is capped and the process stops forwarding once OpenRouter reports the key's spend >= BUDGET_USD.
"""
import json
import os
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KEY = Path(os.environ.get("OPENROUTER_KEY_FILE", str(ROOT / "secrets" / "openrouter.key"))).read_text().strip()
UPSTREAM = "https://openrouter.ai/api/v1"
MAX_TOKENS = int(os.environ.get("PROXY_MAX_TOKENS", "300"))
BUDGET_USD = float(os.environ.get("PROXY_BUDGET_USD", "5"))
_spend = {"usage": 0.0, "checked": 0.0}
_lock = threading.Lock()


def spend() -> float:
    with _lock:
        if time.time() - _spend["checked"] > 30:
            req = urllib.request.Request(f"{UPSTREAM}/auth/key", headers={"Authorization": f"Bearer {KEY}"})
            try:
                _spend["usage"] = float(json.load(urllib.request.urlopen(req, timeout=10))["data"]["usage"])
            except Exception:  # noqa: BLE001
                pass
            _spend["checked"] = time.time()
        return _spend["usage"]


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # quiet
        pass

    def _send(self, code, body: bytes, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, json.dumps({"ok": True, "spend_usd": spend(), "budget_usd": BUDGET_USD}).encode())
        self._send(404, b"{}")

    def do_POST(self):
        if not self.path.endswith("/chat/completions"):
            return self._send(404, b"{}")
        if spend() >= BUDGET_USD:
            return self._send(402, json.dumps({"error": f"proxy budget {BUDGET_USD} USD reached"}).encode())
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        body.setdefault("reasoning", {"enabled": False})  # spoken replies: no hidden thinking tokens
        if str(body.get("model", "")).startswith("anthropic/"):
            for k in ("temperature", "top_p", "top_k"):  # Anthropic models reject sampling params since 2026-10-21
                body.pop(k, None)
        body["max_tokens"] = min(int(body.get("max_tokens") or MAX_TOKENS), MAX_TOKENS)
        req = urllib.request.Request(f"{UPSTREAM}/chat/completions", data=json.dumps(body).encode(), method="POST",
                                     headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json",
                                              "X-Title": "Avaz local"})
        try:
            r = urllib.request.urlopen(req, timeout=120)
        except urllib.error.HTTPError as e:
            return self._send(e.code, e.read())
        ctype = r.headers.get("Content-Type", "application/json")
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            while chunk := r.readline():
                self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
        else:
            self._send(200, r.read(), ctype)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8181
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
