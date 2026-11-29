"""File exchange between this PC and cloud notebooks (Kaggle/Colab) through a cloudflared quick tunnel.

GET  /<token>/<path>            -> file from share/ (streamed)
PUT  /<token>/upload/<name>     -> saved to share/upload/<name> (results coming back from the cloud)
Everything else is 404, so the random tunnel URL alone gives nothing without the token in secrets/share-token.txt.
"""
import secrets
import shutil
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SHARE = ROOT / "share"
(SHARE / "upload").mkdir(parents=True, exist_ok=True)
TOKEN_FILE = ROOT / "secrets" / "share-token.txt"
if not TOKEN_FILE.exists():
    TOKEN_FILE.write_text(secrets.token_urlsafe(24))
TOKEN = TOKEN_FILE.read_text().strip()


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s\n" % (self.command, self.path.replace(TOKEN, "<t>")))

    def _path(self):
        parts = self.path.split("?")[0].lstrip("/").split("/", 1)
        if len(parts) != 2 or not secrets.compare_digest(parts[0], TOKEN):
            return None
        p = (SHARE / parts[1]).resolve()
        return p if str(p).startswith(str(SHARE.resolve())) else None

    def _no(self):
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        p = self._path()
        if not p or not p.is_file():
            return self._no()
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(p.stat().st_size))
        self.end_headers()
        with p.open("rb") as f:
            shutil.copyfileobj(f, self.wfile, 1 << 20)

    def do_PUT(self):
        p = self._path()
        if not p or p.parent != (SHARE / "upload").resolve():
            return self._no()
        n = int(self.headers.get("Content-Length", 0))
        tmp = p.with_suffix(p.suffix + ".part")
        with tmp.open("wb") as f:
            left = n
            while left > 0:
                chunk = self.rfile.read(min(1 << 20, left))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        tmp.replace(p)
        self.send_response(201)
        self.send_header("Content-Length", "0")
        self.end_headers()


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8099), H).serve_forever()
