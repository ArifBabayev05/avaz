"""Owner's listening hub: serves eval/ (blind A/B pages, wavs) on http://127.0.0.1:8770/ and stores every vote the
pages POST to /vote in eval/ab_votes/<page>.json, so the owner's choices reach the evaluation without copy-paste.
Loopback only. python ab_server.py
"""
import json
import re
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "eval"
VOTES = ROOT / "ab_votes"
PORT = 8770


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(ROOT), **kw)

    def do_POST(self):
        if self.path != "/vote" or self.headers.get("Host") not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}"):
            return self.send_error(404)
        try:
            body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 200_000)))
            page = re.sub(r"[^A-Za-z0-9_.-]", "_", str(body["page"]))[:80]
            VOTES.mkdir(exist_ok=True)
            path = VOTES / f"{page}.json"
            # a page opened in another browser (empty localStorage) must not wipe earlier votes: merge, newest wins
            if path.exists():
                old = json.loads(path.read_text(encoding="utf-8"))
                if old.get("pairs") == body.get("pairs"):
                    body["choices"] = {**old.get("choices", {}), **body.get("choices", {})}
            path.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
            with (VOTES / f"{page}.history.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"t": __import__("time").time(), **body}, ensure_ascii=False) + "\n")
        except (ValueError, KeyError, TypeError):
            return self.send_error(400)
        self.send_response(204)
        self.end_headers()

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
