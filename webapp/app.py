"""Tiny stdlib web server for the treec dashboard.

Serves the dashboard page and the JSON produced by scripts/run_acceptance.py.

Run:  python3 webapp/app.py [--port 8000]
Then open http://127.0.0.1:8000/
"""
import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
WEB = os.path.dirname(os.path.abspath(__file__))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, body, ctype="application/json", code=200):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _json_file(self, name):
        path = os.path.join(RESULTS, name)
        if not os.path.isfile(path):
            self._send('{"error":"not found, run scripts/run_acceptance.py first"}',
                       code=404)
            return
        with open(path, "rb") as f:
            self._send(f.read())

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            with open(os.path.join(WEB, "index.html"), "rb") as f:
                self._send(f.read(), "text/html; charset=utf-8")
        elif u.path == "/api/summary":
            self._json_file("summary.json")
        elif u.path.startswith("/api/trees"):
            q = parse_qs(u.query)
            self._json_file(f"trees_{q.get('model', [''])[0]}.json")
        elif u.path.startswith("/api/paths"):
            q = parse_qs(u.query)
            self._json_file(f"paths_{q.get('model', [''])[0]}.json")
        else:
            self._send('{"error":"unknown endpoint"}', code=404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"dashboard: http://127.0.0.1:{args.port}/")
    srv.serve_forever()


if __name__ == "__main__":
    main()
