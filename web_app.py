"""Offline, localhost-only browser adapter for planner.evaluate()."""
from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import socket

from planner import MAX_INPUT_BYTES, evaluate, no_nonfinite, unique_fields

ROOT = Path(__file__).resolve().parent
ASSETS = {
    "/": ("web/index.html", "text/html; charset=utf-8"),
    "/app.css": ("web/app.css", "text/css; charset=utf-8"),
    "/app.js": ("web/app.js", "text/javascript; charset=utf-8"),
    "/examples/qwen-512": ("evidence/qwen-context-request-512.json", "application/json"),
    "/examples/qwen-4096": ("evidence/qwen-context-request-4096.json", "application/json"),
    "/examples/estimate": ("examples/qwen-cpu-estimate.json", "application/json"),
}


def evaluate_bytes(raw):
    if len(raw) > MAX_INPUT_BYTES:
        raise ValueError("JSON exceeds maximum of 1000000 bytes")
    request = json.loads(
        raw.decode("utf-8"), object_pairs_hook=unique_fields, parse_constant=no_nonfinite
    )
    return evaluate(request)


class Handler(BaseHTTPRequestHandler):
    server_version = "BudgetPlanner"

    def setup(self):
        self.request.settimeout(4)
        super().setup()

    def log_message(self, fmt, *args):
        # No requests or user-provided data written to the terminal.
        pass

    def _hosts(self):
        port = self.server.server_port
        return {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _local(self):
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in self._hosts() and (
            not origin or origin in {f"http://{h}" for h in self._hosts()}
        )

    def _send(self, status, body, kind):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self'; style-src 'self'; "
            "connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status, obj):
        self._send(status, json.dumps(obj, ensure_ascii=True).encode(), "application/json")

    def do_GET(self):
        if not self._local():
            self._json(HTTPStatus.FORBIDDEN, {"error": "Use this app from localhost."})
            return
        if self.path not in ASSETS:
            self._json(HTTPStatus.NOT_FOUND, {"error": "Page not found."})
            return
        asset, mime = ASSETS[self.path]
        self._send(HTTPStatus.OK, (ROOT / asset).read_bytes(), mime)

    def do_POST(self):
        if not self._local():
            self._json(HTTPStatus.FORBIDDEN, {"error": "Use this app from localhost."})
            return
        if self.path != "/api/evaluate":
            self._json(HTTPStatus.NOT_FOUND, {"error": "Page not found."})
            return
        if self.headers.get_content_type() != "application/json" or self.headers.get("Transfer-Encoding"):
            self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Use UTF-8 JSON."})
            return
        lengths = self.headers.get_all("Content-Length", [])
        try:
            size = int(lengths[0]) if len(lengths) == 1 else 0
        except ValueError:
            size = 0
        if not 1 <= size <= MAX_INPUT_BYTES:
            self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Choose a JSON file up to 1,000,000 bytes."})
            return
        try:
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError("Incomplete JSON request.")
            result = evaluate_bytes(raw)
        except (ValueError, RecursionError) as exc:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)[:260]})
        except socket.timeout:
            self._json(HTTPStatus.REQUEST_TIMEOUT, {"error": "Input timed out."})
        else:
            self._json(HTTPStatus.OK, result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    port = parser.parse_args(argv).port
    if not 1 <= port <= 65535:
        parser.error("--port must be between 1 and 65535")
    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Open http://127.0.0.1:{port}/  (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
