import http.client
import json
from pathlib import Path
import threading
import unittest

from web_app import Handler, HTTPServer, evaluate_bytes

ROOT = Path(__file__).resolve().parents[1]
MEASURED = ROOT / "evidence/qwen-context-request-512.json"


class WebApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            conn.request(method, path, body, headers or {})
            res = conn.getresponse()
            return res.status, res.headers, res.read()
        finally:
            conn.close()

    def evaluate(self, data, headers=None):
        if isinstance(data, dict):
            data = json.dumps(data).encode()
        return self.request("POST", "/api/evaluate", data,
                            {"Content-Type": "application/json", **(headers or {})})

    def test_home_and_assets_and_unknown_route(self):
        status, headers, page = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"Laptop LLM Budget Planner", page)
        self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertEqual(self.request("GET", "/app.js")[0], 200)
        self.assertEqual(self.request("GET", "/app.css")[0], 200)
        self.assertEqual(self.request("GET", "/planner.py")[0], 404)

    def test_measured_exact_match_uses_real_profile(self):
        status, _, report = self.evaluate(MEASURED.read_bytes())
        self.assertEqual(status, 200)
        report = json.loads(report)
        self.assertEqual(report["decision"], "within_observed_budget")
        self.assertEqual(report["profile"]["successful_runs"], 20)
        self.assertEqual(report, evaluate_bytes(MEASURED.read_bytes()))

    def test_editing_cpu_invalidates_exact_measurement(self):
        bundle = json.loads(MEASURED.read_bytes())
        bundle["workload"]["cpu"] = "Different laptop CPU"
        status, _, report = self.evaluate(bundle)
        self.assertEqual(status, 200)
        report = json.loads(report)
        self.assertEqual(report["decision"], "not_verified")
        self.assertEqual(report["reasons"], ["no_exact_profile"])
        self.assertIsNone(report["profile"])

    def test_tight_budget_is_over_budget(self):
        bundle = json.loads(MEASURED.read_bytes())
        bundle["budget"] = {"ram_mib": 256, "reserve_mib": 0, "max_ttft_ms": 10}
        status, _, report = self.evaluate(bundle)
        self.assertEqual(status, 200)
        report = json.loads(report)
        self.assertEqual(report["decision"], "over_budget")
        self.assertIn("observed_peak_rss_above_ram_budget", report["reasons"])

    def test_invalid_json_duplicate_and_invalid_encoding(self):
        for body in (b'{"x":1,"x":2}', b'{"x":NaN}', b'\xff', b"[" * 2000):
            with self.subTest(body=body[:20]):
                self.assertEqual(self.evaluate(body)[0], 400)

    def test_oversize_unsupported_type_and_external_origin(self):
        # A declared oversize body is rejected before any body read.
        self.assertEqual(self.evaluate(b"", {"Content-Length": "1000001"})[0], 413)
        self.assertEqual(self.evaluate(b"{}", {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.evaluate(b"{}", {"Origin": "https://outside.invalid"})[0], 403)
        self.assertEqual(self.evaluate(b"{}", {"Host": "outside.invalid"})[0], 403)

    def test_bundled_example_bytes_match_repo_evidence(self):
        for path, name in (
            ("qwen-512", MEASURED),
            ("qwen-4096", ROOT / "evidence/qwen-context-request-4096.json"),
            ("estimate", ROOT / "examples/qwen-cpu-estimate.json"),
        ):
            with self.subTest(path=path):
                status, headers, body = self.request("GET", f"/examples/{path}")
                self.assertEqual(status, 200)
                self.assertEqual(headers["Content-Type"], "application/json")
                self.assertEqual(body, name.read_bytes())


if __name__ == "__main__":
    unittest.main()
