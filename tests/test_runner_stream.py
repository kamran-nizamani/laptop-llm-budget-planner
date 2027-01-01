"""Exercise the real local HTTP trial against synthetic SSE responses."""
import copy
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'evidence'))
from run_cloud_cpu import trial


SERVER = r'''
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--port', type=int)
parser.add_argument('-m', type=Path)
args, _ = parser.parse_known_args()
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{}')
    def do_POST(self):
        self.rfile.read(int(self.headers['Content-Length']))
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        self.wfile.write(args.m.read_bytes())
HTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
'''

FIRST = {'tokens': [123], 'stop': False, 'tokens_predicted': 1, 'tokens_evaluated': 17}
BEGIN = {'tokens': [], 'stop': False, 'tokens_predicted': 0, 'tokens_evaluated': 17}
FINAL = {'stop': True, 'truncated': False, 'tokens_predicted': 16,
         'tokens_evaluated': 17, 'timings': {'cache_n': 0, 'prompt_n': 17}}


@unittest.skipUnless(sys.platform.startswith('linux'), 'Linux VmHWM runner only')
class RunnerStream(unittest.TestCase):
    def run_trial(self, events, done=True, server_source=SERVER):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            server = root / 'server'
            server.write_text('#!' + sys.executable + '\n' + server_source)
            server.chmod(0o700)
            model = root / 'synthetic-sse.txt'
            lines = [e if isinstance(e, str) else json.dumps(e) for e in events]
            model.write_text(''.join('data: ' + line + '\n\n' for line in lines)
                             + ('data: [DONE]\n\n' if done else ''))
            return trial(server, model, root / 'debug.log', readiness_seconds=3)

    def test_transport_failures_are_controlled_failed_trials(self):
        # Real HTTP response failures must not abort the enclosing Qwen study
        # before it saves its trial records.
        broken_health = SERVER.replace("self.end_headers()\n        self.wfile.write(b'{}')",
                                       "self.send_header('Content-Length', '50')\n"
                                       "        self.end_headers()\n        self.wfile.write(b'{}')")
        disconnected_completion = SERVER.replace(
            "self.send_response(200)\n        self.send_header('Content-Type', 'text/event-stream')",
            "self.close_connection = True\n        return")
        invalid_completion = SERVER.replace(
            "self.send_response(200)\n        self.send_header('Content-Type', 'text/event-stream')\n"
            "        self.end_headers()\n        self.wfile.write(args.m.read_bytes())",
            "self.wfile.write(b'INVALID STATUS\\r\\n\\r\\n')")
        for name, source in [('truncated health body', broken_health),
                             ('disconnected completion', disconnected_completion),
                             ('invalid completion status', invalid_completion)]:
            with self.subTest(name=name):
                with self.assertRaisesRegex(RuntimeError, 'HTTP transport'):
                    self.run_trial([FIRST, FINAL], server_source=source)

    def test_exited_server_after_valid_stream_is_controlled_failed_trial(self):
        # A real server can send the final record then exit before Linux
        # exposes a process high-water mark. EOF alone is not measurement.
        exiting = SERVER.replace("        self.wfile.write(args.m.read_bytes())",
                                 "        self.wfile.write(args.m.read_bytes())\n"
                                 "        self.wfile.flush()\n"
                                 "        __import__('os')._exit(0)")
        with self.assertRaisesRegex(RuntimeError, "VmHWM"):
            self.run_trial([FIRST, FINAL], done=False, server_source=exiting)

    def test_unavailable_or_invalid_peak_rss_is_controlled_failed_trial(self):
        original_text = Path.read_text
        original_bytes = Path.read_bytes
        cases = (FileNotFoundError("exited"), PermissionError("denied"),
                 b"Name: server\n", b"VmHWM: 0 kB\n", b"VmHWM: bad kB\n",
                 b"VmHWM: 123 kB\nVmHWM: 456 kB\n")
        def status_path(path):
            return path.name == "status" and path.parent.parent == Path("/proc")
        for fixture in cases:
            def read_status(path, *args, **kwargs):
                if not status_path(path):
                    return original_bytes(path, *args, **kwargs)
                if isinstance(fixture, OSError):
                    raise fixture
                return fixture
            def read_status_text(path, *args, **kwargs):
                if not status_path(path):
                    return original_text(path, *args, **kwargs)
                return read_status(path).decode("ascii")
            with self.subTest(fixture=fixture), patch.object(Path, "read_text", read_status_text), \
                    patch.object(Path, "read_bytes", read_status):
                with self.assertRaisesRegex(RuntimeError, "VmHWM"):
                    self.run_trial([FIRST, FINAL])

    @unittest.skipUnless(hasattr(hashlib, "file_digest"), "Qwen CLI needs Python 3.11+")
    def test_qwen_cli_retains_failed_measurement_and_later_trial_rows(self):
        import run_qwen_context as qwen
        source = SERVER.replace(
            "parser = argparse.ArgumentParser()",
            "import sys\n"
            f"if '--version' in sys.argv: print({qwen.RUNNER_BUILD!r}); sys.exit(0)\n"
            "parser = argparse.ArgumentParser()")
        source = source.replace("args, _ = parser.parse_known_args()",
                                "args, _ = parser.parse_known_args()\n"
                                "ctx = int(sys.argv[sys.argv.index('-c') + 1])\n"
                                "print(f'n_slots = 1, n_ctx_slot = {ctx}', flush=True)")
        original_bytes = Path.read_bytes
        original_text = Path.read_text
        status_reads = 0
        def first_status_missing(path):
            nonlocal status_reads
            if path.name == "status" and path.parent.parent == Path("/proc"):
                status_reads += 1
                if status_reads == 1:
                    raise FileNotFoundError("synthetic unreadable measurement")
            return original_bytes(path)
        def read_status_text(path, *args, **kwargs):
            if path.name == "status" and path.parent.parent == Path("/proc"):
                return first_status_missing(path).decode("utf-8")
            return original_text(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            server, model, output = (root / name for name in ("server", "synthetic-sse.txt", "study.json"))
            server.write_text("#!" + sys.executable + "\n" + source)
            server.chmod(0o700)
            model.write_text("".join("data: " + json.dumps(event) + "\n\n" for event in [FIRST, FINAL]))
            # Test-only fixture, not the pinned GGUF or actual model inference.
            sha = hashlib.sha256(model.read_bytes()).hexdigest()
            with patch.object(qwen, "SHA", sha), patch.object(sys, "argv", ["qwen", str(server), str(model), str(output)]), \
                    patch.object(Path, "read_bytes", first_status_missing), patch.object(Path, "read_text", read_status_text), \
                    redirect_stdout(StringIO()):
                with self.assertRaisesRegex(SystemExit, "failure records were retained"):
                    qwen.main()
            rows = json.loads(output.read_text())["samples"]
            self.assertEqual(len(rows), 40)
            self.assertEqual(rows[0]["failure"], "runtime_error")
            self.assertIn("VmHWM", rows[0]["reason"])
            self.assertNotIn("peak_rss_bytes", rows[0])
            self.assertTrue(all(row["peak_rss_bytes"] > 0 and "failure" not in row for row in rows[1:]))
            self.assertEqual(status_reads, 40)

    def test_valid_stream(self):
        metrics, prompt = self.run_trial([BEGIN, FIRST, FINAL])
        self.assertEqual(prompt, 17)
        self.assertGreater(metrics['peak_rss_bytes'], 0)
        self.assertGreaterEqual(metrics['ttft_ms'], 0)

    def test_invalid_stream_is_a_controlled_failed_trial(self):
        wrong_counts = []
        for field, value in [('tokens_predicted', 16.0), ('tokens_evaluated', 17.0),
                             ('truncated', 0), ('stop', 'true')]:
            wrong_counts.append({**FINAL, field: value})
        for field, value in [('cache_n', False), ('prompt_n', 17.0)]:
            event = copy.deepcopy(FINAL)
            event['timings'][field] = value
            wrong_counts.append(event)
        for events in (
            ['{bad json', FINAL], [None, FINAL],
            [{'tokens': 'not token ids', 'stop': False}, FINAL],
            [{'tokens': [True], 'stop': False}, FINAL],
            [FIRST, {'stop': True}], [FIRST, {**FINAL, 'timings': []}],
            [FIRST, {**FINAL, 'tokens_evaluated': 0}], *([FIRST, event] for event in wrong_counts),
        ):
            with self.subTest(events=events):
                with self.assertRaises(RuntimeError):
                    self.run_trial(events)

    def test_valid_native_eof_without_done_marker(self):
        metrics, prompt = self.run_trial([FIRST, FINAL], done=False)
        self.assertEqual(prompt, 17)
        self.assertGreater(metrics['peak_rss_bytes'], 0)

    def test_partial_counts_cannot_contradict_the_completion_summary(self):
        cases = (
            [{k: v for k, v in FIRST.items() if k != 'tokens_predicted'}, FINAL],
            [{k: v for k, v in FIRST.items() if k != 'tokens_evaluated'}, FINAL],
            [{**FIRST, 'tokens_predicted': True}, FINAL],
            [{**FIRST, 'tokens_evaluated': 17.0}, FINAL],
            [{**FIRST, 'tokens_predicted': 0}, FINAL],
            [{**FIRST, 'tokens_predicted': 17}, FINAL],
            [{**FIRST, 'tokens_predicted': -1}, FINAL],
            [FIRST, {**FIRST, 'tokens': [124]}, FINAL],
            [{**FIRST, 'tokens_predicted': 4}, FIRST, FINAL],
            [FIRST, {**FIRST, 'tokens_predicted': 2, 'tokens_evaluated': 18}, FINAL],
            [{**FIRST, 'tokens_evaluated': 18}, FINAL],
            [{**FIRST, 'tokens': [123, 124]}, FINAL],
            [FIRST, BEGIN, FINAL],
        )
        for events in cases:
            with self.subTest(events=events):
                with self.assertRaises(RuntimeError):
                    self.run_trial(events)

    def test_native_counter_gaps_are_not_mistaken_for_missing_tokens(self):
        # The pinned native server can defer partial events while a UTF-8
        # code point is incomplete. Its cumulative counter is authoritative
        # for shape consistency; emitted token list lengths need not sum
        # to the final generated-token count.
        metrics, prompt = self.run_trial(
            [BEGIN, {**FIRST, 'tokens_predicted': 2},
             {**FIRST, 'tokens': [124], 'tokens_predicted': 5}, FINAL], done=False)
        self.assertEqual(prompt, 17)
        self.assertGreater(metrics['peak_rss_bytes'], 0)

    def test_ambiguous_json_and_out_of_order_events_fail(self):
        final = json.dumps(FINAL)
        duplicate_count = final.replace('"tokens_predicted": 16',
                                        '"tokens_predicted": 15, "tokens_predicted": 16')
        duplicate_nested = final.replace('"cache_n": 0', '"cache_n": 1, "cache_n": 0')
        nonfinite = final[:-1] + ', "unused": NaN}'
        duplicate_marker = '{"stop": true, "stop": false, "tokens": [123]}'
        for events in (
            [FIRST, duplicate_count], [FIRST, duplicate_nested], [FIRST, nonfinite],
            [duplicate_marker, FINAL], [FINAL, FIRST], [FIRST, FINAL, FINAL],
            [FIRST, FINAL, FIRST],
        ):
            with self.subTest(events=events):
                with self.assertRaises(RuntimeError):
                    self.run_trial(events)
