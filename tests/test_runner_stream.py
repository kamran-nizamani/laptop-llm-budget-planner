"""Exercise the real local HTTP trial against synthetic SSE responses."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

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
