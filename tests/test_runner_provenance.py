"""Reject measurements whose runtime identity differs from the declared workload."""
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'evidence'))
import run_cloud_cpu as cloud
import run_qwen_context as qwen
from summarize_qwen_context import summarize
from test_runner_stream import SERVER, FIRST, FINAL

BANNER = 'version: 1.1.1-dev (build 13170, commit b03a763b5)\nbuilt with GNU 11.4.0 for Linux x86_64'


@unittest.skipUnless(sys.platform.startswith('linux') and hasattr(hashlib, 'file_digest'),
                     'Linux runners require Python 3.11+')
class RunnerProvenance(unittest.TestCase):
    def test_both_main_commands_reject_wrong_or_unverifiable_build(self):
        versions = [
            subprocess.CompletedProcess([], 0, 'version: build 999, commit abcdef123', ''),
            subprocess.CompletedProcess([], 0, BANNER.replace('b03a763b5', 'b03a763b50'), ''),
            subprocess.CompletedProcess([], 0, BANNER + '\nversion: build 999, commit abcdef123', ''),
            subprocess.CompletedProcess([], 0, '', ''),
            subprocess.CalledProcessError(2, ['server', '--version']),
            subprocess.TimeoutExpired(['server', '--version'], 5),
        ]
        for runner in (cloud, qwen):
            for version in versions:
                with self.subTest(runner=runner.__name__, version=version), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    server, model, output = (root / n for n in ('server', 'model', 'result.json'))
                    server.write_bytes(b'synthetic server')
                    model.write_bytes(b'synthetic weights')
                    output.write_bytes(b'prior evidence')
                    sha = hashlib.sha256(model.read_bytes()).hexdigest()
                    args = [runner.__name__, str(server), str(model), str(output)]
                    if runner is cloud:
                        args += ['--runs', '1']
                    version_kwargs = ({'side_effect': version} if isinstance(version, Exception)
                                      else {'return_value': version})
                    with patch.object(runner, 'MODEL_SHA' if runner is cloud else 'SHA', sha), \
                         patch.object(sys, 'argv', args), patch.object(subprocess, 'run', **version_kwargs), \
                         patch.object(runner, 'trial', return_value=({'peak_rss_bytes': 1024, 'ttft_ms': 1}, 17)) as trial, \
                         redirect_stdout(StringIO()):
                        with self.assertRaisesRegex(SystemExit, 'llama.cpp build'):
                            runner.main()
                        trial.assert_not_called()
                    self.assertEqual(output.read_bytes(), b'prior evidence')
                    self.assertFalse(output.with_suffix('.failed.log').exists())

    def test_tinystories_cli_validates_reported_context_with_actual_synthetic_server(self):
        for context in (128, 256, None):
            with self.subTest(context=context), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                server, model, output = (root / n for n in ('server', 'model', 'result.json'))
                source = SERVER.replace('parser = argparse.ArgumentParser()',
                    'import sys\n'
                    f"if '--version' in sys.argv: print({BANNER!r}, file=sys.stderr); sys.exit(0)\n"
                    'parser = argparse.ArgumentParser()')
                if context is not None:
                    source = source.replace('args, _ = parser.parse_known_args()',
                        'args, _ = parser.parse_known_args()\n'
                        f"print('n_slots = 1, n_ctx_slot = {context}', flush=True)")
                server.write_text('#!' + sys.executable + '\n' + source)
                server.chmod(0o700)
                model.write_text(''.join('data: ' + json.dumps(e) + '\n\n' for e in [FIRST, FINAL]))
                output.write_bytes(b'prior evidence')
                sha = hashlib.sha256(model.read_bytes()).hexdigest()
                with patch.object(cloud, 'MODEL_SHA', sha), patch.object(sys, 'argv',
                       ['cloud', str(server), str(model), str(output), '--runs', '1']), redirect_stdout(StringIO()):
                    if context == 128:
                        cloud.main()
                        bundle = json.loads(output.read_text())
                        self.assertEqual(bundle['workload']['context_tokens'], 128)
                        self.assertEqual(len(bundle['profiles'][0]['runs']), 1)
                        self.assertGreater(bundle['profiles'][0]['runs'][0]['peak_rss_bytes'], 0)
                    else:
                        with self.assertRaisesRegex(SystemExit, 'Expected one verified prompt token count'):
                            cloud.main()
                        self.assertEqual(output.read_bytes(), b'prior evidence')
                        self.assertTrue(output.with_suffix('.failed.log').exists())


class ReplayProvenance(unittest.TestCase):
    def test_qwen_replay_rejects_commit_prefix_collision(self):
        evidence = json.loads((ROOT / 'evidence' / 'qwen-context-runs.json').read_text())
        evidence['runner_banner'] = BANNER.replace('b03a763b5', 'b03a763b50')
        with self.assertRaisesRegex(ValueError, 'runner provenance'):
            summarize(evidence)
