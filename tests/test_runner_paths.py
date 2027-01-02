"""Ensure evidence outputs cannot overwrite an input before a run starts."""
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import os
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


class RunnerPaths(unittest.TestCase):
    def test_both_clis_reject_aliases_and_nonregular_outputs_before_launch(self):
        for runner in (cloud, qwen):
            for case in ('model', 'server', 'symlink', 'hardlink', 'debug-model',
                         'debug-server', 'debug-symlink', 'directory', 'missing-parent'):
                with self.subTest(runner=runner.__name__, case=case), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    server = root / 'server'
                    model = root / 'model.gguf'
                    output = root / 'result.json'
                    server.write_bytes(b'synthetic server')
                    model.write_bytes(b'synthetic model')
                    if case == 'model':
                        output = model
                    elif case == 'server':
                        output = server
                    elif case == 'symlink':
                        output.symlink_to(model)
                    elif case == 'hardlink':
                        os.link(model, output)
                    elif case == 'debug-model':
                        model.rename(output.with_suffix('.failed.log'))
                        model = output.with_suffix('.failed.log')
                    elif case == 'debug-server':
                        server.rename(output.with_suffix('.failed.log'))
                        server = output.with_suffix('.failed.log')
                    elif case == 'debug-symlink':
                        output.with_suffix('.failed.log').symlink_to(server)
                    elif case == 'directory':
                        output.mkdir()
                    elif case == 'missing-parent':
                        output = root / 'missing' / 'result.json'
                    digest = hashlib.sha256(model.read_bytes()).hexdigest()
                    sha_name = 'MODEL_SHA' if runner is cloud else 'SHA'
                    args = [runner.__name__, str(server), str(model), str(output)]
                    if runner is cloud:
                        args += ['--runs', '1']
                    with patch.object(runner, sha_name, digest), patch.object(sys, 'argv', args), \
                         patch.object(runner, 'trial', return_value=({'peak_rss_bytes': 1024, 'ttft_ms': 1}, 17)) as trial, \
                         patch.object(subprocess, 'run', return_value=subprocess.CompletedProcess([],0,stdout=qwen.RUNNER_BUILD,stderr='')) as version, \
                         redirect_stdout(StringIO()):
                        with self.assertRaisesRegex(SystemExit, 'Unsafe runner path'):
                            runner.main()
                        trial.assert_not_called()
                        version.assert_not_called()
                    self.assertEqual(server.read_bytes(), b'synthetic server')
                    self.assertEqual(model.read_bytes(), b'synthetic model')

    def test_atomic_output_preserves_existing_result_on_replace_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'result.json'
            path.write_bytes(b'previous')
            with patch.object(os, 'replace', side_effect=OSError('synthetic failure')):
                with self.assertRaises(OSError):
                    cloud.write_runner_output(path, b'new')
            self.assertEqual(path.read_bytes(), b'previous')
            self.assertEqual(list(Path(tmp).iterdir()), [path])
            cloud.write_runner_output(path, b'new')
            self.assertEqual(path.read_bytes(), b'new')
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_write_rechecks_paths_replaced_after_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            server, model, output = (root / 'server', root / 'model', root / 'result.json')
            server.write_bytes(b'server')
            model.write_bytes(b'model')
            cloud.validate_runner_paths(server, model, output)
            for make_link in (lambda: output.symlink_to(model), lambda: os.link(model, output)):
                make_link()
                with self.assertRaises(ValueError):
                    cloud.write_runner_output(output, b'new')
                self.assertEqual(model.read_bytes(), b'model')
                output.unlink()


if __name__ == '__main__':
    unittest.main()
