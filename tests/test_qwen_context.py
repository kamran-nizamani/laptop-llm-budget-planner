"""Regression checks for the checked-in, offline controlled comparison."""
import copy
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'evidence'))
from summarize_qwen_context import summarize


class ContextEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = json.loads((ROOT / 'evidence/qwen-context-runs.json').read_text())

    def test_report_matches_raw_trials(self):
        report, requests = summarize(self.inputs)
        self.assertEqual(json.loads(json.dumps(report)), json.loads(
            (ROOT / 'evidence/qwen-context-report.json').read_text()))
        self.assertEqual(len(requests), 2)
        self.assertEqual(report['planner_reports']['512']['decision'], 'within_observed_budget')
        self.assertEqual(report['planner_reports']['4096']['reasons'],
                         ['observed_peak_rss_above_ram_budget'])

    def test_overlap_does_not_claim_discrimination(self):
        raw = copy.deepcopy(self.inputs)
        for row in raw['samples']:
            row['peak_rss_bytes'] = 800 * 1024**2
        report, requests = summarize(raw)
        self.assertIsNone(report['illustrative_process_budget_mib'])
        self.assertEqual(requests, {})

    def test_cli_rerun_with_overlap_invalidates_previous_request_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / 'qwen-context-runs.json'
            report = root / 'qwen-context-report.json'
            requests = [root / f'qwen-context-request-{c}.json' for c in (512, 4096)]
            command = [sys.executable, '-B',
                       str(ROOT / 'evidence/summarize_qwen_context.py'), str(root)]
            inputs.write_text(json.dumps(self.inputs))
            first = subprocess.run(command, capture_output=True, text=True, timeout=5)
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertTrue(all(p.is_file() for p in requests))
            self.assertEqual(json.loads(report.read_text())['illustrative_process_budget_mib'], 907)
            # Synthetic overlap is not a new measurement.
            raw = copy.deepcopy(self.inputs)
            for row in raw['samples']:
                row['peak_rss_bytes'] = 800 * 1024**2
            inputs.write_text(json.dumps(raw))
            input_bytes = inputs.read_bytes()
            unrelated = root / 'keep.json'
            unrelated.write_text('do not touch')
            second = subprocess.run(command, capture_output=True, text=True, timeout=5)
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertIsNone(json.loads(report.read_text())['illustrative_process_budget_mib'])
            self.assertEqual(inputs.read_bytes(), input_bytes)
            self.assertEqual(unrelated.read_text(), 'do not touch')
            for path in requests:
                self.assertFalse(path.exists(), f'stale request: {path.name}')
            # A subsequent valid separating run can regenerate the requests.
            inputs.write_text(json.dumps(self.inputs))
            third = subprocess.run(command, capture_output=True, text=True, timeout=5)
            self.assertEqual(third.returncode, 0, third.stderr)
            self.assertTrue(all(p.is_file() for p in requests))

    def test_cli_rejects_duplicate_evidence_fields_before_writing(self):
        command = [sys.executable, '-B',
                   str(ROOT / 'evidence/summarize_qwen_context.py')]
        raw = json.dumps(self.inputs)
        # The original parser silently kept the final (valid) value, hiding
        # contradictory metadata or an altered measurement.
        conflicts = (
            raw.replace('"model_revision":', '"model_revision": "wrong", "model_revision":', 1),
            raw.replace('"peak_rss_bytes":', '"peak_rss_bytes": -1, "peak_rss_bytes":', 1),
            raw.replace('"generation":', '"generation": {}, "generation":', 1),
        )
        for index, evidence in enumerate(conflicts):
            self.assertNotEqual(evidence, raw)
            with self.subTest(case=index), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / 'qwen-context-runs.json').write_text(evidence)
                result = subprocess.run(command + [str(root)], capture_output=True,
                                        text=True, timeout=5)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn('duplicate JSON field', result.stderr)
                self.assertNotIn('Traceback', result.stderr)
                self.assertEqual(sorted(p.name for p in root.iterdir()),
                                 ['qwen-context-runs.json'])

    def test_cli_rejects_nonfinite_extra_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / 'qwen-context-runs.json'
            inputs.write_text(json.dumps({**self.inputs, 'extra': float('nan')}))
            existing = root / 'qwen-context-report.json'
            existing.write_text('old report')
            command = [sys.executable, '-B',
                       str(ROOT / 'evidence/summarize_qwen_context.py'), str(root)]
            result = subprocess.run(command, capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn('non-finite number', result.stderr)
            self.assertEqual(existing.read_text(), 'old report')

    @unittest.skipUnless(hasattr(os, 'mkfifo'), 'POSIX named pipes required')
    def test_cli_refuses_nonregular_evidence_without_touching_outputs(self):
        command = [sys.executable, '-B',
                   str(ROOT / 'evidence/summarize_qwen_context.py')]
        for linked in (False, True):
            with self.subTest(linked=linked), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                raw = root / 'qwen-context-runs.json'
                pipe = root / 'pipe' if linked else raw
                os.mkfifo(pipe)
                if linked:
                    raw.symlink_to(pipe.name)
                report = root / 'qwen-context-report.json'
                report.write_bytes(b'prior report')
                result = subprocess.run(command + [directory], capture_output=True,
                                        text=True, timeout=5)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn('regular file', result.stderr)
                self.assertEqual(report.read_bytes(), b'prior report')
                self.assertFalse((root / 'qwen-context-request-512.json').exists())

    def test_cli_rejects_oversized_evidence_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / 'qwen-context-runs.json'
            raw.write_bytes(json.dumps(self.inputs).encode() + b' ' * 1_000_000)
            report = root / 'qwen-context-report.json'
            report.write_bytes(b'prior report')
            result = subprocess.run(
                [sys.executable, '-B', str(ROOT / 'evidence/summarize_qwen_context.py'),
                 directory], capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn('maximum', result.stderr)
            self.assertEqual(report.read_bytes(), b'prior report')
            self.assertFalse((root / 'qwen-context-request-512.json').exists())

    def test_cli_accepts_regular_evidence_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'original.json'
            original = (ROOT / 'evidence/qwen-context-runs.json').read_bytes()
            source.write_bytes(original)
            try:
                (root / 'qwen-context-runs.json').symlink_to(source.name)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f'symlink unavailable: {exc}')
            result = subprocess.run(
                [sys.executable, '-B', str(ROOT / 'evidence/summarize_qwen_context.py'),
                 directory], capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(source.read_bytes(), original)
            for name in ('qwen-context-report.json', 'qwen-context-request-512.json',
                         'qwen-context-request-4096.json'):
                self.assertEqual((root / name).read_bytes(), (ROOT / 'evidence' / name).read_bytes())

    def test_rejects_confound(self):
        raw = copy.deepcopy(self.inputs)
        raw['samples'][0]['prompt_tokens'] += 1
        with self.assertRaisesRegex(ValueError, 'different token counts'):
            summarize(raw)

    def test_rejects_changed_protocol_metadata(self):
        changes = {
            'fixed_flags_except_context': ['-ngl', '1'],
            'generation': {**self.inputs['generation'], 'cache_prompt': True},
            'runner_banner': 'unexpected build',
            'runner_release_sha256': '0' * 64,
            'readiness_deadline_seconds': 10,
        }
        for key, value in changes.items():
            with self.subTest(key=key):
                raw = copy.deepcopy(self.inputs)
                raw[key] = value
                with self.assertRaisesRegex(ValueError, 'protocol|runner'):
                    summarize(raw)

    def test_rejects_invalid_metrics_even_if_ranges_overlap(self):
        for field, value in [('peak_rss_bytes', -1), ('ttft_ms', -1), ('ttft_ms', True)]:
            with self.subTest(field=field, value=value):
                raw = copy.deepcopy(self.inputs)
                for row in raw['samples']:
                    row['peak_rss_bytes'] = 800 * 1024**2
                raw['samples'][0][field] = value
                with self.assertRaisesRegex(ValueError, field):
                    summarize(raw)

    def test_invalid_model_file_size_is_rejected(self):
        raw = copy.deepcopy(self.inputs)
        raw['model_file_bytes'] = -1
        with self.assertRaisesRegex(ValueError, 'model_file_bytes'):
            summarize(raw)
