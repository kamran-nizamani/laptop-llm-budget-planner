import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / 'planner.py'
EXAMPLE = ROOT / 'examples' / 'qwen-cpu-estimate.json'


class PlannerCLI(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(EXAMPLE.read_text())
        memory = 6144 * (1 << 20)
        self.profile = {
            'workload': copy.deepcopy(self.data['workload']),
            # This label drives measured-branch test coverage; all test data are synthetic.
            'provenance': 'measured',
            'source': 'synthetic unit-test data; not a benchmark',
            'runs': [{'peak_rss_bytes': memory, 'ttft_ms': 1000} for _ in range(20)],
        }

    def invoke(self, expected, raw=None):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'request.json'
            path.write_text(json.dumps(self.data) if raw is None else raw, encoding='utf-8')
            p = subprocess.run([sys.executable, '-B', str(CLI), str(path)], text=True,
                               capture_output=True, timeout=5)
        self.assertEqual(p.returncode, expected, p.stderr + p.stdout)
        if expected == 2:
            self.assertIn('Invalid input:', p.stderr)
            self.assertEqual(p.stdout, '')
            self.assertNotIn('Traceback', p.stderr)
            return p.stderr
        self.assertEqual(p.stderr, '')
        return json.loads(p.stdout)

    def exact(self, expected):
        self.data['profiles'] = [self.profile]
        return self.invoke(expected)

    def test_actual_example_command(self):
        p = subprocess.run([sys.executable, str(CLI), str(EXAMPLE)], text=True,
                           capture_output=True, timeout=5)
        self.assertEqual(p.returncode, 3, p.stderr)
        result = json.loads(p.stdout)
        self.assertEqual(result['decision'], 'not_verified')
        self.assertEqual(result['dense_kv_bytes_estimate'], 48 * (1 << 20))
        self.assertEqual(result['reasons'], ['no_exact_profile'])

    def test_exact_thresholds_are_inclusive(self):
        result = self.exact(0)
        self.assertEqual(result['decision'], 'within_observed_budget')
        self.assertEqual(result['profile']['observed_rss_headroom_bytes'], 0)

    def test_peak_is_max_not_average(self):
        self.profile['runs'][0]['peak_rss_bytes'] += 1
        self.assertEqual(self.exact(1)['reasons'], ['observed_peak_rss_above_ram_budget'])

    def test_p95_uses_nearest_rank(self):
        self.profile['runs'][0]['ttft_ms'] = 90_000
        self.assertEqual(self.exact(0)['profile']['observed_nearest_rank_p95_ttft_ms'], 1000)
        self.profile['runs'][1]['ttft_ms'] = 1001
        self.assertEqual(self.exact(1)['reasons'], ['observed_p95_ttft_above_latency_budget'])

    def test_all_overages_reported(self):
        self.profile['runs'][0]['peak_rss_bytes'] += 1
        self.data['budget']['max_ttft_ms'] = 999
        self.assertEqual(len(self.exact(1)['reasons']), 2)

    def test_no_extrapolation_on_workload_changes(self):
        for key, altered in [('threads', 8), ('prompt_tokens', 2048), ('state', 'cold'),
                             ('workload_id', 'other'), ('cache_dtype', 'f32'),
                             ('cpu', 'other CPU'), ('os', 'other OS'),
                             ('artifact_sha256', 'a' * 64)]:
            with self.subTest(key=key):
                self.profile['workload'] = copy.deepcopy(self.data['workload'])
                self.profile['workload'][key] = altered
                self.assertEqual(self.exact(3)['reasons'], ['no_exact_profile'])

    def test_small_profile_cannot_certify(self):
        self.profile['runs'].pop()
        self.assertEqual(self.exact(3)['reasons'], ['insufficient_measured_runs'])

    def test_one_bad_measurement_still_rejects(self):
        self.profile['runs'] = [self.profile['runs'][0]]
        self.profile['runs'][0]['peak_rss_bytes'] += 1
        self.assertEqual(self.exact(1)['reasons'], ['observed_peak_rss_above_ram_budget'])

    def test_synthetic_never_promoted(self):
        self.profile['provenance'] = 'synthetic'
        self.assertEqual(self.exact(3)['reasons'], ['synthetic_profile'])

    def test_failed_attempt_not_silently_discarded(self):
        self.profile['runs'].append({'failure': 'oom'})
        result = self.exact(3)
        self.assertEqual(result['reasons'], ['failed_measured_runs'])
        self.assertEqual(result['profile']['failed_runs'], 1)

    def test_all_attempts_failed(self):
        self.profile['runs'] = [{'failure': 'timeout'}]
        self.assertIsNone(self.exact(3)['profile']['observed_nearest_rank_p95_ttft_ms'])

    def test_requested_tokens_must_fit(self):
        self.data['workload']['prompt_tokens'] = 4096
        self.assertEqual(self.invoke(1)['reasons'], ['prompt_and_output_above_context'])

    def test_context_must_not_exceed_model_cap(self):
        self.data['workload']['context_tokens'] = 65536
        self.assertEqual(self.invoke(1)['reasons'], ['context_above_model_limit'])

    def test_reserve_equal_to_ram_is_invalid(self):
        self.data['budget']['reserve_mib'] = self.data['budget']['ram_mib']
        self.assertIn('reserve_mib', self.invoke(2))

    def test_bool_is_not_integer(self):
        self.data['workload']['threads'] = True
        self.assertIn('threads', self.invoke(2))

    def test_revision_mismatch_is_invalid(self):
        self.data['model']['revision'] = 'wrong revision'
        self.assertIn('differs', self.invoke(2))

    def test_duplicate_profile_is_invalid(self):
        self.data['profiles'] = [self.profile, self.profile]
        self.assertIn('duplicate profile', self.invoke(2))

    def test_disallow_unknown_fields_and_duplicate_keys(self):
        self.data['workload']['gpu_offload'] = True
        self.assertIn('gpu_offload', self.invoke(2))
        self.assertIn('duplicate JSON field', self.invoke(2, '{"budget": {}, "budget": {}}'))

    def test_no_nan(self):
        self.assertIn('non-finite', self.invoke(2, '{"budget": NaN}'))

    def test_negative_observation_invalid(self):
        self.profile['runs'][0]['ttft_ms'] = -1
        self.assertIn('ttft_ms', self.exact(2))

    def assert_invalid_path(self, path):
        p = subprocess.run([sys.executable, '-B', str(CLI), str(path)], text=True,
                           capture_output=True, timeout=3)
        self.assertEqual(p.returncode, 2, p.stderr + p.stdout)
        self.assertIn('profile bundle must be a regular file', p.stderr)
        self.assertEqual(p.stdout, '')
        self.assertNotIn('Traceback', p.stderr)

    @unittest.skipUnless(hasattr(os, 'mkfifo'), 'POSIX FIFO required')
    def test_fifo_cannot_block_offline_cli(self):
        with tempfile.TemporaryDirectory() as root:
            fifo = Path(root) / 'request.json'
            os.mkfifo(fifo)
            self.assert_invalid_path(fifo)
            alias = Path(root) / 'alias.json'
            alias.symlink_to(fifo)
            self.assert_invalid_path(alias)

    def test_directory_is_not_a_profile_bundle(self):
        with tempfile.TemporaryDirectory() as root:
            self.assert_invalid_path(Path(root))

    @unittest.skipUnless(os.name == 'posix', 'POSIX symlink required')
    def test_symlink_to_regular_bundle_still_works(self):
        with tempfile.TemporaryDirectory() as root:
            alias = Path(root) / 'alias.json'
            alias.symlink_to(EXAMPLE)
            p = subprocess.run([sys.executable, '-B', str(CLI), str(alias)],
                               text=True, capture_output=True, timeout=3)
            self.assertEqual(p.returncode, 3, p.stderr)
            self.assertEqual(json.loads(p.stdout)['reasons'], ['no_exact_profile'])

    def test_unreadable_file(self):
        p = subprocess.run([sys.executable, str(CLI), str(ROOT / 'missing.json')], text=True,
                           capture_output=True, timeout=5)
        self.assertEqual(p.returncode, 2)
        self.assertIn('Invalid input:', p.stderr)


if __name__ == '__main__':
    unittest.main()
