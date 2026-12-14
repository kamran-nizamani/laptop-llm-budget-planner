import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'evidence' / 'cloud-cpu-profile.json'


class CloudEvidence(unittest.TestCase):
    def test_replay_matches_bundled_report(self):
        p = subprocess.run([sys.executable, str(ROOT / 'planner.py'), str(SOURCE)],
                           capture_output=True, text=True, timeout=5)
        self.assertEqual(p.returncode, 0, p.stderr)
        actual = json.loads(p.stdout)
        expected = json.loads((ROOT / 'evidence' / 'planner-report.json').read_text())
        self.assertEqual(actual, expected)
        self.assertEqual(actual['profile']['successful_runs'], 20)
        self.assertEqual(actual['profile']['observed_nearest_rank_p95_ttft_ms'], 123)
        self.assertEqual(actual['profile']['max_observed_peak_rss_bytes'], 52695040)

    def test_cloud_profile_does_not_transfer_to_another_cpu(self):
        request = json.loads(SOURCE.read_text())
        request['workload']['cpu'] = 'different CPU'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'other.json'
            path.write_text(json.dumps(request))
            p = subprocess.run([sys.executable, str(ROOT / 'planner.py'), str(path)],
                               capture_output=True, text=True, timeout=5)
        self.assertEqual(p.returncode, 3, p.stderr)
        self.assertEqual(json.loads(p.stdout)['reasons'], ['no_exact_profile'])
