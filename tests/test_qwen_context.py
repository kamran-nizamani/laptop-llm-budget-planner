"""Regression checks for the checked-in, offline controlled comparison."""
import copy
import json
from pathlib import Path
import sys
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

    def test_rejects_confound(self):
        raw = copy.deepcopy(self.inputs)
        raw['samples'][0]['prompt_tokens'] += 1
        with self.assertRaisesRegex(ValueError, 'different token counts'):
            summarize(raw)
