"""Meaningful timing/sequence checks using synthetic features, not model data."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('highlight_context_under_test', ROOT / 'src/highlight_context.py')
highlight = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = highlight
spec.loader.exec_module(highlight)


class HighlightContextTests(unittest.TestCase):
    def features(self, duration=120, starts=(30, 70)):
        rng = np.random.default_rng(519)
        chroma = rng.uniform(.05, .3, size=(12, duration))
        rms = np.full(duration, .1)
        pattern = np.eye(12)[:, [0, 4, 7, 2, 5, 9, 11, 3, 8, 1]]
        for start in starts:
            chroma[:, start:start + 10] = pattern
            rms[start:start + 10] = 1
        return chroma, rms, np.arange(duration) + .5

    def test_repeated_sequence_selected_and_six_ordered_real_windows(self):
        c, r, t = self.features()
        result = highlight.analyse_grid(c, r, t, 120)
        self.assertEqual(result['highlight_status'], 'ok')
        self.assertEqual(result['highlight_center_sec_v2'], 35)
        self.assertEqual(result['highlight_matched_center_sec_v2'], 75)
        self.assertEqual(result['context_clip_starts_sec'], [20, 25, 30, 35, 40, 45])
        self.assertEqual(result['highlight_start_sec_v2'], 30)
        self.assertAlmostEqual(result['highlight_repeat_similarity_v2'], 1)

    def test_long_recording_uses_seconds_not_pooled_indices(self):
        duration = 600
        c, r, t = self.features(duration, starts=(420, 500))
        # Ten original feature frames per second. The result must retain the
        # late 425-second location instead of shrinking it towards the intro.
        source_times = np.arange(duration * 10) / 10 + .05
        result = highlight.detect_from_frames(np.repeat(c, 10, axis=1), np.repeat(r, 10), source_times, duration)
        self.assertEqual(result['highlight_center_sec_v2'], 425)
        self.assertEqual(result['context_clip_starts_sec'][0], 410)
        self.assertEqual(result['diagnostics']['feature_time_sec'][-1], 599.5)

    def test_grid_uses_shared_real_time_bins(self):
        c = np.tile(np.arange(40, dtype=float), (12, 1))
        r = np.arange(40, dtype=float)
        pc, pr, times = highlight.aggregate_frames(c, r, np.arange(40) * .25, 10)
        self.assertEqual(pc.shape, (12, 10))
        np.testing.assert_allclose(pr, np.arange(10) * 4 + 1.5)
        np.testing.assert_allclose(pc[3], pr)
        np.testing.assert_allclose(times, np.arange(10) + .5)

    def test_nearby_and_overlapping_windows_not_used_as_repeat(self):
        c, r, t = self.features()
        result = highlight.analyse_grid(c, r, t, 120)
        d = result['diagnostics']
        for a, b in zip(d['time_sec'], d['matched_window_center_sec']):
            if b is not None:
                self.assertGreaterEqual(abs(a - b), 12 - 1e-9)

    def test_boundary_top_candidate_is_flagged_not_shifted_or_duplicated(self):
        c, r, t = self.features(starts=(0, 70))
        r[70:80] = .8
        result = highlight.analyse_grid(c, r, t, 120)
        self.assertEqual(result['highlight_center_sec_v2'], 75)
        self.assertIn('boundary_constraint_applied', result['highlight_qa_flags'])
        self.assertEqual(result['diagnostics']['unrestricted_best_center_sec'], 5)
        self.assertEqual(len(set(result['context_clip_starts_sec'])), 6)

    def test_short_file_has_no_fabricated_context(self):
        c, r, t = self.features(duration=20, starts=())
        result = highlight.analyse_grid(c, r, t, 20)
        self.assertEqual(result['highlight_status'], 'no_context')
        self.assertIsNone(result['context_clip_starts_sec'])

    def test_silence_and_flat_scores_are_explicit(self):
        c = np.zeros((12, 60))
        t = np.arange(60) + .5
        silent = highlight.analyse_grid(c, np.zeros(60), t, 60)
        self.assertEqual(silent['highlight_status'], 'silent')
        self.assertIsNone(silent['context_clip_starts_sec'])
        c[0] = 1
        flat = highlight.analyse_grid(c, np.ones(60), t, 60)
        self.assertEqual(flat['highlight_status'], 'ok')
        self.assertIn('flat_candidate_scores', flat['highlight_qa_flags'])
        self.assertTrue(flat['highlight_review_required'])

    def test_inconsistent_time_axis_and_missing_bins_rejected(self):
        c, r, t = self.features()
        with self.assertRaisesRegex(ValueError, 'true, regular'):
            highlight.analyse_grid(c, r, t / 10, 120)
        with self.assertRaisesRegex(ValueError, 'one frame axis'):
            highlight.aggregate_frames(c, r[:-1], t, 120)
        with self.assertRaisesRegex(ValueError, 'empty detector bin'):
            highlight.aggregate_frames(c[:, ::2], r[::2], t[::2], 120)

    def test_detector_is_deterministic_and_records_fixed_config(self):
        c, r, t = self.features()
        a = highlight.analyse_grid(c, r, t, 120)
        b = highlight.analyse_grid(c, r, t, 120)
        self.assertEqual(a, b)
        self.assertEqual(a['highlight_config_fingerprint'], highlight.HighlightConfig().fingerprint())
        self.assertEqual(a['highlight_config']['context_seconds'], 30)


if __name__ == '__main__':
    unittest.main()
