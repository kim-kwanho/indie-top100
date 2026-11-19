"""Check local detection resume/error contracts without decoding test audio."""
from dataclasses import asdict
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from highlight_context import HighlightConfig
from extract_highlight_context import _detect_one
from extract_mert_context import context_extraction_config


class DetectionCacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='highlight_cli_unit_')
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.song = {'rank': '1', 'melon_song_id': '123', 'title': 'Unit fixture'}
        self.path = self.folder / '123.mp3'

    def detected(self):
        cfg = HighlightConfig()
        return {'highlight_status': 'ok', 'highlight_center_sec_v2': 20.0,
                'highlight_config': asdict(cfg), 'highlight_config_fingerprint': cfg.fingerprint(),
                'diagnostics': {'time_sec': [20.0]}}

    def test_missing_audio_still_carries_context_settings(self):
        row, reused = _detect_one(self.song, [self.folder], None)
        self.assertFalse(reused)
        self.assertEqual(row['highlight_status'], 'missing_audio')
        self.assertIsNone(row['context_clip_starts_sec'])
        self.assertEqual(context_extraction_config(row)['clip_count'], 6)

    def test_error_keeps_hash_and_settings_without_fake_position(self):
        self.path.write_bytes(b'not real audio; detector is mocked')
        with patch('extract_highlight_context.detect_highlight', side_effect=ValueError('decode failed')):
            row, reused = _detect_one(self.song, [self.folder], None)
        self.assertEqual(row['highlight_status'], 'error')
        self.assertEqual(len(row['detector_audio_sha256']), 64)
        self.assertIsNone(row['highlight_center_sec_v2'])
        self.assertEqual(context_extraction_config(row)['clip_count'], 6)

    def test_reuses_only_unchanged_audio_and_configuration(self):
        self.path.write_bytes(b'fixture A')
        with patch('extract_highlight_context.detect_highlight', return_value=self.detected()) as detector:
            row, _ = _detect_one(self.song, [self.folder], None)
            resumed, reused = _detect_one(self.song, [self.folder], row)
        self.assertTrue(reused)
        self.assertEqual(detector.call_count, 1)
        self.assertEqual(row['detector_audio_sha256'], resumed['detector_audio_sha256'])

    def test_changed_audio_or_configuration_is_recomputed(self):
        self.path.write_bytes(b'fixture A')
        with patch('extract_highlight_context.detect_highlight', return_value=self.detected()) as detector:
            first, _ = _detect_one(self.song, [self.folder], None)
            self.path.write_bytes(b'fixture B')
            second, reused_audio = _detect_one(self.song, [self.folder], first)
            second['highlight_config_fingerprint'] = 'stale'
            _, reused_settings = _detect_one(self.song, [self.folder], second)
        self.assertFalse(reused_audio)
        self.assertFalse(reused_settings)
        self.assertEqual(detector.call_count, 3)


if __name__ == '__main__':
    unittest.main()
