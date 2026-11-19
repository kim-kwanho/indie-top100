"""Ordered-context unit checks; all vectors/audio are synthetic temporary fixtures."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import extract_mert_context as context
from extract_mert_features import MertExtractionConfig


def highlight(centre=20.0, **changes):
    settings = {"version": "SYNTHETIC_TEST_DETECTOR", "pool_limit": 400}
    result = {"highlight_status": "ok", "highlight_center_sec_v2": centre,
              "context_clip_starts_sec": (centre - 15 + np.arange(6) * 5).tolist(),
              "highlight_config": settings,
              "highlight_config_fingerprint": hashlib.sha256(
                  json.dumps(settings, sort_keys=True).encode("utf-8")).hexdigest()}
    result.update(changes)
    return result


def sequence():
    return np.eye(768, dtype=np.float32)[:6]


class ContextTests(unittest.TestCase):
    def test_matching_positions_preserve_order(self):
        ordered = sequence()
        reversed_order = ordered[::-1]
        np.testing.assert_array_equal(ordered.mean(axis=0), reversed_order.mean(axis=0))
        distances = context.context_cosine_distance([ordered, ordered, reversed_order])
        self.assertAlmostEqual(distances[0, 1], 0)
        self.assertAlmostEqual(distances[0, 2], 1)
        np.testing.assert_array_equal(distances, distances.T)
        np.testing.assert_array_equal(np.diag(distances), 0)

    def test_sequence_shape_finite_and_unit_checks(self):
        bad = [None, np.zeros((6, 768)), np.ones((6, 768)), sequence()[:5],
               np.full((6, 768), np.nan), np.full((6, 768), np.inf)]
        for item in bad:
            with self.subTest(shape=np.shape(item)), self.assertRaises((ValueError, TypeError)):
                context.validate_context_sequence(item)
        with self.assertRaises(ValueError):
            context.context_cosine_distance(sequence())

    def test_parquet_nested_object_sequence_restores_its_two_dimensions(self):
        nested = np.empty(6, dtype=object)
        for i, vector in enumerate(sequence()):
            nested[i] = vector
        np.testing.assert_array_equal(context.validate_context_sequence(nested), sequence())

    def test_context_times_are_consecutive_exact_and_bounded(self):
        samples, times = context.validate_context_positions(highlight(), 40, 22050)
        np.testing.assert_array_equal(samples, np.arange(5, 35, 5) * 22050)
        np.testing.assert_array_equal(times, np.arange(5, 35, 5))
        for item, duration in [(highlight(), 29.99), (highlight(14.9), 40),
                               (highlight(25.1), 40),
                               (highlight(context_clip_starts_sec=[5, 10, 15, 20, 25, 25]), 40),
                               (highlight(context_clip_starts_sec=[5, 10, 15, 20, 25]), 40),
                               (highlight(highlight_status="error"), 40)]:
            with self.subTest(item=item), self.assertRaises(ValueError):
                context.validate_context_positions(item, duration, 22050)

    def test_rounding_changes_times_by_at_most_half_a_sample(self):
        item = highlight(20.01234567)
        samples, times = context.validate_context_positions(item, 41, 44100)
        np.testing.assert_array_equal(np.diff(samples), 5 * 44100)
        self.assertTrue(np.all(np.abs(times - item["context_clip_starts_sec"]) <= .500001 / 44100))

    def test_detector_hash_cannot_be_faked_or_omitted(self):
        for item in [highlight(highlight_config_fingerprint="wrong"),
                     highlight(highlight_config=None), {}]:
            with self.assertRaises(ValueError):
                context.context_extraction_config(item)

    def valid_cached(self):
        item = highlight()
        settings = context.context_extraction_config(item)
        return {"mert_context_status": "ok", "audio_sha256": "SYNTHETIC_AUDIO_HASH",
                "audio_duration_sec": 40.0, "mert_context_source_sr": 24000,
                "mert_context_anchor_sec": 20.0,
                "mert_context_requested_clip_starts_sec": item["context_clip_starts_sec"],
                "mert_context_clip_starts_sec": item["context_clip_starts_sec"],
                "mert_context_highlight_config_fingerprint": item["highlight_config_fingerprint"],
                "mert_context_sequence": sequence().tolist(),
                "mert_context_config_fingerprint": context._fingerprint(settings)}

    def test_cache_checks_settings_audio_anchor_and_each_clip(self):
        item, row = highlight(), self.valid_cached()
        args = dict(audio_sha256="SYNTHETIC_AUDIO_HASH", highlight_result=item, duration=40.0, source_rate=24000)
        self.assertTrue(context.context_cache_matches(row, **args))
        changes = [{"mert_context_status": "error"}, {"audio_sha256": "OTHER_AUDIO"},
                   {"mert_context_anchor_sec": 20.01}, {"mert_context_config_fingerprint": "OLD_FIXED_POSITION"},
                   {"mert_context_clip_starts_sec": [5, 10, 15, 20, 25, 25]},
                   {"mert_context_requested_clip_starts_sec": [5, 10, 15, 20, 25, 25]},
                   {"mert_context_highlight_config_fingerprint": "OTHER_DETECTOR"},
                   {"mert_context_sequence": None}, {"mert_context_source_sr": 22050}]
        for change in changes:
            with self.subTest(change=change):
                self.assertFalse(context.context_cache_matches({**row, **change}, **args))
        self.assertFalse(context.context_cache_matches(
            {"mert_status": "ok", "mert_embedding": np.ones(768)}, **args))
        self.assertFalse(context.context_cache_matches(row, **{**args, "highlight_result": highlight(20.1)}))

    def test_stage_changes_and_original_signal_rms_are_separate(self):
        values = np.repeat(sequence()[::2], 2, axis=0)
        result = context.stage_change_summary(values, [.1, .1, .4, .4, .2, .2])
        self.assertEqual(result["before_highlight_cosine_distance"], 1)
        self.assertEqual(result["highlight_after_cosine_distance"], 1)
        self.assertAlmostEqual(result["before_mean_clip_rms"], .1)
        self.assertAlmostEqual(result["highlight_mean_clip_rms"], .4)
        self.assertAlmostEqual(result["after_mean_clip_rms"], .2)

    def test_extracts_all_clips_without_model_calls_or_final_average(self):
        import soundfile as sf
        with tempfile.TemporaryDirectory(prefix="SYNTHETIC_CONTEXT_TEST_") as directory:
            path = Path(directory) / "SYNTHETIC.wav"
            # Forty seconds constant 0.25 amplitude. No real song is used.
            sf.write(path, np.full(40 * 24000, .25, dtype=np.float32), 24000, subtype="FLOAT")
            fake = SimpleNamespace(config=MertExtractionConfig(), model_metadata={"test_fixture": True},
                                   model=SimpleNamespace(training=False, parameters=lambda: iter(())))
            with patch.object(context, "_infer_vector", side_effect=list(sequence())) as encode:
                result = context.extract_context(path, highlight(), extractor=fake)
            self.assertEqual(result["mert_context_status"], "ok", result["mert_context_error"])
            self.assertEqual(encode.call_count, 6)
            np.testing.assert_array_equal(result["mert_context_sequence"], sequence())
            np.testing.assert_allclose(result["mert_context_clip_rms"], [.25] * 6)
            self.assertNotIn("mert_embedding", result)
            self.assertTrue(context.context_cache_matches(result, audio_sha256=result["audio_sha256"],
                                                          highlight_result=highlight(), duration=40, source_rate=24000))

    def test_failed_clip_returns_no_partial_or_imputed_sequence(self):
        import soundfile as sf
        with tempfile.TemporaryDirectory(prefix="SYNTHETIC_CONTEXT_FAILURE_") as directory:
            path = Path(directory) / "SYNTHETIC.wav"
            sf.write(path, np.full(40 * 24000, .25, dtype=np.float32), 24000, subtype="FLOAT")
            fake = SimpleNamespace(config=MertExtractionConfig(), model_metadata={},
                                   model=SimpleNamespace(training=False, parameters=lambda: iter(())))
            values = list(sequence()[:5]) + [ValueError("SYNTHETIC sixth-clip failure")]
            with patch.object(context, "_infer_vector", side_effect=values):
                result = context.extract_context(path, highlight(), extractor=fake)
            self.assertEqual(result["mert_context_status"], "error")
            self.assertIn("sixth-clip failure", result["mert_context_error"])
            for key in ["mert_context_sequence", "mert_context_clip_rms", "mert_context_clip_starts_sec"]:
                self.assertIsNone(result[key])

    def test_resampling_preserves_source_positions_and_preprocessor_rms(self):
        import soundfile as sf
        with tempfile.TemporaryDirectory(prefix="SYNTHETIC_CONTEXT_RESAMPLE_") as directory:
            path = Path(directory) / "SYNTHETIC.wav"
            sf.write(path, np.full((40 * 22050, 2), .125, dtype=np.float32), 22050, subtype="FLOAT")
            fake = SimpleNamespace(config=MertExtractionConfig(), model_metadata={},
                                   model=SimpleNamespace(training=False, parameters=lambda: iter(())))
            with patch.object(context, "_infer_vector", side_effect=list(sequence())) as encode:
                result = context.extract_context(path, highlight(20.01234567), extractor=fake)
            self.assertEqual(result["mert_context_status"], "ok", result["mert_context_error"])
            self.assertTrue(all(call.args[1].shape == (120000,) for call in encode.call_args_list))
            np.testing.assert_allclose(result["mert_context_clip_rms"], [.125] * 6)
            self.assertEqual(result["mert_context_source_sr"], 22050)
            np.testing.assert_allclose(np.diff(result["mert_context_clip_starts_sec"]), 5)


class ContextBatchTests(unittest.TestCase):
    def setUp(self):
        import pandas as pd
        import soundfile as sf

        temporary = tempfile.TemporaryDirectory(prefix="SYNTHETIC_CONTEXT_BATCH_")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.chart = pd.DataFrame({"rank": [1, 2], "melon_song_id": ["SYNTHETIC_1", "SYNTHETIC_2"]})
        self.manifest = self.directory / "SYNTHETIC_detections.json"
        self.cache = self.directory / "SYNTHETIC_context.parquet"
        self.detections = []
        for i, record in enumerate(self.chart.to_dict("records")):
            path = self.directory / (record["melon_song_id"] + ".wav")
            sf.write(path, np.full(40 * 24000, .125 + i * .125, dtype=np.float32), 24000, subtype="FLOAT")
            self.detections.append({**highlight(), **record, "audio_duration_sec": 40.0,
                                    "detector_audio_sha256": context.file_sha256(path),
                                    "diagnostics": {"time_sec": [15., 20., 25.]}})
        self.write_manifest()
        self.fake = SimpleNamespace(config=MertExtractionConfig(), model_metadata={"test_fixture": True},
                                    model=SimpleNamespace(training=False, parameters=lambda: iter(())))

    def write_manifest(self):
        self.manifest.write_text(json.dumps(self.detections), encoding="utf-8")

    def run_batch(self, **changes):
        args = {"detections_path": self.manifest, "model_cache": self.directory / "NO_MODEL_DOWNLOAD",
                "cache_path": self.cache, "progress": None}
        args.update(changes)
        return context.extract_context_dataset(self.chart, [self.directory], **args)

    def fake_inference(self):
        count = [0]

        def encode(*args):
            vector = sequence()[count[0] % 6]
            count[0] += 1
            return vector

        return patch.object(context, "_infer_vector", side_effect=encode)

    def seed_cache(self):
        with patch.object(context, "FrozenMertExtractor", return_value=self.fake), self.fake_inference():
            return self.run_batch()

    def test_full_batch_and_partial_resume_preserve_pending_rows(self):
        frame, metadata = self.seed_cache()
        self.assertEqual(frame.mert_context_status.tolist(), ["ok", "ok"])
        self.assertFalse(frame.mert_context_cache_reused.any())
        self.assertEqual(metadata["config_fingerprint"], context._fingerprint(metadata["config"]))
        with patch.object(context, "FrozenMertExtractor") as factory, patch.object(context, "_infer_vector") as encode:
            resumed, resumed_metadata = self.run_batch(ranks=[1])
        factory.assert_not_called()
        encode.assert_not_called()
        self.assertEqual(resumed["rank"].tolist(), [1])
        self.assertTrue(resumed.mert_context_cache_reused.all())
        restored, cached_metadata = context.read_context_cache(self.cache)
        self.assertEqual(set(restored["rank"]), {1, 2})
        self.assertEqual(cached_metadata["model"], metadata["model"])
        self.assertEqual(resumed_metadata["config_fingerprint"], metadata["config_fingerprint"])
        self.assertEqual(restored.loc[0, "diagnostics"]["time_sec"].tolist(), [15., 20., 25.])

    def test_changed_source_hash_is_not_reused_or_inferred(self):
        import soundfile as sf

        self.seed_cache()
        path = self.directory / "SYNTHETIC_1.wav"
        sf.write(path, np.full(40 * 24000, .75, dtype=np.float32), 24000, subtype="FLOAT")
        with patch.object(context, "FrozenMertExtractor") as factory:
            frame, metadata = self.run_batch(ranks=[1])
        factory.assert_not_called()
        self.assertEqual(frame.loc[0, "mert_context_status"], "error")
        self.assertIn("SHA256 differs", frame.loc[0, "mert_context_error"])
        self.assertIsNone(frame.loc[0, "mert_context_sequence"])
        self.assertFalse(frame.loc[0, "mert_context_cache_reused"])
        self.assertEqual(frame.loc[0, "mert_context_config_fingerprint"], metadata["config_fingerprint"])

    def test_seed_metadata_accepts_parquet_nested_numpy_scalars(self):
        frame, metadata = self.seed_cache()
        metadata["model"] = {"state_dict_loading": {"missing_keys": np.array([], dtype=object),
                                                     "tensor_count": np.int64(211)}}
        context.write_context_cache(frame, self.cache, metadata)
        _, saved_metadata = context.read_context_cache(self.cache)
        self.assertEqual(saved_metadata["model"]["state_dict_loading"],
                         {"missing_keys": [], "tensor_count": 211})

    def test_updated_source_and_manifest_force_reinference(self):
        import soundfile as sf

        self.seed_cache()
        path = self.directory / "SYNTHETIC_1.wav"
        sf.write(path, np.full(40 * 24000, .75, dtype=np.float32), 24000, subtype="FLOAT")
        self.detections[0]["detector_audio_sha256"] = context.file_sha256(path)
        self.write_manifest()
        with patch.object(context, "FrozenMertExtractor", return_value=self.fake) as factory, self.fake_inference() as encode:
            frame, _ = self.run_batch(ranks=[1])
        factory.assert_called_once()
        self.assertEqual(encode.call_count, 6)
        self.assertFalse(frame.mert_context_cache_reused.any())
        np.testing.assert_allclose(frame.loc[0, "mert_context_clip_rms"], [.75] * 6)

    def test_changed_anchor_force_reinference_and_retains_other_cached_song(self):
        self.seed_cache()
        self.detections[0].update(highlight_center_sec_v2=21., context_clip_starts_sec=[6., 11., 16., 21., 26., 31.])
        self.write_manifest()
        with patch.object(context, "FrozenMertExtractor", return_value=self.fake) as factory, self.fake_inference() as encode:
            frame, _ = self.run_batch(ranks=[1])
        factory.assert_called_once()
        self.assertEqual(encode.call_count, 6)
        self.assertFalse(frame.mert_context_cache_reused.any())
        np.testing.assert_array_equal(frame.loc[0, "mert_context_clip_starts_sec"], [6, 11, 16, 21, 26, 31])
        stored, _ = context.read_context_cache(self.cache)
        self.assertEqual(set(stored["rank"]), {1, 2})

    def test_changed_uniform_detector_settings_do_not_relabel_old_cached_vectors(self):
        old, old_metadata = self.seed_cache()
        for detection in self.detections:
            detection["highlight_config"] = {"version": "SYNTHETIC_NEW_DETECTOR"}
            detection["highlight_config_fingerprint"] = context._fingerprint(detection["highlight_config"])
        self.write_manifest()
        with patch.object(context, "FrozenMertExtractor", return_value=self.fake), self.fake_inference() as encode:
            new, metadata = self.run_batch(ranks=[1])
        self.assertEqual(encode.call_count, 6)
        self.assertFalse(new.mert_context_cache_reused.any())
        self.assertNotEqual(old_metadata["config_fingerprint"], metadata["config_fingerprint"])
        saved, _ = context.read_context_cache(self.cache)
        self.assertEqual(saved["rank"].tolist(), [1])
        self.assertTrue(saved.mert_context_config_fingerprint.eq(metadata["config_fingerprint"]).all())

    def test_shared_model_load_failure_stops_once_and_checkpoints_error(self):
        with patch.object(context, "FrozenMertExtractor", side_effect=RuntimeError("SYNTHETIC unavailable model")) as factory:
            with self.assertRaisesRegex(RuntimeError, "Shared MERT model could not be loaded"):
                self.run_batch()
        factory.assert_called_once()
        saved, metadata = context.read_context_cache(self.cache)
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved.loc[0, "mert_context_status"], "error")
        self.assertIn("unavailable model", saved.loc[0, "mert_context_error"])
        self.assertTrue(saved.mert_context_config_fingerprint.eq(metadata["config_fingerprint"]).all())

    def test_manifest_duplicate_outside_missing_and_mixed_settings_rejected(self):
        original = json.loads(json.dumps(self.detections))
        cases = [original + [original[0]], [{**original[0], "melon_song_id": "OUTSIDE"}], [original[0]]]
        mixed = json.loads(json.dumps(original))
        mixed[1]["highlight_config"] = {"version": "OTHER"}
        mixed[1]["highlight_config_fingerprint"] = context._fingerprint(mixed[1]["highlight_config"])
        cases.append(mixed)
        cases.append([{**original[0], "highlight_config_fingerprint": "bad"}, original[1]])
        for records in cases:
            with self.subTest(records=len(records)):
                self.detections = records
                self.write_manifest()
                with patch.object(context, "FrozenMertExtractor") as factory:
                    with self.assertRaises(ValueError):
                        self.run_batch()
                    factory.assert_not_called()

    def test_missing_audio_and_unavailable_highlight_are_explicit(self):
        (self.directory / "SYNTHETIC_1.wav").unlink()
        self.detections[1].update(highlight_status="no_context", highlight_center_sec_v2=None,
                                  context_clip_starts_sec=None)
        self.write_manifest()
        with patch.object(context, "FrozenMertExtractor") as factory:
            frame, metadata = self.run_batch()
        factory.assert_not_called()
        self.assertEqual(frame.mert_context_status.tolist(), ["missing_audio", "highlight_unavailable"])
        self.assertTrue(frame.mert_context_sequence.isna().all())
        saved, _ = context.read_context_cache(self.cache)
        self.assertTrue(saved.mert_context_config_fingerprint.eq(metadata["config_fingerprint"]).all())


if __name__ == "__main__":
    unittest.main()
