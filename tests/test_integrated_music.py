"""Context 통합표 회귀 검사. 합성 단위벡터·가짜 해시는 임시 fixture 전용이다.

실제 모델 추론·다운로드나 저장소 data/ 변경은 수행하지 않는다.
Run: python -m unittest discover -s tests -v
"""
from __future__ import annotations
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import integrated_music as music
from highlight_context import HighlightConfig
from extract_mert_context import context_extraction_config
from extract_mert_features import MertExtractionConfig, MODEL_ID, MODEL_REVISION, REVIEWED_CODE_SHA256


def fingerprint(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode('utf-8')).hexdigest()


class IntegratedMusicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.qa = music.load_inputs(ROOT / 'data')

    def setUp(self):
        self.raw = self.__class__.raw.copy(deep=True)
        self.table, self.config = music.prepare_table(self.raw)
        temporary = tempfile.TemporaryDirectory(prefix='SYNTHETIC_context_unit_test_')
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        cfg = HighlightConfig()
        settings = context_extraction_config({'highlight_config': asdict(cfg),
                                              'highlight_config_fingerprint': cfg.fingerprint()})
        # Deliberately synthetic records for validation tests; never production data.
        self.meta = {'config': settings, 'config_fingerprint': fingerprint(settings),
            'test_fixture': 'SYNTHETIC; no audio or model inference',
            'model': {'model_id': MODEL_ID, 'revision': MODEL_REVISION,
                'reviewed_code_sha256': REVIEWED_CODE_SHA256, 'weights_sha256': '0' * 64,
                'state_dict_loading': {'strict': True, 'tensor_count': 211, 'missing_keys': [],
                    'unexpected_keys': [], 'all_loaded_tensors_exactly_equal': True}}}

    def rows(self, n=None):
        n = len(self.raw) if n is None else n
        vectors = np.random.default_rng(20261119).normal(size=(n, 6, 768)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=2, keepdims=True)
        rows = []
        for i, (song, sequence) in enumerate(zip(self.raw.iloc[:n].itertuples(index=False), vectors)):
            rows.append({'melon_song_id': song.melon_song_id,
                'highlight_status': 'ok', 'highlight_center_sec_v2': 60.,
                'highlight_start_sec_v2': 55., 'highlight_end_sec_v2': 65.,
                'highlight_repeat_similarity_v2': .8, 'highlight_rms_v2': .2,
                'highlight_score_v2': .7, 'highlight_matched_center_sec_v2': 90.,
                'highlight_review_required': False, 'highlight_qa_flags': [],
                'diagnostics': {'time_sec': [50., 60.], 'score': [.4, .7], 'eligible_full_context': [True, True]},
                'context_clip_starts_sec': [45., 50., 55., 60., 65., 70.],
                'mert_context_requested_clip_starts_sec': [45., 50., 55., 60., 65., 70.],
                'mert_context_anchor_sec': 60., 'mert_context_status': 'ok',
                'mert_context_sequence': sequence.tolist(),
                'mert_context_config_fingerprint': self.meta['config_fingerprint'],
                'mert_context_highlight_config_fingerprint': HighlightConfig().fingerprint(),
                'mert_context_clip_starts_sec': [45., 50., 55., 60., 65., 70.],
                'mert_context_clip_rms': [.1, .2, .3, .4, .2, .1], 'mert_context_error': '',
                'mert_context_source_sr': 44100, 'audio_duration_sec': float(song.duration_sec),
                'audio_sha256': f'{i:064x}', 'detector_audio_sha256': f'{i:064x}'})
        return rows

    def cache(self, rows, metadata=True, key='mert_context_config'):
        path = self.work / 'SYNTHETIC_fixture.parquet'
        arrow = pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False)
        schema = dict(arrow.schema.metadata or {})
        if metadata is not None:
            schema[key.encode()] = json.dumps(self.meta if metadata is True else metadata).encode('utf-8')
        pq.write_table(arrow.replace_schema_metadata(schema), path)
        return path

    def attach(self, rows=None, metadata=True, key='mert_context_config'):
        return music.attach_mert(self.table, self.cache(self.rows() if rows is None else rows, metadata, key))

    def test_prepare_preserves_original_columns_and_review_candidates(self):
        pd.testing.assert_frame_equal(self.table[self.raw.columns], self.raw)
        review = music.outlier_review(self.raw)
        for mid, columns in self.table.set_index('melon_song_id').qa_iqr_columns.items():
            self.assertEqual(set(columns), set(review.loc[review.melon_song_id.eq(mid), 'column']))

    def test_scaler_and_first_two_pca_axes_are_unchanged(self):
        z = StandardScaler().fit_transform(self.raw[music.CORE])
        np.testing.assert_allclose(self.table[['audio_z_' + c for c in music.CORE]], z, atol=1e-13)
        old = PCA(n_components=2, svd_solver='full').fit(z)
        np.testing.assert_allclose(self.table[['pc1', 'pc2']], old.transform(z), atol=1e-12)
        np.testing.assert_allclose(self.config['pca_explained_variance_ratio'][:2], old.explained_variance_ratio_)

    def test_input_matching_ignores_row_order_and_rejects_duplicate_id(self):
        for name in music.INPUTS:
            source = pd.read_csv(ROOT / 'data' / name, encoding='utf-8-sig', dtype={'melon_song_id': 'string'})
            source.sample(frac=1, random_state=17).to_csv(self.work / name, index=False)
        restored, qa = music.load_inputs(self.work)
        pd.testing.assert_frame_equal(restored, self.raw)
        self.assertTrue(qa['통과'].all())
        chart = pd.read_csv(self.work / 'songs.csv', dtype={'melon_song_id': 'string'})
        chart.loc[1, 'melon_song_id'] = chart.loc[0, 'melon_song_id']
        chart.to_csv(self.work / 'songs.csv', index=False)
        with self.assertRaises(ValueError):
            music.load_inputs(self.work)

    def test_shuffled_context_join_and_column_whitelist(self):
        rows = self.rows()
        for row in rows:
            row.update(mert_embedding=[1., 2.], mert_status='OLD_V1', pilot_audio_asset='SYNTHETIC.wav',
                       mert_context_config={'SYNTHETIC': True}, mert_context_model_metadata={'SYNTHETIC': True})
        shuffled = pd.DataFrame(rows).sample(frac=1, random_state=41).to_dict('records')
        merged, _ = self.attach(shuffled)
        self.assertEqual(merged.melon_song_id.tolist(), self.table.melon_song_id.tolist())
        expected = {r['melon_song_id']: r['mert_context_sequence'] for r in rows}
        for row in merged.itertuples(index=False):
            np.testing.assert_array_equal(row.mert_context_sequence, np.asarray(expected[row.melon_song_id], np.float32))
        for name in ['diagnostics', 'mert_status', 'mert_embedding', 'pilot_audio_asset', 'mert_context_config',
                     'mert_context_model_metadata', 'context_clip_starts_sec', 'mert_context_requested_clip_starts_sec']:
            self.assertNotIn(name, merged)
        self.assertIn('highlight_diagnostics', merged)
        pd.testing.assert_frame_equal(merged[self.raw.columns], self.raw)

    def test_duplicate_and_outside_context_ids_are_rejected(self):
        row = self.rows(1)[0]
        for rows in [[row, row], [dict(row, melon_song_id='NOT_A_CHART_SONG')]]:
            with self.assertRaises(ValueError):
                self.attach(rows)

    def test_v1_and_missing_metadata_are_rejected(self):
        with self.assertRaises(ValueError):
            self.attach(self.rows(1), metadata=None)
        row = {'melon_song_id': self.raw.loc[0, 'melon_song_id'], 'mert_status': 'ok',
               'mert_embedding': [1.] + [0.] * 767}
        old = {'config': asdict(MertExtractionConfig()), 'config_fingerprint': MertExtractionConfig().fingerprint()}
        with self.assertRaises(ValueError):
            self.attach([row], old, 'mert_config')

    def test_context_metadata_fallback_keys(self):
        for key, meta in [('mert_config', self.meta), ('analysis_config', {'mert': self.meta})]:
            merged, config = self.attach(self.rows(1), meta, key)
            self.assertEqual(config, self.meta)
            self.assertEqual(merged.loc[0, 'mert_context_status'], 'ok')

    def test_bad_layout_zero_nonfinite_and_unnormalised_sequences_rejected(self):
        row = self.rows(1)[0]
        for values in [np.zeros((6, 768)), np.ones((6, 768)), np.ones((5, 768)),
                       np.ones((768, 6)), np.ones(4608), np.full((6, 768), np.nan)]:
            with self.subTest(shape=values.shape), self.assertRaises(ValueError):
                self.attach([dict(row, mert_context_sequence=values.tolist())])

    def test_changed_context_settings_rejected_even_with_recomputed_hash(self):
        changes = {'model_id': 'OTHER', 'revision': 'OTHER', 'sampling_rate': 16000, 'clip_seconds': 10.,
                   'clip_count': 5, 'embedding_dimension': 128, 'hidden_layer': 'OTHER', 'pooling': 'old_mean',
                   'distance': 'unordered', 'state_dict_compat': 'OTHER', 'edge_rule': 'clamp'}
        for field, replacement in changes.items():
            meta = json.loads(json.dumps(self.meta))
            meta['config'][field] = replacement
            meta['config_fingerprint'] = fingerprint(meta['config'])
            row = dict(self.rows(1)[0], mert_context_config_fingerprint=meta['config_fingerprint'])
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.attach([row], meta)
        meta = json.loads(json.dumps(self.meta))
        meta['config']['highlight_config']['hop_length'] *= 2
        meta['config']['highlight_config_fingerprint'] = fingerprint(meta['config']['highlight_config'])
        meta['config_fingerprint'] = fingerprint(meta['config'])
        row = dict(self.rows(1)[0], mert_context_config_fingerprint=meta['config_fingerprint'],
                   mert_context_highlight_config_fingerprint=meta['config']['highlight_config_fingerprint'])
        with self.assertRaises(ValueError):
            self.attach([row], meta)

    def test_strict_model_loading_metadata_required(self):
        for field, value in [('strict', False), ('tensor_count', 210), ('missing_keys', ['SYNTHETIC']),
                             ('unexpected_keys', ['SYNTHETIC']), ('all_loaded_tensors_exactly_equal', False)]:
            meta = json.loads(json.dumps(self.meta))
            meta['model']['state_dict_loading'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.attach(self.rows(1), meta)
        meta = json.loads(json.dumps(self.meta))
        meta.pop('model')
        with self.assertRaises(ValueError):
            self.attach(self.rows(1), meta)

    def test_metadata_and_each_row_hashes_must_match(self):
        meta = json.loads(json.dumps(self.meta))
        meta['config_fingerprint'] = 'SYNTHETIC_BAD_HASH'
        with self.assertRaises(ValueError):
            self.attach(self.rows(1), meta)
        for field in ['mert_context_config_fingerprint', 'mert_context_highlight_config_fingerprint']:
            rows = self.rows(2)
            rows[1][field] = 'SYNTHETIC_OTHER_ROW_HASH'
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.attach(rows)

    def test_success_needs_correct_anchor_times_bounds_rms_and_source(self):
        changes = [{'highlight_status': 'error'}, {'highlight_center_sec_v2': 60.1},
            {'highlight_start_sec_v2': 54.}, {'highlight_end_sec_v2': 66.}, {'mert_context_anchor_sec': 61.},
            {'audio_duration_sec': 74.99}, {'mert_context_source_sr': 22050.5}, {'mert_context_source_sr': np.nan},
            {'mert_context_clip_starts_sec': [45., 50., 55., 60., 65., 65.]},
            {'mert_context_requested_clip_starts_sec': [45., 50., 55., 60., 65., 65.]},
            {'context_clip_starts_sec': [45., 50., 55., 60., 65., 65.]},
            {'mert_context_clip_rms': [0., 0., -1., 0., 0., 0.]}, {'mert_context_clip_rms': [0.] * 5},
            {'audio_sha256': None}, {'detector_audio_sha256': 'f' * 64}]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.attach([{**self.rows(1)[0], **change}])

    def test_actual_times_use_source_sample_rounding(self):
        row = self.rows(1)[0]
        centre, sr = 60.01234567, 22050
        requested = centre - 15 + np.arange(6) * 5
        actual = (round(requested[0] * sr) + np.arange(6) * 5 * sr) / sr
        row.update(highlight_center_sec_v2=centre, highlight_start_sec_v2=centre-5, highlight_end_sec_v2=centre+5,
                   mert_context_anchor_sec=centre, mert_context_source_sr=sr, context_clip_starts_sec=requested.tolist(),
                   mert_context_requested_clip_starts_sec=requested.tolist(), mert_context_clip_starts_sec=actual.tolist())
        merged, _ = self.attach([row])
        np.testing.assert_array_equal(merged.loc[0, 'mert_context_clip_starts_sec'], actual)

    def test_review_and_duration_flags_preserve_original_rows(self):
        rows = self.rows()
        clean = self.table.index[~self.table.qa_review_flag].tolist()[:4]
        for i, delta in zip(clean[:3], [2., 2.001, -2.001]):
            rows[i]['audio_duration_sec'] += delta
        rows[clean[3]]['highlight_review_required'] = True
        rows[clean[3]]['highlight_qa_flags'] = ['SYNTHETIC_REVIEW']
        merged, _ = self.attach(rows)
        self.assertFalse(merged.loc[clean[0], 'qa_audio_duration_mismatch'])
        self.assertFalse(merged.loc[clean[0], 'qa_review_flag'])
        for i in clean[1:]:
            self.assertTrue(merged.loc[i, 'qa_review_flag'])
        pd.testing.assert_frame_equal(merged[self.raw.columns], self.raw)

    def test_failed_and_absent_sequences_are_not_imputed_or_compared(self):
        rows = self.rows(2)
        rows[1].update(mert_context_status='error', mert_context_sequence=None, mert_context_clip_starts_sec=None,
                       mert_context_clip_rms=None, mert_context_error='SYNTHETIC failure')
        merged, _ = self.attach(rows)
        self.assertIsNone(merged.loc[1, 'mert_context_sequence'])
        self.assertEqual(merged.loc[1, 'mert_context_status'], 'error')
        self.assertEqual(merged.loc[2, 'mert_context_status'], 'not_extracted')
        self.assertTrue(pd.isna(merged.loc[2, 'mert_context_sequence']))
        distances = music.view_distances(merged)
        self.assertTrue(np.isnan(distances['mert'][1:, :]).all())
        neighbors, _ = music.neighbor_summaries(merged, distances)
        self.assertEqual(neighbors.loc[1, 'mert_neighbor_ids'], [])
        self.assertTrue(pd.isna(neighbors.loc[1, 'audio_mert_neighbor_jaccard']))
        rows[1]['mert_context_sequence'] = rows[0]['mert_context_sequence']
        with self.assertRaises(ValueError):
            self.attach(rows)

    def test_distances_use_all_six_features_and_time_order_not_pca_rank(self):
        rows = self.rows(2)
        values = np.eye(768, dtype=np.float32)[:6]
        rows[0]['mert_context_sequence'], rows[1]['mert_context_sequence'] = values.tolist(), values[::-1].tolist()
        frame, _ = self.attach(rows)
        original = music.view_distances(frame)
        self.assertAlmostEqual(original['mert'][0, 1], 1.)
        changed = frame.copy()
        changed[['pc1', 'pc2', 'pc3']] = 100000
        changed['rank'] = changed['rank'].iloc[::-1].to_numpy()
        for name, distance in music.view_distances(changed).items():
            np.testing.assert_allclose(distance, original[name], equal_nan=True)
        np.testing.assert_allclose(original['audio'], pairwise_distances(StandardScaler().fit_transform(self.raw[music.CORE])))
        np.testing.assert_allclose(original['stem'], pairwise_distances(np.sqrt(self.raw[music.STEMS])) / np.sqrt(2))

    def test_neighbors_exclude_self_and_exact_same_artist(self):
        frame = pd.DataFrame({'melon_song_id': ['a', 'b', 'c', 'd'], 'artist': ['same', 'same', 'different1', 'different2']})
        distance = np.array([[0, .01, .1, .2], [.01, 0, .2, .3], [.1, .2, 0, .4], [.2, .3, .4, 0]])
        ids, values = music._neighbors(frame, distance, 2, True)
        self.assertEqual(ids[0], ['c', 'd'])
        self.assertEqual(values[0], [.1, .2])
        for i, selected in enumerate(ids):
            self.assertNotIn(frame.loc[i, 'melon_song_id'], selected)

    def test_nested_parquet_roundtrip_and_reloading_final_file(self):
        rows = self.rows()
        rows[2].update(mert_context_status='error', mert_context_sequence=None, mert_context_clip_starts_sec=None,
                       mert_context_clip_rms=None, mert_context_error='SYNTHETIC failure', diagnostics={})
        merged, meta = self.attach(rows)
        complete, neighbors = music.neighbor_summaries(merged, music.view_distances(merged))
        target = self.work / 'SYNTHETIC_TEST_ONLY_analysis.parquet'
        music.save_analysis(complete, {**self.config, **neighbors, 'mert': meta}, target)
        actual = pd.read_parquet(target)
        pd.testing.assert_frame_equal(actual[self.raw.columns], self.raw)
        for col in complete:
            for left, right in zip(complete[col], actual[col]):
                self.assertTrue(music._nested_equal(left, right), col)
        self.assertIsNone(actual.loc[2, 'mert_context_sequence'])
        np.testing.assert_array_equal(music.unpack_context_sequence(actual.loc[0, 'mert_context_sequence']),
                                       complete.loc[0, 'mert_context_sequence'])
        self.assertEqual(music.read_parquet_metadata(target)['mert_context_config'], self.meta)
        reloaded, config = music.attach_mert(self.table, target)
        self.assertEqual(config, self.meta)
        np.testing.assert_allclose(music.view_distances(reloaded)['mert'], music.view_distances(complete)['mert'], equal_nan=True)


if __name__ == '__main__':
    unittest.main()
