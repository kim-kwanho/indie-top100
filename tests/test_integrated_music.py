"""통합 데이터의 회귀 검사. MERT 테스트 벡터는 실제 모델 출력이 아니다.

합성 단위벡터는 테스트의 메모리와 TemporaryDirectory 안에서만 사용한다.
모델 다운로드·추론과 저장소 data/의 변경은 수행하지 않는다.
Run from the repository root: python -m unittest discover -s tests -v
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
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


def load_module(name, file_name):
    import sys
    spec = importlib.util.spec_from_file_location(name, ROOT / 'src' / file_name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


music = load_module('integrated_music_under_test', 'integrated_music.py')
extractor = load_module('mert_config_under_test', 'extract_mert_features.py')


class IntegratedMusicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.qa = music.load_inputs(ROOT / 'data')

    def setUp(self):
        self.raw = self.__class__.raw.copy(deep=True)
        self.table, self.config = music.prepare_table(self.raw)
        self.temporary = tempfile.TemporaryDirectory(prefix='indie_synthetic_unit_test_')
        self.addCleanup(self.temporary.cleanup)
        self.work = Path(self.temporary.name)
        self.mert_config = json.loads(json.dumps({
            'config': asdict(extractor.MertExtractionConfig()),
            'config_fingerprint': extractor.MertExtractionConfig().fingerprint(),
            'test_fixture': 'SYNTHETIC UNIT VECTORS: no MERT model inference',
        }))

    def vectors(self, n):
        rng = np.random.default_rng(20261119)
        values = rng.normal(size=(n, 768)).astype(np.float32)
        return values / np.linalg.norm(values, axis=1, keepdims=True)

    def write_cache(self, rows, *, name='synthetic_fixture.parquet', metadata=None):
        path = self.work / name
        arrow = pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False)
        schema_metadata = dict(arrow.schema.metadata or {})
        if metadata is not None:
            schema_metadata[b'mert_config'] = json.dumps(metadata).encode('utf-8')
        pq.write_table(arrow.replace_schema_metadata(schema_metadata), path)
        return path

    def synthetic_rows(self):
        return [
            {'melon_song_id': mid, 'mert_status': 'ok', 'mert_embedding': vector.tolist(),
             'mert_config_fingerprint': self.mert_config['config_fingerprint'],
             'mert_clip_starts_sec': [5.0, 10.0], 'mert_error': ''}
            for mid, vector in zip(self.table.melon_song_id, self.vectors(len(self.table)))
        ]

    def test_prepare_preserves_every_original_column_and_row(self):
        before = self.raw.copy(deep=True)
        pd.testing.assert_frame_equal(self.table[self.raw.columns], before)
        pd.testing.assert_frame_equal(self.raw, before)
        self.assertEqual(len(self.table), 100)
        review = music.outlier_review(self.raw)
        for mid, columns in self.table.set_index('melon_song_id').qa_iqr_columns.items():
            expected = set(review.loc[review.melon_song_id.eq(mid), 'column'])
            self.assertEqual(set(columns), expected)

    def test_z_scores_match_existing_standard_scaler(self):
        expected = StandardScaler().fit_transform(self.raw[music.CORE])
        actual = self.table[['audio_z_' + col for col in music.CORE]].to_numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(actual.mean(axis=0), 0, atol=1e-12)
        np.testing.assert_allclose(actual.std(axis=0), 1, atol=1e-12)

    def test_pca_third_axis_preserves_existing_first_two_axes(self):
        z = StandardScaler().fit_transform(self.raw[music.CORE])
        old = PCA(n_components=2, svd_solver='full').fit(z)
        np.testing.assert_allclose(self.table[['pc1', 'pc2']], old.transform(z), atol=1e-12)
        np.testing.assert_allclose(self.config['pca_explained_variance_ratio'][:2],
                                   old.explained_variance_ratio_, atol=1e-14)

    def test_distance_uses_full_audio_space_not_pca_or_rank(self):
        frame = self.table.assign(mert_status='missing_audio', mert_embedding=None)
        first = music.view_distances(frame)
        altered = frame.copy()
        altered[['pc1', 'pc2', 'pc3']] = 100000
        altered['rank'] = altered['rank'].iloc[::-1].to_numpy()
        second = music.view_distances(altered)
        np.testing.assert_allclose(first['audio'], second['audio'])
        np.testing.assert_allclose(first['stem'], second['stem'])
        expected = pairwise_distances(StandardScaler().fit_transform(self.raw[music.CORE]))
        np.testing.assert_allclose(first['audio'], expected, atol=1e-10)
        hellinger = pairwise_distances(np.sqrt(self.raw[music.STEMS])) / np.sqrt(2)
        np.testing.assert_allclose(first['stem'], hellinger, atol=1e-10)

    def test_input_id_matching_is_independent_of_source_row_order(self):
        for name in music.INPUTS:
            source = pd.read_csv(ROOT / 'data' / name, encoding='utf-8-sig',
                                 dtype={'melon_song_id': 'string'})
            source.sample(frac=1, random_state=17).to_csv(self.work / name, index=False)
        restored, qa = music.load_inputs(self.work)
        pd.testing.assert_frame_equal(restored, self.raw)
        self.assertTrue(qa['통과'].all())

    def test_duplicate_chart_id_is_rejected(self):
        for name in music.INPUTS:
            shutil.copyfile(ROOT / 'data' / name, self.work / name)
        chart = pd.read_csv(self.work / 'songs.csv', dtype={'melon_song_id': 'string'})
        chart.loc[1, 'melon_song_id'] = chart.loc[0, 'melon_song_id']
        chart.to_csv(self.work / 'songs.csv', index=False)
        with self.assertRaises(ValueError):
            music.load_inputs(self.work)

    def test_shuffled_mert_rows_join_by_song_id(self):
        rows = self.synthetic_rows()
        frame = pd.DataFrame(rows).sample(frac=1, random_state=41)
        cache = self.write_cache(frame.to_dict('records'), metadata=self.mert_config)
        merged, _ = music.attach_mert(self.table, cache)
        self.assertEqual(merged.melon_song_id.tolist(), self.table.melon_song_id.tolist())
        expected = {row['melon_song_id']: row['mert_embedding'] for row in rows}
        for row in merged.itertuples(index=False):
            np.testing.assert_array_equal(row.mert_embedding,
                                          np.asarray(expected[row.melon_song_id], dtype=np.float32))

    def test_duplicate_and_unknown_mert_ids_are_rejected(self):
        row = self.synthetic_rows()[0]
        duplicated = self.write_cache([row, row], metadata=self.mert_config)
        with self.assertRaises(ValueError):
            music.attach_mert(self.table, duplicated)
        unknown = dict(row, melon_song_id='NOT_A_CHART_SONG')
        outside = self.write_cache([unknown], name='outside.parquet', metadata=self.mert_config)
        with self.assertRaises(ValueError):
            music.attach_mert(self.table, outside)

    def test_missing_metadata_and_invalid_success_vectors_are_rejected(self):
        row = self.synthetic_rows()[0]
        no_metadata = self.write_cache([row])
        with self.assertRaises(ValueError):
            music.attach_mert(self.table, no_metadata)
        cases = {'zero': np.zeros(768), 'wrong_shape': np.ones(767),
                 'nan': np.full(768, np.nan), 'not_normalised': np.ones(768)}
        for label, values in cases.items():
            with self.subTest(label=label):
                bad = self.write_cache([dict(row, mert_embedding=values.tolist())],
                                       name=label+'.parquet', metadata=self.mert_config)
                with self.assertRaises(ValueError):
                    music.attach_mert(self.table, bad)

    def test_unapproved_model_layer_and_extraction_settings_are_rejected(self):
        changes = {
            'model_id': 'SYNTHETIC_UNAPPROVED_MODEL',
            'revision': 'SYNTHETIC_UNAPPROVED_REVISION',
            'sampling_rate': 16000,
            'clip_seconds': 10.0,
            'centre_fractions': [0.1, 0.5, 0.9],
            'embedding_dimension': 128,
            'hidden_layer': 'SYNTHETIC_OTHER_LAYER',
            'pooling': 'SYNTHETIC_OTHER_POOLING',
            'state_dict_compat': 'SYNTHETIC_OTHER_COMPATIBILITY',
        }
        for field, replacement in changes.items():
            with self.subTest(field=field):
                metadata = json.loads(json.dumps(self.mert_config))
                metadata['config'][field] = replacement
                fingerprint = hashlib.sha256(json.dumps(metadata['config'], sort_keys=True).encode()).hexdigest()
                metadata['config_fingerprint'] = fingerprint
                row = dict(self.synthetic_rows()[0], mert_config_fingerprint=fingerprint)
                cache = self.write_cache([row], name=field+'.parquet', metadata=metadata)
                with self.assertRaises(ValueError):
                    music.attach_mert(self.table, cache)

    def test_tampered_config_hash_and_mixed_row_fingerprints_are_rejected(self):
        metadata = json.loads(json.dumps(self.mert_config))
        metadata['config_fingerprint'] = 'SYNTHETIC_INVALID_CONFIG_HASH'
        row = dict(self.synthetic_rows()[0], mert_config_fingerprint=metadata['config_fingerprint'])
        cache = self.write_cache([row], name='wrong_config_hash.parquet', metadata=metadata)
        with self.assertRaises(ValueError):
            music.attach_mert(self.table, cache)
        rows = self.synthetic_rows()[:2]
        rows[1]['mert_config_fingerprint'] = 'SYNTHETIC_OTHER_ROW_CONFIG_HASH'
        mixed = self.write_cache(rows, name='mixed_row_hashes.parquet', metadata=self.mert_config)
        with self.assertRaises(ValueError):
            music.attach_mert(self.table, mixed)
        row_without_hash = self.synthetic_rows()[0]
        row_without_hash.pop('mert_config_fingerprint')
        missing = self.write_cache([row_without_hash], name='missing_row_hash.parquet', metadata=self.mert_config)
        with self.assertRaises(ValueError):
            music.attach_mert(self.table, missing)

    def test_audio_duration_mismatch_flags_without_changing_or_removing_rows(self):
        rows = self.synthetic_rows()
        for row, duration in zip(rows, self.raw.duration_sec):
            row['audio_duration_sec'] = float(duration)
        clean_indices = self.table.index[~self.table.qa_review_flag].tolist()[:3]
        self.assertEqual(len(clean_indices), 3)
        for index, delta in zip(clean_indices, [2.0, 2.001, -2.001]):
            rows[index]['audio_duration_sec'] += delta
        cache = self.write_cache(rows, name='duration_checks.parquet', metadata=self.mert_config)
        merged, _ = music.attach_mert(self.table, cache)
        self.assertFalse(merged.loc[clean_indices[0], 'qa_audio_duration_mismatch'])
        self.assertFalse(merged.loc[clean_indices[0], 'qa_review_flag'])
        for index in clean_indices[1:]:
            self.assertTrue(merged.loc[index, 'qa_audio_duration_mismatch'])
            self.assertTrue(merged.loc[index, 'qa_review_flag'])
        np.testing.assert_allclose(merged.loc[clean_indices, 'mert_duration_delta_sec'], [2.0, 2.001, -2.001])
        self.assertEqual(len(merged), 100)
        pd.testing.assert_frame_equal(merged[self.raw.columns], self.raw)

    def test_failed_and_absent_mert_stays_missing_without_imputation(self):
        rows = self.synthetic_rows()[:2]
        rows[1].update(mert_status='error', mert_embedding=None, mert_error='SYNTHETIC failure')
        cache = self.write_cache(rows, metadata=self.mert_config)
        merged, _ = music.attach_mert(self.table, cache)
        self.assertIsNone(merged.loc[1, 'mert_embedding'])
        self.assertEqual(merged.loc[1, 'mert_status'], 'error')
        self.assertEqual(merged.loc[2, 'mert_status'], 'not_extracted')
        self.assertTrue(pd.isna(merged.loc[2, 'mert_embedding']))
        distances = music.view_distances(merged)
        self.assertTrue(np.isnan(distances['mert'][1:, :]).all())
        neighbors, _ = music.neighbor_summaries(merged, distances)
        self.assertEqual(neighbors.loc[1, 'mert_neighbor_ids'], [])
        self.assertTrue(pd.isna(neighbors.loc[1, 'audio_mert_neighbor_jaccard']))

    def test_neighbors_exclude_self_and_exact_same_artist(self):
        frame = pd.DataFrame({'melon_song_id': ['a', 'b', 'c', 'd'],
                              'artist': ['same', 'same', 'different1', 'different2']})
        distance = np.array([[0, .01, .1, .2], [.01, 0, .2, .3],
                             [.1, .2, 0, .4], [.2, .3, .4, 0]])
        ids, values = music._neighbors(frame, distance, 2, True)
        self.assertEqual(ids[0], ['c', 'd'])
        self.assertEqual(values[0], [.1, .2])
        for i, selected in enumerate(ids):
            self.assertNotIn(frame.loc[i, 'melon_song_id'], selected)
            artists = frame.set_index('melon_song_id').loc[selected, 'artist']
            self.assertTrue((artists != frame.loc[i, 'artist']).all())

    def test_parquet_round_trip_preserves_original_vectors_lists_and_metadata(self):
        rows = self.synthetic_rows()
        rows[2].update(mert_status='error', mert_embedding=None, mert_clip_starts_sec=None,
                       mert_error='SYNTHETIC failure')
        cache = self.write_cache(rows, metadata=self.mert_config)
        merged, config = music.attach_mert(self.table, cache)
        complete, neighbor_config = music.neighbor_summaries(merged, music.view_distances(merged))
        config = {**self.config, **neighbor_config, 'mert': config}
        target = self.work / 'SYNTHETIC_TEST_ONLY_analysis.parquet'
        music.save_analysis(complete, config, target)
        actual = pd.read_parquet(target)
        pd.testing.assert_frame_equal(actual[self.raw.columns], self.raw)
        self.assertEqual(actual.mert_status.tolist(), complete.mert_status.tolist())
        self.assertIsNone(actual.loc[2, 'mert_embedding'])
        for col in ['qa_iqr_columns', 'audio_neighbor_ids', 'audio_neighbor_distances',
                    'stem_neighbor_ids', 'mert_neighbor_ids', 'mert_clip_starts_sec']:
            for before, after in zip(complete[col], actual[col]):
                if isinstance(before, (list, np.ndarray)):
                    np.testing.assert_array_equal(before, after)
                else:
                    self.assertIsNone(after)
        for before, after, status in zip(complete.mert_embedding, actual.mert_embedding, complete.mert_status):
            if status == 'ok':
                np.testing.assert_array_equal(before, after)
        self.assertEqual(music.read_parquet_metadata(target)['mert_config'], self.mert_config)


if __name__ == '__main__':
    unittest.main()
