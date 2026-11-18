"""원본 음향·소스·MERT를 한 곡 한 행으로 연결한다. 중간 CSV는 저장하지 않는다."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import RobustScaler, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CORE = ['tempo_bpm', 'rms_mean', 'rms_std', 'spectral_centroid_mean', 'spectral_bandwidth_mean', 'zcr_mean']
STEMS = ['vocals', 'drums', 'bass', 'other']
IDENTITY = ['rank', 'title', 'artist', 'melon_song_id', 'audio_file']
FINAL_NAME = 'songs_analysis.parquet'
INPUTS = ['features_merged_1_100.csv', 'songs.csv', 'features_librosa_1_100.csv', 'features_stem_1_100_clean.csv']


def load_inputs(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """입력 네 표를 ID로 대조하고 원본을 보존한다."""
    raw, chart, librosa, stems = [pd.read_csv(data_dir / n, encoding='utf-8-sig', dtype={'melon_song_id': 'string'}) for n in INPUTS]
    numeric = raw[[c for c in raw if c not in IDENTITY]].apply(pd.to_numeric, errors='raise')
    chroma = [f'chroma_{i}' for i in range(12)]
    checks = {
        '100곡·31열': raw.shape == (100, 31),
        '순위 1~100 한 번씩': sorted(raw['rank'].tolist()) == list(range(1, 101)),
        '곡 ID 누락·중복 없음': raw.melon_song_id.notna().all() and raw.melon_song_id.is_unique,
        '원본 결측 없음': not raw.isna().any().any(),
        '유한한 수치': np.isfinite(numeric.to_numpy()).all(),
        '길이·템포 양수': (numeric[['duration_sec', 'tempo_bpm']] > 0).all().all(),
        '하이라이트 곡 범위 안': ((numeric.highlight_start_sec >= 0) & (numeric.highlight_start_sec <= numeric.duration_sec)).all(),
        '하이라이트 유사도 0~1': numeric.highlight_repeat.between(0, 1).all(),
        '크로마 0~1': numeric[chroma].ge(0).all().all() and numeric[chroma].le(1).all().all(),
        '소스 비중 0~1': numeric[STEMS].ge(0).all().all() and numeric[STEMS].le(1).all().all(),
        '소스 비중 합 1': np.allclose(numeric[STEMS].sum(axis=1), 1, atol=1e-6),
    }
    if not all(checks.values()):
        raise ValueError('입력 검사 실패: ' + ', '.join(k for k, v in checks.items() if not v))
    indexed = raw.set_index('melon_song_id')
    for name, other in [('차트', chart), ('librosa', librosa), ('stem', stems)]:
        if len(other) != 100 or other.melon_song_id.isna().any() or not other.melon_song_id.is_unique:
            raise ValueError(f'{name}: 곡 ID 누락·중복 또는 행 수 오류')
        other = other.set_index('melon_song_id')
        if set(indexed.index) != set(other.index):
            raise ValueError(f'{name}: 곡 ID 집합 불일치')
        for col in other.columns.intersection(indexed.columns):
            a, b = indexed.loc[other.index, col], other[col]
            equal = np.allclose(a, b, rtol=1e-10, atol=1e-12) if pd.api.types.is_numeric_dtype(b) else a.equals(b)
            if not equal:
                raise ValueError(f'{name}: {col} 불일치')
        checks[f'{name} ID·공통 열 일치'] = True
    return raw.sort_values('rank').reset_index(drop=True), pd.Series(checks, name='통과').to_frame()


def outlier_review(raw: pd.DataFrame) -> pd.DataFrame:
    """26개 수치 열의 IQR 후보. 오류 판정이나 삭제 명령이 아니다."""
    records = []
    for col in [c for c in raw if c not in IDENTITY]:
        q1, q3 = raw[col].quantile([.25, .75])
        lower, upper = q1 - 1.5 * (q3-q1), q3 + 1.5 * (q3-q1)
        for row in raw.loc[(raw[col] < lower) | (raw[col] > upper)].itertuples(index=False):
            records.append({'rank': row.rank, 'melon_song_id': row.melon_song_id, 'title': row.title,
                            'column': col, 'value': getattr(row, col), 'lower': lower, 'upper': upper})
    return pd.DataFrame(records, columns=['rank', 'melon_song_id', 'title', 'column', 'value', 'lower', 'upper'])


def prepare_table(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """원본31열에 음향Z6·소스제곱근4·PCA3·검토표시를 추가한다."""
    result = raw.copy(deep=True)
    if not (raw[CORE].std(ddof=0) > 0).all():
        raise ValueError('상수 음향 특징이 있습니다.')
    scaler = StandardScaler()
    z = scaler.fit_transform(raw[CORE])
    for col, values in zip(CORE, z.T):
        result['audio_z_' + col] = values
    for col in STEMS:
        result['stem_sqrt_' + col] = np.sqrt(raw[col])
    pca = PCA(n_components=3, svd_solver='full').fit(z)
    for j, values in enumerate(pca.transform(z).T, start=1):
        result[f'pc{j}'] = values
    flagged = outlier_review(raw).groupby('melon_song_id')['column'].agg(list).to_dict()
    result['qa_iqr_columns'] = [flagged.get(mid, []) for mid in result.melon_song_id]
    result['qa_review_flag'] = result.qa_iqr_columns.map(len).gt(0)
    config = {'audio_features': CORE, 'stem_features': STEMS, 'scaler': 'StandardScaler',
              'scaler_mean': scaler.mean_.tolist(), 'scaler_scale': scaler.scale_.tolist(), 'scaler_ddof': 0,
              'pca_explained_variance_ratio': pca.explained_variance_ratio_.tolist(),
              'pca_components': pca.components_.tolist(), 'pca_distance_input': 'all six standardized features',
              'stem_distance': 'Hellinger: norm(sqrt(p)-sqrt(q))/sqrt(2)', 'raw_columns': raw.columns.tolist()}
    return result, config


def read_parquet_metadata(path: Path) -> dict:
    import pyarrow.parquet as pq
    metadata = pq.read_schema(path).metadata or {}
    return {k.decode(): json.loads(metadata[k].decode('utf-8')) for k in
            [b'analysis_config', b'mert_config'] if k in metadata}


def attach_mert(table: pd.DataFrame, cache_path: Path) -> tuple[pd.DataFrame, dict]:
    """로컬 캐시 또는 배포된 통합 파일에서 음악 벡터만 ID로 연결한다."""
    cache = pd.read_parquet(cache_path)
    if not {'melon_song_id', 'mert_embedding', 'mert_status'}.issubset(cache):
        raise ValueError('MERT 입력에 ID·벡터·상태가 필요합니다.')
    cache['melon_song_id'] = cache.melon_song_id.astype('string')
    if cache.melon_song_id.isna().any() or not cache.melon_song_id.is_unique:
        raise ValueError('MERT 곡 ID 누락·중복')
    if set(cache.melon_song_id) - set(table.melon_song_id):
        raise ValueError('MERT 입력에 차트 밖 곡이 있습니다.')
    metadata = read_parquet_metadata(cache_path)
    config = metadata.get('mert_config', metadata.get('analysis_config', {}).get('mert', {}))
    if not config:
        raise ValueError('MERT 모델·추출 설정 메타데이터가 없습니다.')
    settings = config.get('config', {})
    expected = {'model_id': 'm-a-p/MERT-v1-95M',
                'revision': '12af15fef9d0ac838c3f475bfbbf26d2060dd4f5',
                'sampling_rate': 24000, 'clip_seconds': 5.0, 'embedding_dimension': 768,
                'centre_fractions': [0.15, 0.30, 0.50, 0.70, 0.85],
                'hidden_layer': 'last_hidden_state',
                'pooling': 'frame_mean_then_clip_l2_then_mean_then_l2',
                'state_dict_compat': 'legacy_weight_norm_names_strict_v1'}
    if any(settings.get(k) != v for k, v in expected.items()):
        raise ValueError('MERT 모델·추출 설정이 승인한 기준과 다릅니다.')
    fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True).encode('utf-8')).hexdigest()
    if config.get('config_fingerprint') != fingerprint:
        raise ValueError('MERT 설정 해시가 일치하지 않습니다.')
    if 'mert_config_fingerprint' not in cache or not cache.mert_config_fingerprint.eq(fingerprint).all():
        raise ValueError('MERT 행마다 추출 설정이 일치해야 합니다.')
    keep = ['melon_song_id'] + [c for c in cache if (c.startswith('mert_') and 'neighbor' not in c)
                               or c in ['audio_sha256', 'audio_duration_sec']]
    result = table.merge(cache[keep], on='melon_song_id', how='left', validate='one_to_one', sort=False)
    result['mert_status'] = result.mert_status.fillna('not_extracted')
    if 'audio_duration_sec' in result:
        result['mert_duration_delta_sec'] = result.audio_duration_sec - result.duration_sec
        result['qa_audio_duration_mismatch'] = result.mert_duration_delta_sec.abs().gt(2.0)
        result['qa_review_flag'] |= result.qa_audio_duration_mismatch
    for i in result.index[result.mert_status.eq('ok')]:
        vector = np.asarray(result.at[i, 'mert_embedding'], dtype=np.float32)
        if vector.shape != (768,) or not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector), 1, atol=1e-4):
            raise ValueError(f'MERT 벡터 검증 실패: {result.at[i, "melon_song_id"]}')
        result.at[i, 'mert_embedding'] = vector
    return result, config


def view_distances(table: pd.DataFrame) -> dict[str, np.ndarray]:
    """PCA좌표와 순위를 빼고 각 표현의 원래 공간에서 거리를 계산한다."""
    audio = table[['audio_z_' + c for c in CORE]].to_numpy()
    stem = table[['stem_sqrt_' + c for c in STEMS]].to_numpy()
    result = {'audio': pairwise_distances(audio), 'stem': pairwise_distances(stem) / np.sqrt(2)}
    good = np.flatnonzero(table.mert_status.eq('ok').to_numpy())
    mert = np.full((len(table), len(table)), np.nan)
    if len(good):
        vectors = np.stack(table.iloc[good].mert_embedding)
        mert[np.ix_(good, good)] = np.clip(pairwise_distances(vectors, metric='cosine'), 0, 2)
    result['mert'] = mert
    for distance in result.values():
        indices = np.flatnonzero(np.isfinite(np.diag(distance)))
        distance[indices, indices] = 0
        if not np.allclose(distance, distance.T, equal_nan=True):
            raise ValueError('거리 행렬이 대칭이 아닙니다.')
    return result


def _neighbors(table, distance, k, exclude_artist):
    ids, values = [], []
    artists = table.artist.to_numpy()
    for i in range(len(table)):
        allowed = np.isfinite(distance[i])
        allowed[i] = False
        if exclude_artist:
            allowed &= artists != artists[i]
        candidates = np.flatnonzero(allowed)
        selected = candidates[np.argsort(distance[i, candidates], kind='stable')[:k]]
        ids.append(table.iloc[selected].melon_song_id.tolist())
        values.append(distance[i, selected].astype(float).tolist())
    return ids, values


def neighbor_summaries(table: pd.DataFrame, distances: dict, k: int = 5) -> tuple[pd.DataFrame, dict]:
    """동일가수를 제외한 이웃과 스케일링 변화의 영향을 같은 행에 기록한다."""
    result = table.copy()
    for name, distance in distances.items():
        ids, values = _neighbors(result, distance, k, True)
        result[name + '_neighbor_ids'] = ids
        result[name + '_neighbor_distances'] = values
    robust_ids, _ = _neighbors(result, pairwise_distances(RobustScaler().fit_transform(result[CORE])), k, True)
    def jaccard(left, right):
        a, b = set(left), set(right)
        return len(a & b) / len(a | b) if a and b else np.nan
    result['audio_scaling_neighbor_jaccard'] = [jaccard(a, b) for a, b in zip(result.audio_neighbor_ids, robust_ids)]
    result['audio_mert_neighbor_jaccard'] = [jaccard(a, b) for a, b in zip(result.audio_neighbor_ids, result.mert_neighbor_ids)]
    return result, {'neighbor_k': k, 'exclude_same_artist': True,
                    'artist_rule': 'exact artist string; collaborations not split',
                    'stability': 'Jaccard of StandardScaler and RobustScaler audio neighbors',
                    'cross_view_agreement': 'Jaccard of audio and MERT neighbors; not independent evidence',
                    'mert_distance': 'cosine distance, 0..2', 'fused_distance': None}


def save_analysis(table: pd.DataFrame, config: dict, destination: Path) -> None:
    """단일 Parquet를 저장하고 원본·벡터·ID의 왕복 일치를 확인한다."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    destination.parent.mkdir(parents=True, exist_ok=True)
    arrow = pa.Table.from_pandas(table, preserve_index=False)
    metadata = dict(arrow.schema.metadata or {})
    for key, value in [('analysis_config', config), ('mert_config', config['mert'])]:
        metadata[key.encode()] = json.dumps(value, ensure_ascii=False).encode('utf-8')
    temp = destination.with_suffix('.tmp')
    pq.write_table(arrow.replace_schema_metadata(metadata), temp, compression='zstd')
    restored = pd.read_parquet(temp)
    if len(restored) != 100 or restored.melon_song_id.tolist() != table.melon_song_id.tolist():
        raise ValueError('저장 후 곡 수·ID 검증 실패')
    for col in table:
        a, b = table[col], restored[col]
        if pd.api.types.is_numeric_dtype(a):
            if not np.allclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float), equal_nan=True):
                raise ValueError('저장 후 수치 불일치: ' + col)
        elif col == 'mert_embedding':
            for x, y, ok in zip(a, b, table.mert_status.eq('ok')):
                if ok and not np.array_equal(np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32)):
                    raise ValueError('저장 후 MERT 벡터 불일치')
        elif col in IDENTITY and a.astype('string').tolist() != b.astype('string').tolist():
            raise ValueError('저장 후 식별 정보 불일치: ' + col)
        elif col.endswith(('_ids', '_distances', '_columns', '_sec')):
            for x, y in zip(a, b):
                if isinstance(x, (list, np.ndarray)) and list(x) != list(y):
                    raise ValueError('저장 후 배열 불일치: ' + col)
    temp.replace(destination)


def run(data_dir: Path, mert_cache: Path):
    raw, _ = load_inputs(data_dir)
    result, config = prepare_table(raw)
    result, mert_config = attach_mert(result, mert_cache)
    distances = view_distances(result)
    result, neighbor_config = neighbor_summaries(result, distances)
    config.update(neighbor_config)
    config['mert'] = mert_config
    config['source_sha256'] = {name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest() for name in INPUTS}
    config['versions'] = {n: importlib.metadata.version(n) for n in ['numpy', 'pandas', 'scikit-learn', 'pyarrow']}
    save_analysis(result, config, data_dir / FINAL_NAME)
    return result, distances, config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--mert-cache', type=Path, default=None)
    args = parser.parse_args()
    cache = args.mert_cache or args.data_dir / FINAL_NAME
    if not cache.is_file():
        parser.error('MERT 캐시 또는 배포된 songs_analysis.parquet가 필요합니다. README를 확인하세요.')
    frame, _, _ = run(args.data_dir, cache)
    print(f'{FINAL_NAME}: {frame.shape}, MERT 상태 {frame.mert_status.value_counts().to_dict()}')


if __name__ == '__main__':
    main()
