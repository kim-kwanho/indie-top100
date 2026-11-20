"""원본 음향·소스·MERT를 한 곡 한 행으로 연결한다. 중간 CSV는 저장하지 않는다."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import RobustScaler, StandardScaler
from highlight_context import HighlightConfig
from extract_mert_features import MODEL_ID, MODEL_REVISION, REVIEWED_CODE_SHA256
from extract_mert_context import (context_extraction_config, context_cosine_distance,
                                  validate_context_positions, validate_context_sequence,
                                  stage_change_summary)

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
            [b'analysis_config', b'mert_context_config', b'mert_config'] if k in metadata}


def unpack_context_sequence(value) -> np.ndarray:
    """Arrow의 1차원 object 배열도 순서 있는 6×768 배열로 복원한다."""
    try:
        if hasattr(value, 'as_py'):
            value = value.as_py()
        if value is None or len(value) != 6:
            raise ValueError('구간은 정확히 여섯 개여야 합니다.')
        array = np.stack([np.asarray(row, dtype=np.float32) for row in value])
        return validate_context_sequence(array)
    except (TypeError, ValueError) as error:
        raise ValueError('MERT Sequence는 순서가 있는 유한한 단위벡터 6×768이어야 합니다.') from error


def _context_metadata(metadata: dict) -> dict:
    """승인된 하이라이트·MERT 설정과 엄격한 모델 로딩 기록을 검사한다."""
    config = metadata.get('mert_context_config', metadata.get('mert_config',
                          metadata.get('analysis_config', {}).get('mert', {})))
    if not isinstance(config, dict) or not config:
        raise ValueError('MERT context 모델·추출 설정 메타데이터가 없습니다.')
    settings = config.get('config', {})
    approved = HighlightConfig()
    expected = context_extraction_config({'highlight_config': asdict(approved),
                                         'highlight_config_fingerprint': approved.fingerprint()})
    if settings != expected:
        raise ValueError('하이라이트 또는 MERT context 설정이 승인한 기준과 다릅니다.')
    fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True).encode('utf-8')).hexdigest()
    if config.get('config_fingerprint') != fingerprint:
        raise ValueError('MERT context 설정 해시가 일치하지 않습니다.')
    model = config.get('model', {})
    if not isinstance(model, dict):
        raise ValueError('MERT 모델 로딩 메타데이터가 없습니다.')
    loading = model.get('state_dict_loading', {})
    if not isinstance(loading, dict):
        raise ValueError('MERT 모델 로딩 기록이 없습니다.')
    if (model.get('model_id') != MODEL_ID or model.get('revision') != MODEL_REVISION
            or model.get('reviewed_code_sha256') != REVIEWED_CODE_SHA256
            or not isinstance(model.get('weights_sha256'), str)
            or len(model['weights_sha256']) != 64
            or any(c not in '0123456789abcdef' for c in model['weights_sha256'])
            or loading.get('strict') is not True or loading.get('tensor_count') != 211
            or loading.get('missing_keys') != [] or loading.get('unexpected_keys') != []
            or loading.get('all_loaded_tensors_exactly_equal') is not True):
        raise ValueError('고정 MERT 체크포인트의 엄격한 로딩 기록이 필요합니다.')
    return config


def attach_mert(table: pd.DataFrame, cache_path: Path) -> tuple[pd.DataFrame, dict]:
    """자동 하이라이트의 순서 있는 여섯 구간만 곡 ID로 연결한다."""
    cache = pd.read_parquet(cache_path)
    required = {'melon_song_id', 'mert_context_sequence', 'mert_context_status',
                'mert_context_config_fingerprint', 'mert_context_highlight_config_fingerprint'}
    if not required.issubset(cache):
        raise ValueError('MERT context 입력에 ID·Sequence·상태·설정 해시가 필요합니다.')
    cache['melon_song_id'] = cache.melon_song_id.astype('string')
    if cache.melon_song_id.isna().any() or not cache.melon_song_id.is_unique:
        raise ValueError('MERT 곡 ID 누락·중복')
    if set(cache.melon_song_id) - set(table.melon_song_id):
        raise ValueError('MERT 입력에 차트 밖 곡이 있습니다.')
    config = _context_metadata(read_parquet_metadata(cache_path))
    fingerprint = config['config_fingerprint']
    detector_hash = config['config']['highlight_config_fingerprint']
    if (not cache.mert_context_config_fingerprint.eq(fingerprint).all()
            or not cache.mert_context_highlight_config_fingerprint.eq(detector_hash).all()):
        raise ValueError('MERT context 행마다 추출·하이라이트 설정이 일치해야 합니다.')
    if cache.mert_context_status.isna().any():
        raise ValueError('MERT context 추출 상태가 비어 있습니다.')
    # The raw extraction cache may include settings and full model metadata in
    # each row. These belong in the one-file metadata, not repeated DF columns.
    allowed = ['highlight_status', 'highlight_center_sec_v2', 'highlight_start_sec_v2',
               'highlight_end_sec_v2', 'highlight_repeat_similarity_v2', 'highlight_rms_v2',
               'highlight_score_v2', 'highlight_matched_center_sec_v2', 'highlight_qa_flags',
               'highlight_review_required', 'mert_context_status', 'mert_context_error',
               'mert_context_sequence', 'mert_context_clip_starts_sec', 'mert_context_clip_rms',
               'mert_context_config_fingerprint', 'mert_context_highlight_config_fingerprint',
               'mert_context_source_sr', 'audio_sha256', 'audio_duration_sec']
    for index in cache.index:
        row = cache.loc[index]
        if row.mert_context_status != 'ok':
            if not _nested_equal(row.mert_context_sequence, None):
                raise ValueError('실패한 MERT context 행에는 부분 Sequence를 남길 수 없습니다.')
            continue
        needed = ['highlight_status', 'highlight_center_sec_v2', 'highlight_start_sec_v2',
                  'highlight_end_sec_v2', 'mert_context_clip_starts_sec', 'mert_context_clip_rms',
                  'mert_context_source_sr', 'audio_duration_sec', 'audio_sha256']
        if any(name not in cache for name in needed) or row.get('highlight_status') != 'ok':
            raise ValueError('성공한 Sequence에 하이라이트·시각·음원 근거가 필요합니다.')
        source_rate = float(row.mert_context_source_sr)
        if not np.isfinite(source_rate) or source_rate <= 0 or source_rate != int(source_rate):
            raise ValueError('MERT context 원본 샘플레이트가 잘못되었습니다.')
        centre = float(row.highlight_center_sec_v2)
        requested = centre - 15 + np.arange(6) * 5.0
        timing = {'highlight_status': row.highlight_status,
                  'highlight_center_sec_v2': centre, 'context_clip_starts_sec': requested.tolist()}
        _, actual = validate_context_positions(timing, float(row.audio_duration_sec), int(source_rate))
        starts = np.asarray(row.mert_context_clip_starts_sec, dtype=float)
        if starts.shape != (6,) or not np.allclose(starts, actual, rtol=0, atol=1e-10):
            raise ValueError('MERT context 실제 구간 시각이 선택한 하이라이트와 다릅니다.')
        for name in ['context_clip_starts_sec', 'mert_context_requested_clip_starts_sec']:
            if name in cache and not _nested_equal(row[name], None):
                original = np.asarray(row[name], dtype=float)
                if original.shape != (6,) or not np.allclose(original, requested, rtol=0, atol=1e-8):
                    raise ValueError('MERT context 요청 시각이 선택한 하이라이트와 다릅니다.')
        if ('mert_context_anchor_sec' in cache
                and not np.isclose(float(row.mert_context_anchor_sec), centre, rtol=0, atol=1e-10)):
            raise ValueError('MERT context와 하이라이트 중심 시각이 다릅니다.')
        if not np.allclose([row.highlight_start_sec_v2, row.highlight_end_sec_v2],
                           [centre - 5, centre + 5], rtol=0, atol=1e-10):
            raise ValueError('하이라이트 시작·끝은 중심 전후 5초여야 합니다.')
        audio_hash = row.audio_sha256
        if (not isinstance(audio_hash, str) or len(audio_hash) != 64
                or any(c not in '0123456789abcdef' for c in audio_hash)):
            raise ValueError('성공한 Sequence에 음원 SHA256이 필요합니다.')
        if ('detector_audio_sha256' in cache and not _nested_equal(row.detector_audio_sha256, None)
                and row.detector_audio_sha256 != audio_hash):
            raise ValueError('하이라이트와 MERT가 서로 다른 음원을 사용했습니다.')
        rms = np.asarray(row.mert_context_clip_rms, dtype=float)
        if rms.shape != (6,) or not np.isfinite(rms).all() or (rms < 0).any():
            raise ValueError('MERT context RMS는 유한한 음수 아닌 값 여섯 개여야 합니다.')
        unpack_context_sequence(row.mert_context_sequence)
    if 'diagnostics' in cache and 'highlight_diagnostics' not in cache:
        cache = cache.rename(columns={'diagnostics': 'highlight_diagnostics'})
    allowed.append('highlight_diagnostics')
    keep = ['melon_song_id'] + [c for c in allowed if c in cache]
    overlap = set(keep[1:]) & set(table)
    if overlap:
        raise ValueError('원본 준비표에 이미 context 파생 열이 있습니다: ' + ', '.join(sorted(overlap)))
    result = table.merge(cache[keep], on='melon_song_id', how='left', validate='one_to_one', sort=False)
    result['mert_context_status'] = result.mert_context_status.fillna('not_extracted')
    for name, default in [('highlight_status', 'not_extracted'), ('mert_context_error', '')]:
        if name not in result:
            result[name] = default
        else:
            result[name] = result[name].fillna(default)
    result['mert_before_highlight_distance'] = np.nan
    result['mert_highlight_after_distance'] = np.nan
    if 'audio_duration_sec' in result:
        result['mert_duration_delta_sec'] = result.audio_duration_sec - result.duration_sec
        result['qa_audio_duration_mismatch'] = result.mert_duration_delta_sec.abs().gt(2.0)
        result['qa_review_flag'] |= result.qa_audio_duration_mismatch
    if 'highlight_review_required' in result:
        result['highlight_review_required'] = result.highlight_review_required.fillna(False).astype(bool)
        result['qa_review_flag'] |= result.highlight_review_required
    for i in result.index[result.mert_context_status.eq('ok')]:
        sequence = unpack_context_sequence(result.at[i, 'mert_context_sequence'])
        result.at[i, 'mert_context_sequence'] = sequence
        summary = stage_change_summary(sequence)
        result.at[i, 'mert_before_highlight_distance'] = summary['before_highlight_cosine_distance']
        result.at[i, 'mert_highlight_after_distance'] = summary['highlight_after_cosine_distance']
    return result, config


def view_distances(table: pd.DataFrame) -> dict[str, np.ndarray]:
    """PCA좌표와 순위를 빼고 각 표현의 원래 공간에서 거리를 계산한다."""
    audio = table[['audio_z_' + c for c in CORE]].to_numpy()
    stem = table[['stem_sqrt_' + c for c in STEMS]].to_numpy()
    result = {'audio': pairwise_distances(audio), 'stem': pairwise_distances(stem) / np.sqrt(2)}
    good = np.flatnonzero(table.mert_context_status.eq('ok').to_numpy())
    mert = np.full((len(table), len(table)), np.nan)
    if len(good):
        sequences = np.stack([unpack_context_sequence(value)
                              for value in table.iloc[good].mert_context_sequence])
        mert[np.ix_(good, good)] = context_cosine_distance(sequences)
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
                    'mert_distance': 'mean six matching-position cosine distances of highlight context, 0..2',
                    'fused_distance': None}


def _storage_value(value):
    """Nested NumPy arrays become Arrow-compatible lists without flattening."""
    if isinstance(value, np.ndarray):
        return [_storage_value(x) for x in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_storage_value(x) for x in value]
    if isinstance(value, dict):
        return {key: _storage_value(x) for key, x in value.items()}
    if isinstance(value, np.generic):
        return value.item()
    return value


def _nested_equal(left, right) -> bool:
    """Compare restored arrays/structs, allowing Arrow's missing→null struct keys."""
    def missing(value):
        return value is None or value is pd.NA or (isinstance(value, (float, np.floating)) and np.isnan(value))
    if missing(left) or missing(right):
        return missing(left) and missing(right)
    if isinstance(left, dict) or isinstance(right, dict):
        if not isinstance(left, dict) or not isinstance(right, dict):
            return False
        return all(_nested_equal(left.get(key), right.get(key)) for key in set(left) | set(right))
    sequences = (list, tuple, np.ndarray)
    if isinstance(left, sequences) or isinstance(right, sequences):
        if not isinstance(left, sequences) or not isinstance(right, sequences):
            return False
        return len(left) == len(right) and all(_nested_equal(a, b) for a, b in zip(left, right))
    return bool(left == right)


def save_analysis(table: pd.DataFrame, config: dict, destination: Path) -> None:
    """단일 Parquet를 저장하고 원본·벡터·ID의 왕복 일치를 확인한다."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    destination.parent.mkdir(parents=True, exist_ok=True)
    storage = table.copy(deep=False)
    for col in table:
        if pd.api.types.is_object_dtype(table[col].dtype):
            storage[col] = table[col].map(_storage_value)
    arrow = pa.Table.from_pandas(storage, preserve_index=False)
    metadata = dict(arrow.schema.metadata or {})
    for key, value in [('analysis_config', config), ('mert_context_config', config['mert'])]:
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
        elif col in IDENTITY and a.astype('string').tolist() != b.astype('string').tolist():
            raise ValueError('저장 후 식별 정보 불일치: ' + col)
        else:
            for x, y in zip(a, b):
                if not _nested_equal(x, y):
                    raise ValueError('저장 후 값·배열·진단 정보 불일치: ' + col)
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
    print(f'{FINAL_NAME}: {frame.shape}, MERT context 상태 {frame.mert_context_status.value_counts().to_dict()}')


if __name__ == '__main__':
    main()
