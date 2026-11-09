"""Validate the merged chart, prepare comparable features, and explore similarity.

Run: python src/preprocess_and_eda.py
Requires: numpy, pandas, scikit-learn, matplotlib.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
OUT = ROOT / 'analysis'
OUT.mkdir(exist_ok=True)

IDENTITY = ['rank', 'title', 'artist', 'melon_song_id', 'audio_file']
BASE = ['tempo_bpm', 'rms_mean', 'rms_std',
        'spectral_centroid_mean', 'spectral_bandwidth_mean', 'zcr_mean']
CHROMA = [f'chroma_{i}' for i in range(12)]
REDUCED = ['tempo_bpm', 'rms_mean', 'rms_std', 'spectral_centroid_mean']

def load_and_validate() -> pd.DataFrame:
    merged = pd.read_csv(DATA / 'features_librosa_1_100_raw.csv', encoding='utf-8-sig')
    halves = pd.concat([pd.read_csv(DATA / f'features_librosa_{part}.csv', encoding='utf-8-sig')
                        for part in ('1_50', '51_100')], ignore_index=True)
    chart = pd.read_csv(DATA / 'songs.csv', encoding='utf-8-sig')
    if merged.shape != (100, 27) or not merged.equals(halves):
        raise ValueError('Merged file differs from the two source halves')
    if merged['rank'].tolist() != list(range(1, 101)) or merged.melon_song_id.duplicated().any():
        raise ValueError('Missing, unordered, or duplicate rank/song ID')
    if merged[IDENTITY[:4]].to_dict('records') != chart[IDENTITY[:4]].to_dict('records'):
        raise ValueError('Chart identities differ from merged features')
    if merged.isna().any().any() or not np.isfinite(merged.select_dtypes('number').to_numpy()).all():
        raise ValueError('Missing or non-finite value')
    if ((merged.duration_sec <= 0) | (merged.highlight_start_sec < 0) |
            (merged.highlight_start_sec > merged.duration_sec)).any():
        raise ValueError('Invalid duration/highlight bounds')
    if not (merged.audio_file == merged.melon_song_id.astype(str) + '.mp3').all():
        raise ValueError('Audio file IDs differ from chart IDs')
    return merged

def iqr_flags(df: pd.DataFrame) -> list[dict]:
    flags = []
    for col in BASE + CHROMA:
        q1, q3 = df[col].quantile([.25, .75])
        span = q3 - q1
        mask = (df[col] < q1 - 1.5 * span) | (df[col] > q3 + 1.5 * span)
        for row in df.loc[mask, ['rank', 'melon_song_id', col]].itertuples(index=False):
            flags.append({'rank': int(row[0]), 'melon_song_id': int(row[1]),
                          'column': col, 'value': float(row[2]),
                          'reason': 'Outside 1.5×IQR; review only, retained'})
    return flags

def cluster_scan(x: np.ndarray) -> list[dict]:
    results = []
    for k in range(2, 7):
        runs = [KMeans(n_clusters=k, random_state=seed, n_init=20).fit_predict(x)
                for seed in range(5)]
        scores = [silhouette_score(x, labels) for labels in runs]
        stability = [adjusted_rand_score(runs[i], runs[j])
                     for i in range(5) for j in range(i + 1, 5)]
        results.append({'k': k, 'mean_silhouette': float(np.mean(scores)),
                        'min_silhouette': float(np.min(scores)),
                        'mean_ARI_across_seeds': float(np.mean(stability))})
    return results

def plot_distributions(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, col in zip(axes.flat, BASE):
        ax.hist(df[col], bins=15, color='#4668a0', edgecolor='white')
        ax.set_title(col)
        ax.set_ylabel('Songs')
    fig.tight_layout()
    fig.savefig(OUT / 'feature_distributions.png', dpi=160)
    plt.close(fig)

def plot_correlation(df: pd.DataFrame) -> None:
    corr = df[BASE].corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap='coolwarm')
    ax.set_xticks(range(len(BASE)), BASE, rotation=50, ha='right')
    ax.set_yticks(range(len(BASE)), BASE)
    for i in range(len(BASE)):
        for j in range(len(BASE)):
            ax.text(j, i, f'{corr.iloc[i,j]:.2f}', ha='center', va='center', fontsize=9)
    fig.colorbar(image, ax=ax, label='Pearson r')
    fig.tight_layout()
    fig.savefig(OUT / 'feature_correlation.png', dpi=160)
    plt.close(fig)

def plot_pca(base: np.ndarray, combined: np.ndarray) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    explained = {}
    for ax, matrix, name in zip(axes, (base, combined), ('base', 'base_plus_chroma')):
        pca = PCA(n_components=2)
        coords = pca.fit_transform(matrix)
        ax.scatter(coords[:, 0], coords[:, 1], s=26, alpha=.75)
        ax.set_title(name.replace('_', ' '))
        ax.set_xlabel('PC1')
        ax.set_ylabel('PC2')
        explained[name] = [float(v) for v in pca.explained_variance_ratio_]
    fig.tight_layout()
    fig.savefig(OUT / 'pca_comparison.png', dpi=160)
    plt.close(fig)
    return explained

def main() -> None:
    df = load_and_validate()
    flags = iqr_flags(df)
    pd.DataFrame(flags, columns=['rank', 'melon_song_id', 'column', 'value', 'reason']).to_csv(
        OUT / 'outlier_review.csv', index=False, encoding='utf-8-sig')
    # All selected distributions are close to symmetric; no log transform or clipping.
    base = StandardScaler().fit_transform(df[BASE])
    chroma = StandardScaler().fit_transform(df[CHROMA])
    # Equal total squared weight for the two feature families.
    combined = np.column_stack((base / np.sqrt(len(BASE)), chroma / np.sqrt(len(CHROMA))))
    prepared = df[IDENTITY].copy()
    for i, col in enumerate(BASE):
        prepared[f'z_{col}'] = base[:, i]
    for i, col in enumerate(CHROMA):
        prepared[f'z_{col}'] = chroma[:, i]
    prepared.to_csv(OUT / 'features_analysis_1_100.csv', index=False, encoding='utf-8-sig')
    plot_distributions(df)
    plot_correlation(df)
    explained = plot_pca(base, combined)
    scan = {'base': cluster_scan(base), 'base_plus_chroma': cluster_scan(combined)}
    reduced = StandardScaler().fit_transform(df[REDUCED])
    scan['reduced_correlated_features'] = cluster_scan(reduced)
    results = {'rows': len(df), 'input_columns': list(df.columns), 'base_features': BASE,
               'chroma_features': CHROMA, 'reduced_features': REDUCED,
               'outlier_flags_retained': len(flags),
               'feature_skew': {k: float(v) for k, v in df[BASE].skew().items()},
               'pca_explained_variance_ratio': explained, 'cluster_scan': scan,
               'scale': 'StandardScaler fitted once to all 100 songs, each family separately',
               'combined_distance': 'base z / sqrt(6), chroma z / sqrt(12)',
               'caution': 'PCA and clustering are exploratory; chart rank was excluded from distance.'}
    (OUT / 'eda_summary.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'rows': len(df), 'flags': len(flags), 'clusters': scan}, ensure_ascii=False))

if __name__ == '__main__':
    main()
