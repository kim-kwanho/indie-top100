"""Explore chart ranks and audio similarity in the September indie Top 100."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.preprocessing import StandardScaler
from umap import UMAP

from extract_mert_context import context_cosine_distance
from integrated_music import unpack_context_sequence

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SEED = 42
# Provisional proxies for shape, color, and speed. Weights apply after scaling.
FEATURE_WEIGHTS = {
    "rms_std": 1.0,
    "spectral_centroid_mean": 1.0,
    "tempo_bpm": 1.0,
}
FOLLOWUP_FEATURES = ["highlight_position", "highlight_energy", "highlight_repeat"]
RANK_BANDS = ["Top 50", "Ranks 51–100"]
HIGHLIGHT_COLUMNS = {
    "highlight_center_sec_v2": "highlight_position",
    "highlight_rms_v2": "highlight_energy",
    "highlight_repeat_similarity_v2": "highlight_repeat",
}


def load_songs():
    keys = ["rank", "melon_song_id"]
    chart = pd.read_csv(ROOT / "data/songs.csv", dtype={"melon_song_id": str})
    features = pd.read_parquet(ROOT / "data/songs_analysis.parquet", columns=[
        *keys, *FEATURE_WEIGHTS, *HIGHLIGHT_COLUMNS, "audio_duration_sec",
        "highlight_status", "mert_context_status", "mert_context_sequence",
    ])
    features["melon_song_id"] = features["melon_song_id"].astype("string")
    for frame in (chart, features):
        if sorted(frame["rank"].tolist()) != list(range(1, 101)):
            raise ValueError("Expected exactly one row for each rank from 1 to 100.")
        if frame["melon_song_id"].isna().any() or not frame["melon_song_id"].is_unique:
            raise ValueError("Expected one valid, unique Melon song ID per row.")
    songs = chart.merge(
        features,
        on=keys,
        validate="one_to_one",
    ).sort_values("rank").reset_index(drop=True)
    if len(songs) != 100:
        raise ValueError("Chart and feature files disagree on rank or Melon song ID.")

    numeric_fields = list(FEATURE_WEIGHTS)
    songs[numeric_fields] = songs[numeric_fields].apply(pd.to_numeric, errors="raise")
    values = songs[numeric_fields]
    if values.isna().any().any() or values.isin([float("inf"), float("-inf")]).any().any():
        raise ValueError("Analysis features must be finite and complete.")
    songs = songs.rename(columns=HIGHLIGHT_COLUMNS)
    highlight_ok = songs["highlight_status"].eq("ok")
    songs.loc[~highlight_ok, FOLLOWUP_FEATURES] = np.nan
    duration = songs["audio_duration_sec"].where(songs["audio_duration_sec"].gt(0))
    songs["highlight_position"] = songs["highlight_position"] / duration
    songs["rank_band"] = songs["rank"].le(50).map({True: RANK_BANDS[0], False: RANK_BANDS[1]})
    return songs


def save_distributions(songs, output):
    fig, axes = plt.subplots(1, len(FEATURE_WEIGHTS), figsize=(12, 4), layout="constrained")
    for ax, feature in zip(axes, FEATURE_WEIGHTS):
        ax.boxplot([songs.loc[songs["rank_band"].eq(band), feature] for band in RANK_BANDS])
        ax.set_xticks([1, 2], RANK_BANDS)
        ax.set_title(feature.replace("_", " "))
    fig.suptitle("Audio feature distributions by rank group")
    fig.savefig(output / "rank_feature_distributions.png", dpi=160)
    plt.close(fig)


def save_embedding(songs, output, method, filename):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained", sharex=True, sharey=True)
    for ax, column, title in zip(axes, ["cluster", "rank_band"], [method, "Chart rank groups"]):
        for label, points in songs.groupby(column):
            ax.scatter(points["umap_1"], points["umap_2"], alpha=0.8, label=str(label))
        ax.set(title=title, xlabel="UMAP 1", ylabel="UMAP 2")
        ax.legend()
    fig.savefig(output / filename, dpi=160)
    plt.close(fig)


def cluster_counts(songs):
    counts = pd.crosstab(songs["cluster"], songs["rank_band"]).reindex(columns=RANK_BANDS, fill_value=0)
    counts.columns = ["top_50_count", "lower_50_count"]
    counts["song_count"] = counts.sum(axis=1)
    counts["top_50_pct"] = 100 * counts["top_50_count"] / counts["song_count"]
    counts["lower_50_pct"] = 100 * counts["lower_50_count"] / counts["song_count"]
    return counts


def embed(values, metric="euclidean"):
    return UMAP(
        n_neighbors=15, min_dist=0.1, metric=metric, random_state=SEED, n_jobs=1,
        compatibility_layout=True,
    ).fit_transform(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clusters", type=int, default=4, choices=range(2, 11), metavar="2–10")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/umap_main")
    args = parser.parse_args()
    songs = load_songs()
    args.output.mkdir(parents=True, exist_ok=True)
    save_distributions(songs, args.output)

    columns = list(FEATURE_WEIGHTS)
    scaled = StandardScaler().fit_transform(songs[columns])
    weighted = scaled * [weight ** 0.5 for weight in FEATURE_WEIGHTS.values()]
    songs["cluster"] = KMeans(n_clusters=args.clusters, random_state=SEED, n_init=20).fit_predict(weighted)
    songs[["umap_1", "umap_2"]] = embed(weighted)

    summary = cluster_counts(songs).join(songs.groupby("cluster")[columns].median().add_suffix("_median"))
    subgroups = songs.groupby(["cluster", "rank_band"])
    followup = subgroups.size().rename("song_count").to_frame().join(
        subgroups[FOLLOWUP_FEATURES].median()
    )

    songs.drop(columns="mert_context_sequence").to_csv(args.output / "song_clusters.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(args.output / "cluster_summary.csv")
    followup.to_csv(args.output / "within_cluster_medians.csv")
    save_embedding(songs, args.output, "Audio features · K-means", "umap_overview.png")
    print(summary.round(2).to_string())

    context = songs.loc[songs["mert_context_status"].eq("ok")].copy()
    if len(context) <= 15:
        raise ValueError("At least 16 valid MERT contexts are required for this UMAP setup.")
    sequences = np.stack(context["mert_context_sequence"].map(unpack_context_sequence))
    distances = context_cosine_distance(sequences)
    context["cluster"] = AgglomerativeClustering(
        n_clusters=args.clusters, metric="precomputed", linkage="average",
    ).fit_predict(distances)
    context[["umap_1", "umap_2"]] = embed(distances, metric="precomputed")
    context[["rank", "melon_song_id", "title", "artist", "rank_band", "cluster", "umap_1", "umap_2"]].to_csv(
        args.output / "mert_song_clusters.csv", index=False, encoding="utf-8-sig",
    )
    mert_summary = cluster_counts(context)
    mert_summary.to_csv(args.output / "mert_cluster_summary.csv")
    save_embedding(context, args.output, "Highlight MERT · Average linkage", "umap_highlight_mert.png")
    print(f"\nValid MERT sequences: {len(context)}/{len(songs)}")
    print(mert_summary.round(2).to_string())
    print(f"Saved figures and tables to {args.output}")


if __name__ == "__main__":
    main()
