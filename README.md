# Indie Chart, Lower-Ranked Songs That Sound Like the Top 50

Soongsil University · AI Data Analysis and Practice (21501755) · Final Tutorial

Kwanho Kim (20233122) and Jaechan Ju (20231820)

Due December 21, 2026, at 16:00.

We look at the 100 tracks on Melon's September 2026 monthly indie chart. The chart ranks tracks by a [music score](https://faqs2.melon.com/customer/faq/informFaq.htm?faqId=QUES20160825000007) made up of 40% streaming and 60% downloads. Tracks from earlier release years can appear on the chart. Hanroro's “We'll Fall in Love” ranked first, while “Reconcile” from the same album ranked 99th. That gap made us wonder how closely chart position tracks the way a song sounds.

**Can we find songs ranked 51–100 whose audio features are close to the average for songs ranked 1–50?** Fifteen songs met our distance cutoff. We use that cutoff to define the candidate list for this analysis.

[Read the tutorial on GitHub Pages](https://kim-kwanho.github.io/indie-top100/)

The repository contains the [notebook](analysis.ipynb) and its [HTML export](analysis.html). GitHub Pages opens [index.html](index.html).

## Results

We standardize nine features chosen from listening notes. Rank defines the groups, while the audio features determine the distance. A song ranked 51–100 qualifies if its Euclidean distance from the top-50 mean is at most the median distance among the top 50.

| Check | Result | How to read it |
| --- | --- | --- |
| Distance cutoff | 2.513 | Median distance among songs ranked 1–50 |
| Inside the cutoff | 25 top-half songs and 15 bottom-half songs | The 15 bottom-half songs are our candidates |
| Closest bottom-half songs | No. 98 “Together!” (0.983), No. 52 “You'll Live Happily (2022)” (1.047), No. 60 “Wi Ing Wi Ing” (1.182) | The distances vary even within the cutoff |
| K-means, k=2 | Each cluster has 25 songs from each rank band | The two bands overlap in the nine-feature clustering |
| 5,000 permutations | An average of 23.96 bottom-half songs inside the cutoff. A count of 15 or fewer occurred in 4.2% of shuffles | This one-sided, exploratory check shuffles labels song by song |
| Distances to the two means | Nine candidates lie closer to the top-half mean and six lie closer to the bottom-half mean | The two rank bands still overlap |

The permutation result tells us how often a random split produces 15 or fewer candidates. The even cluster split and the distances to both means show how much the bands overlap.

## Notebook walkthrough

```mermaid
flowchart TD
  A[songs.csv] --> M[features_merged_1_100.csv]
  L[Whole-song librosa features] --> M
  D[Demucs source shares] --> M
  M --> C[Check missing values, song IDs, and source shares]
  C --> E[Explore nine listening-based features]
  E --> K[K-means k=2]
  K --> U[UMAP plot]
  U --> N[Euclidean distance to the top-50 mean]
  N --> P[5,000 permutations]
  P --> R[15 candidates and interpretation]
```

1. **Data.** We read the 100 rows and 31 columns in `features_merged_1_100.csv`. We joined the chart, whole-song librosa features, and Demucs source shares on `melon_song_id` because different songs can have the same title.
2. **Data checks.** The table passed checks for missing or non-finite values, duplicate song IDs, and source shares summing to 1. The interquartile-range check flagged 26 values across 21 songs. All 100 songs stayed in the analysis.
3. **Exploratory analysis.** We turned listening notes on highlights from ranks 1–50 into nine features and compared means, box plots, and correlations across rank bands. The feature distributions overlap. “Tell Me You Like Me” illustrates how the nearest songs change with the way we measure similarity. Those lists are stored in `data/songs_analysis.parquet`.
4. **Prediction.** We standardize the nine features across all 100 songs. K-means uses the audio features to form two clusters, and UMAP plots the songs in two dimensions. We then count candidates by distance to the top-50 mean and shuffle rank labels 5,000 times.
5. **Interpretation.** The notebook closes by discussing what the results tell us about the candidates.

## Nine features from listening

We listened to 30-second highlights and chose columns that captured the similarities we heard. An example of a short-excerpt listening study is described in [Novello, McKinney, and Kohlrausch (ISMIR 2006)](https://archives.ismir.net/ismir2006/paper/000148.pdf).

| What we listened for | Column | What it measures |
| --- | --- | --- |
| Which sounds stand out | `vocals`, `drums`, `bass`, `other` | The four shares sum to 1. `other` covers the remaining accompaniment, including guitar |
| Vocal pitch and brightness | `spectral_centroid_mean` | A measure of spectral brightness |
| Repeated phrases | `highlight_repeat` | The highlight is located using chroma self-similarity and energy |
| Changes in level | `rms_std` | How much the signal level varies |
| Speed | `tempo_bpm` | An estimated tempo that can be twice or half the perceived tempo |
| Warmth of the sound | `zcr_mean` | Zero-crossing rate, used here as a rough measure of texture |

We also standardize six whole-song features during exploration so that their scales are comparable (`tempo_bpm`, `rms_mean`, `rms_std`, `spectral_centroid_mean`, `spectral_bandwidth_mean`, `zcr_mean`). Candidate distances use the nine columns above. Musical key is treated as an estimate.

## Running the notebook

Install the dependencies and open the notebook from the repository root. The tutorial uses precomputed audio features.

```bash
pip install -r requirements.txt
```

The feature table is `data/features_merged_1_100.csv`, and the neighbor example reads `data/songs_analysis.parquet`. Read song IDs as strings to preserve leading digits. The saved notebook ran on Python 3.12.

```python
import pandas as pd

songs = pd.read_csv("data/features_merged_1_100.csv", dtype={"melon_song_id": "string"})
songs[["rank", "title", "artist", "tempo_bpm", "vocals"]].head()
```

## Data and files

| Path | Purpose |
| --- | --- |
| `data/songs.csv` | Chart data with `rank`, `title`, `artist`, `album`, and `melon_song_id` |
| `data/features_merged_1_100.csv` | The analysis table with 100 songs and 31 columns |
| `data/features_librosa_1_50.csv`, `data/features_librosa_51_100.csv` | Librosa features for each rank band. The original extraction script was removed |
| `data/features_stem_1_100.csv`, `data/features_stem_1_100_clean.csv` | Demucs source shares and the cleaned table used before merging |
| `data/songs_analysis.parquet` | Combined table with nearest songs from three perspectives, including the “Tell Me You Like Me” example |
| `data/midi_pilot_check.csv` | The three MIDI pilot files each yielded a single Electric Piano track, so we set them aside for the instrument comparison |
| `analysis.ipynb` | Submission notebook |
| `analysis.html`, `index.html` | HTML copies of the notebook. Pages opens `index.html` |
| `src/` | Extraction, merging, and validation code |
| `plan.md` | Project schedule and submission requirements |

We keep the collected CSVs in the repository and show scaled values, distances, and cluster assignments in the notebook outputs.

Use these commands to rebuild the merged table from the existing feature files. To recompute source shares from audio, use `src/extract_stem_proportions.py`.

```bash
python src/merge_and_validate_features.py
python src/validate_stem_features.py
python src/merge_stem_and_librosa.py
```

Recomputing highlights and MERT sequences from audio is a separate step. It requires `requirements-mert.txt` and local `audio/{melon_song_id}.mp3` files. Detection JSON and model caches stay local. The scripts are `src/extract_highlight_context.py`, `src/extract_mert_context.py`, and `src/preprocess_and_eda.py`.

## What belongs in the repository

The repository holds numeric CSVs, the combined Parquet file, code, notebooks, HTML, and documentation. Audio, MIDI files, separated stems, model weights, and extraction caches stay outside Git. The team keeps its audio copies in [Google Drive](https://drive.google.com/drive/folders/1z-rfdb1jnYziGA6kTZAYu-e1DWyJVyDI), and `.gitignore` covers the local `audio/` directory.

A push to `main` deploys the repository root to Pages through `.github/workflows/deploy-pages.yml`.

## Reading the results

- Chart rank reflects popularity. We use it to compare groups.
- UMAP axes have no audio units, so we use the original feature distances to compare songs.
- The permutation test shuffles individual songs. It treats tracks by the same artist as separate observations.
- Values outside the IQR fences are flagged for review and kept in the analysis.
- Highlight selection already uses energy, so the energy of the chosen clip is part of the selection method.
