"""51–100위 곡을 librosa 특징 한 행으로 만든다.

음원 원본은 저장소에 두지 않는다. 아래 폴더에 파일을 두면 읽는다.

    audio/{melon_song_id}.wav
    audio/{melon_song_id}.mp3
    audio/{melon_song_id}.flac

결과는 data/features_librosa_51_100.csv 다.
"""

from __future__ import annotations

import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
CHART = ROOT / "data" / "songs.csv"
AUDIO = ROOT / "audio"
OUT = ROOT / "data" / "features_librosa_51_100.csv"
RANK_START = 51
RANK_END = 100
EXTENSIONS = (".wav", ".mp3", ".flac")
MAX_FRAMES = 400


def chart_slice() -> pd.DataFrame:
    songs = pd.read_csv(CHART)
    songs["rank"] = songs["rank"].astype(int)
    subset = songs[(songs["rank"] >= RANK_START) & (songs["rank"] <= RANK_END)]
    return subset.sort_values("rank").reset_index(drop=True)


def audio_path(melon_song_id: int) -> Path | None:
    for ext in EXTENSIONS:
        path = AUDIO / f"{int(melon_song_id)}{ext}"
        if path.is_file():
            return path
    return None


def _pool(matrix: np.ndarray, limit: int) -> np.ndarray:
    if matrix.shape[1] <= limit:
        return matrix
    edges = np.linspace(0, matrix.shape[1], limit + 1, dtype=int)
    return np.vstack([matrix[:, start:end].mean(axis=1) for start, end in zip(edges[:-1], edges[1:])]).T


def highlight(y: np.ndarray, sr: int) -> tuple[float, float, float]:
    """크로마가 반복되고 에너지가 큰 지점을 하이라이트로 잡는다."""
    hop = 4096
    chroma = _pool(librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop), MAX_FRAMES)
    rms = _pool(librosa.feature.rms(y=y, hop_length=hop), MAX_FRAMES)[0]
    norms = np.linalg.norm(chroma, axis=0, keepdims=True)
    norms[norms == 0] = 1
    unit = chroma / norms
    similarity = unit.T @ unit
    gap = max(1, int(round(2 * sr / hop * chroma.shape[1] / max(librosa.samples_to_frames(len(y), hop_length=hop), 1))))
    similarity = similarity.copy()
    for i in range(len(rms)):
        lo = max(0, i - gap)
        hi = min(len(rms), i + gap + 1)
        similarity[i, lo:hi] = 0
    repeat = similarity.mean(axis=1)
    score = repeat * rms
    center = int(np.argmax(score))
    seconds = librosa.frames_to_time(center, sr=sr, hop_length=hop)
    if chroma.shape[1] < librosa.samples_to_frames(len(y), hop_length=hop):
        seconds *= chroma.shape[1] / max(librosa.samples_to_frames(len(y), hop_length=hop), 1)
        seconds = float(np.clip(seconds, 0, len(y) / sr))
    return float(seconds), float(rms[center]), float(repeat[center])


def extract_track(path: Path) -> dict:
    data, file_sr = sf.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if file_sr != 22050:
        y = librosa.resample(data, orig_sr=file_sr, target_sr=22050)
        sr = 22050
    else:
        y = data
        sr = file_sr
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    tempo_bpm = float(np.atleast_1d(tempo)[0])
    rms = librosa.feature.rms(y=y)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
    start, energy, repeat = highlight(y, sr)
    row = {
        "duration_sec": float(len(y) / sr),
        "tempo_bpm": tempo_bpm,
        "rms_mean": float(rms.mean()),
        "rms_std": float(rms.std()),
        "spectral_centroid_mean": float(centroid.mean()),
        "spectral_bandwidth_mean": float(bandwidth.mean()),
        "zcr_mean": float(zcr.mean()),
        "highlight_start_sec": start,
        "highlight_energy": energy,
        "highlight_repeat": repeat,
    }
    for index, value in enumerate(chroma):
        row[f"chroma_{index}"] = float(value)
    return row


def main() -> int:
    songs = chart_slice()
    if len(songs) != RANK_END - RANK_START + 1:
        print(f"차트에서 {RANK_START}–{RANK_END}위가 {len(songs)}곡이다.", file=sys.stderr)
        return 1
    AUDIO.mkdir(exist_ok=True)
    rows = []
    missing = []
    for song in songs.itertuples(index=False):
        path = audio_path(song.melon_song_id)
        if path is None:
            missing.append(int(song.rank))
            continue
        features = extract_track(path)
        features.update(
            {
                "rank": int(song.rank),
                "title": song.title,
                "artist": song.artist,
                "melon_song_id": int(song.melon_song_id),
                "audio_file": path.name,
            }
        )
        rows.append(features)
        print(f"{int(song.rank):3d}  {path.name}", flush=True)
    frame = pd.DataFrame(rows)
    id_columns = ["rank", "title", "artist", "melon_song_id", "audio_file"]
    if not frame.empty:
        frame = frame[id_columns + [column for column in frame.columns if column not in id_columns]]
    OUT.parent.mkdir(exist_ok=True)
    frame.to_csv(OUT, index=False)
    print(f"저장: {OUT} ({len(frame)}곡)")
    if missing:
        print("음원 없음: " + ", ".join(str(rank) for rank in missing))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
