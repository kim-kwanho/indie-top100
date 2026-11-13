"""1–100위 음원을 보컬·드럼·베이스·반주로 나눠 에너지 비중을 만든다.

음원과 분리된 소리는 저장소에 두지 않는다.
결과는 data/features_stem_1_100.csv 다. 곡 하나당 한 행이다.
비중은 각 줄기의 에너지가 네 줄기 에너지 합에서 차지하는 비율이고, 합은 1이다.
이미 같은 melon_song_id 행이 있으면 건너뛴다.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import torch
from demucs.api import Separator

ROOT = Path(__file__).resolve().parents[1]
CHART = ROOT / "data" / "songs.csv"
AUDIO = ROOT / "audio"
OUT = ROOT / "data" / "features_stem_1_100.csv"
EXTENSIONS = (".wav", ".mp3", ".flac")
STEMS = ("vocals", "drums", "bass", "other")
ID_COLUMNS = ["rank", "title", "artist", "melon_song_id"]


def audio_path(melon_song_id: int) -> Path | None:
    for ext in EXTENSIONS:
        path = AUDIO / f"{int(melon_song_id)}{ext}"
        if path.is_file():
            return path
    return None


def proportions(stems: dict[str, torch.Tensor]) -> dict[str, float]:
    energy = {name: float(stems[name].pow(2).mean()) for name in STEMS}
    total = sum(energy.values())
    if total <= 0:
        return {name: 0.0 for name in STEMS}
    return {name: energy[name] / total for name in STEMS}


def load_done() -> set[int]:
    if not OUT.is_file():
        return set()
    frame = pd.read_csv(OUT)
    if "melon_song_id" not in frame.columns:
        return set()
    return set(frame["melon_song_id"].astype(int))


def append_row(row: dict) -> None:
    frame = pd.DataFrame([row])
    write_header = not OUT.is_file()
    frame.to_csv(OUT, mode="a", header=write_header, index=False)


def main() -> int:
    songs = pd.read_csv(CHART).sort_values("rank").reset_index(drop=True)
    songs["rank"] = songs["rank"].astype(int)
    done = load_done()
    missing_audio = []
    todo = []
    for song in songs.itertuples(index=False):
        song_id = int(song.melon_song_id)
        if song_id in done:
            continue
        path = audio_path(song_id)
        if path is None:
            missing_audio.append(int(song.rank))
            continue
        todo.append((song, path))

    print(f"이미 완료: {len(done)}곡  남은 작업: {len(todo)}곡  음원 없음: {len(missing_audio)}곡", flush=True)
    if missing_audio:
        print("음원 없음: " + ", ".join(str(rank) for rank in missing_audio), flush=True)
    if not todo:
        print(f"저장: {OUT}")
        return 0

    separator = Separator(model="htdemucs", shifts=0, split=True, progress=True)
    for song, path in todo:
        print(f"{int(song.rank):3d}  분리 시작  {path.name}", flush=True)
        _, stems = separator.separate_audio_file(path)
        share = proportions(stems)
        row = {
            "rank": int(song.rank),
            "title": song.title,
            "artist": song.artist,
            "melon_song_id": int(song.melon_song_id),
        }
        row.update({name: round(share[name], 6) for name in STEMS})
        append_row(row)
        text = "  ".join(f"{name} {share[name]:.3f}" for name in STEMS)
        print(f"{int(song.rank):3d}  {text}", flush=True)

    final = pd.read_csv(OUT).sort_values("rank")
    final = final[ID_COLUMNS + list(STEMS)]
    final.to_csv(OUT, index=False)
    print(f"저장: {OUT} ({len(final)}곡)")
    if missing_audio:
        print("음원 없음: " + ", ".join(str(rank) for rank in missing_audio))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
