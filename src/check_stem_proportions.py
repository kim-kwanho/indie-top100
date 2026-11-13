"""51–100위 가운데 3곡을 보컬·드럼·베이스·반주로 나누고 에너지 비중을 확인한다.

음원과 분리된 소리는 저장하지 않는다.
결과는 data/stem_proportion_pilot.csv 다.
비중은 각 줄기의 에너지가 네 줄기 에너지 합에서 차지하는 비율이고, 합은 1이다.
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
OUT = ROOT / "data" / "stem_proportion_pilot.csv"
PILOT_RANKS = (56, 93, 96)
EXTENSIONS = (".wav", ".mp3", ".flac")
STEMS = ("vocals", "drums", "bass", "other")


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


def main() -> int:
    songs = pd.read_csv(CHART)
    songs["rank"] = songs["rank"].astype(int)
    chosen = songs[songs["rank"].isin(PILOT_RANKS)].sort_values("rank")
    if len(chosen) != len(PILOT_RANKS):
        print("파일럿 순위를 차트에서 찾지 못했다.", file=sys.stderr)
        return 1

    separator = Separator(model="htdemucs", shifts=0, split=True, progress=True)
    rows = []
    for song in chosen.itertuples(index=False):
        path = audio_path(song.melon_song_id)
        if path is None:
            print(f"음원 없음: {int(song.rank)}", file=sys.stderr)
            return 1
        print(f"{int(song.rank):3d}  분리 시작  {path.name}", flush=True)
        _, stems = separator.separate_audio_file(path)
        share = proportions(stems)
        row = {
            "rank": int(song.rank),
            "title": song.title,
            "artist": song.artist,
            "melon_song_id": int(song.melon_song_id),
        }
        row.update({name: round(share[name], 4) for name in STEMS})
        rows.append(row)
        text = "  ".join(f"{name} {share[name]:.3f}" for name in STEMS)
        print(f"{int(song.rank):3d}  {text}", flush=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT, index=False)
    print(f"저장: {OUT}")
    spread = frame[list(STEMS)].max() - frame[list(STEMS)].min()
    print("곡 사이 비중 차이: " + "  ".join(f"{name} {spread[name]:.3f}" for name in STEMS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
