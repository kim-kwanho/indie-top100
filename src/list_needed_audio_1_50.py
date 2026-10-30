"""1–50위 특징 추출에 필요한 로컬 음원 파일 목록을 출력한다."""

from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CHART = ROOT / "data" / "songs.csv"
AUDIO = ROOT / "audio"
RANK_START = 1
RANK_END = 50
EXTENSIONS = (".wav", ".mp3", ".flac")


def audio_path(melon_song_id: int) -> Path | None:
    for extension in EXTENSIONS:
        path = AUDIO / f"{melon_song_id}{extension}"
        if path.is_file():
            return path
    return None


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    songs = pd.read_csv(CHART)
    songs["rank"] = songs["rank"].astype(int)
    subset = (
        songs[(songs["rank"] >= RANK_START) & (songs["rank"] <= RANK_END)]
        .sort_values("rank")
        .reset_index(drop=True)
    )

    print(f"{'rank':>4}  {'melon_song_id':>12}  {'상태':6}  {'파일명':16}  title")
    print("-" * 100)
    missing: list[int] = []

    for row in subset.itertuples(index=False):
        rank = int(row.rank)
        melon_song_id = int(row.melon_song_id)
        path = audio_path(melon_song_id)
        if path is None:
            status = "없음"
            file_name = f"{melon_song_id}.mp3"
            missing.append(rank)
        else:
            status = "있음"
            file_name = path.name
        print(f"{rank:>4}  {melon_song_id:>12}  {status:6}  {file_name:16}  {row.title}")

    print()
    print(f"준비됨: {len(subset) - len(missing)}/{len(subset)}곡")
    if missing:
        print("음원 없음: " + ", ".join(str(rank) for rank in missing))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
