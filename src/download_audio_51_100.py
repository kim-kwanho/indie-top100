"""51–100위 음원을 유튜브에서 검색해 audio/ 폴더에 내려받는다.

검색 쿼리: "{title} {artist} official"
파일명: audio/{melon_song_id}.mp3
이미 파일이 있으면 건너뛴다.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yt_dlp

ROOT = Path(__file__).resolve().parents[1]
CHART = ROOT / "data" / "songs.csv"
AUDIO = ROOT / "audio"
RANK_START = 51
RANK_END = 100
EXTENSIONS = (".wav", ".mp3", ".flac", ".m4a", ".webm", ".opus")


def already_exists(melon_song_id: int) -> bool:
    for ext in EXTENSIONS:
        if (AUDIO / f"{melon_song_id}{ext}").is_file():
            return True
    return False


def download(rank: int, title: str, artist: str, melon_song_id: int) -> bool:
    query = f"ytsearch1:{title} {artist}"
    outtmpl = str(AUDIO / f"{melon_song_id}.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": outtmpl,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
        "quiet": True,
        "no_warnings": True,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([query])
        print(f"[{rank:3d}] OK   {title} - {artist}")
        return True
    except Exception as exc:
        print(f"[{rank:3d}] FAIL {title} - {artist}  ({exc})", file=sys.stderr)
        return False


def main() -> int:
    AUDIO.mkdir(exist_ok=True)
    songs = pd.read_csv(CHART)
    songs["rank"] = songs["rank"].astype(int)
    subset = (
        songs[(songs["rank"] >= RANK_START) & (songs["rank"] <= RANK_END)]
        .sort_values("rank")
        .reset_index(drop=True)
    )

    total = len(subset)
    failed: list[int] = []

    for i, row in enumerate(subset.itertuples(index=False), 1):
        mid = int(row.melon_song_id)
        if already_exists(mid):
            print(f"[{int(row.rank):3d}] SKIP {row.title}  (파일 있음)")
            continue
        print(f"[{int(row.rank):3d}] ({i}/{total}) 다운로드 중... {row.title} - {row.artist}")
        ok = download(int(row.rank), row.title, row.artist, mid)
        if not ok:
            failed.append(int(row.rank))

    print()
    print(f"완료: {total - len(failed)}/{total}곡")
    if failed:
        print("실패 순위: " + ", ".join(str(r) for r in failed))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
