"""audio/에 없는 1–50위 음원만 YouTube에서 받아 채운다.

팀 Drive 공개 다운로드가 막힌 곡용 임시 경로다.
파일명은 audio/{melon_song_id}.mp3 다. 음원은 저장소에 올리지 않는다.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yt_dlp

ROOT = Path(__file__).resolve().parents[1]
CHART = ROOT / "data" / "songs.csv"
AUDIO = ROOT / "audio"
RANK_END = 50
EXTENSIONS = (".wav", ".mp3", ".flac", ".m4a", ".webm", ".opus")


def already_exists(melon_song_id: int) -> bool:
    for extension in EXTENSIONS:
        if (AUDIO / f"{melon_song_id}{extension}").is_file():
            return True
    return False


def download(rank: int, title: str, artist: str, melon_song_id: int) -> bool:
    query = f"ytsearch1:{title} {artist} official audio"
    output_template = str(AUDIO / f"{melon_song_id}.%(ext)s")
    options = {
        "format": "bestaudio/best",
        "outtmpl": output_template,
        "noplaylist": True,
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
        with yt_dlp.YoutubeDL(options) as downloader:
            downloader.download([query])
        print(f"[{rank:3d}] OK   {title} - {artist}", flush=True)
        return True
    except Exception as exception:
        print(f"[{rank:3d}] FAIL {title} - {artist} ({exception})", file=sys.stderr, flush=True)
        return False


def main() -> int:
    AUDIO.mkdir(exist_ok=True)
    songs = pd.read_csv(CHART)
    songs["rank"] = songs["rank"].astype(int)
    subset = songs[songs["rank"] <= RANK_END].sort_values("rank")
    ok = 0
    fail = 0
    skip = 0
    for song in subset.itertuples(index=False):
        if already_exists(int(song.melon_song_id)):
            skip += 1
            continue
        if download(int(song.rank), song.title, song.artist, int(song.melon_song_id)):
            ok += 1
        else:
            fail += 1
    print(f"받음 {ok}  실패 {fail}  이미 있음 {skip}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
