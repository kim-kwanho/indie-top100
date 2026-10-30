"""멜론 인디 차트 1–50위 음원을 로컬 audio/ 폴더에 준비한다.

검색어: "{title} {artist} official audio"
파일명: audio/{melon_song_id}.mp3
이미 wav, mp3, flac 파일이 있으면 해당 곡은 건너뛴다.

음원 사용 권한과 각 서비스의 이용약관을 확인한 뒤 실행한다.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yt_dlp


ROOT = Path(__file__).resolve().parents[1]
CHART = ROOT / "data" / "songs.csv"
AUDIO = ROOT / "audio"
RANK_START = 1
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
        print(f"[{rank:3d}] OK   {title} - {artist}")
        return True
    except Exception as exception:
        print(
            f"[{rank:3d}] FAIL {title} - {artist} ({exception})",
            file=sys.stderr,
        )
        return False


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    AUDIO.mkdir(exist_ok=True)
    songs = pd.read_csv(CHART)
    songs["rank"] = songs["rank"].astype(int)
    subset = (
        songs[(songs["rank"] >= RANK_START) & (songs["rank"] <= RANK_END)]
        .sort_values("rank")
        .reset_index(drop=True)
    )

    if len(subset) != RANK_END - RANK_START + 1:
        print(
            f"차트에서 {RANK_START}–{RANK_END}위가 {len(subset)}곡입니다.",
            file=sys.stderr,
        )
        return 1

    failed: list[int] = []
    downloaded = 0
    skipped = 0

    for position, row in enumerate(subset.itertuples(index=False), start=1):
        rank = int(row.rank)
        melon_song_id = int(row.melon_song_id)

        if already_exists(melon_song_id):
            print(f"[{rank:3d}] SKIP {row.title} (파일 있음)")
            skipped += 1
            continue

        print(
            f"[{rank:3d}] ({position}/{len(subset)}) 다운로드 중: "
            f"{row.title} - {row.artist}"
        )
        if download(rank, row.title, row.artist, melon_song_id):
            downloaded += 1
        else:
            failed.append(rank)

    print()
    print(f"새로 다운로드: {downloaded}곡")
    print(f"기존 파일: {skipped}곡")
    print(f"실패: {len(failed)}곡")
    if failed:
        print("실패 순위: " + ", ".join(str(rank) for rank in failed))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
