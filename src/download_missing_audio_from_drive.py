"""차트에 있는데 audio/에 없는 음원을 팀 Drive 폴더에서 받는다.

폴더: https://drive.google.com/drive/folders/1z-rfdb1jnYziGA6kTZAYu-e1DWyJVyDI
파일명은 {melon_song_id}.mp3 다. 음원은 저장소에 올리지 않는다.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import gdown
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CHART = ROOT / "data" / "songs.csv"
AUDIO = ROOT / "audio"
DRIVE_INDEX = ROOT / "data" / "drive_audio_index.json"
EXTENSIONS = (".wav", ".mp3", ".flac")


def has_audio(melon_song_id: int) -> bool:
    for ext in EXTENSIONS:
        if (AUDIO / f"{int(melon_song_id)}{ext}").is_file():
            return True
    return False


def main() -> int:
    if not DRIVE_INDEX.is_file():
        print(f"Drive 목록이 없다: {DRIVE_INDEX}", file=sys.stderr)
        return 1
    index = {int(name.removesuffix(".mp3")): file_id for name, file_id in json.loads(DRIVE_INDEX.read_text(encoding="utf-8")).items()}
    songs = pd.read_csv(CHART)
    missing = [int(song_id) for song_id in songs["melon_song_id"] if not has_audio(int(song_id))]
    print(f"받을 음원: {len(missing)}곡", flush=True)
    AUDIO.mkdir(exist_ok=True)
    failed = []
    for song_id in missing:
        file_id = index.get(song_id)
        if file_id is None:
            print(f"Drive 목록에 없음: {song_id}", file=sys.stderr)
            failed.append(song_id)
            continue
        dest = AUDIO / f"{song_id}.mp3"
        print(f"받는 중: {dest.name}", flush=True)
        out = gdown.download(id=file_id, output=str(dest), quiet=False)
        if out is None or not dest.is_file():
            failed.append(song_id)
    still = [song_id for song_id in missing if not has_audio(song_id)]
    print(f"아직 없음: {len(still)}곡")
    if still:
        print("아직 없음: " + ", ".join(str(song_id) for song_id in still))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
