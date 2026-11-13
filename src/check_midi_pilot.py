"""51–100위 가운데 3곡만 음원에서 MIDI로 바꿔 악기 구분을 확인한다.

음원과 MIDI 원본은 저장소에 두지 않는다.
MIDI는 midi/pilot/{melon_song_id}.mid 에 둔다.
확인표는 data/midi_pilot_check.csv 다.
세 곡 모두 악기가 하나로 붙으면 1–100위로는 늘리지 않는다.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pretty_midi
import soundfile as sf
from basic_pitch import FilenameSuffix, build_icassp_2022_model_path
from basic_pitch.inference import predict

ROOT = Path(__file__).resolve().parents[1]
CHART = ROOT / "data" / "songs.csv"
AUDIO = ROOT / "audio"
MIDI_DIR = ROOT / "midi" / "pilot"
OUT = ROOT / "data" / "midi_pilot_check.csv"
PILOT_RANKS = (56, 96, 93)
EXTENSIONS = (".wav", ".mp3", ".flac")
MODEL = build_icassp_2022_model_path(FilenameSuffix.onnx)


def audio_path(melon_song_id: int) -> Path | None:
    for ext in EXTENSIONS:
        path = AUDIO / f"{int(melon_song_id)}{ext}"
        if path.is_file():
            return path
    return None


def max_polyphony(notes: list[pretty_midi.Note]) -> int:
    events = []
    for note in notes:
        events.append((note.start, 1))
        events.append((note.end, -1))
    events.sort()
    current = 0
    peak = 0
    for _, delta in events:
        current += delta
        peak = max(peak, current)
    return peak


def main() -> int:
    if not MODEL.is_file():
        print(f"MIDI 변환 모델이 없다: {MODEL}", file=sys.stderr)
        return 1
    songs = pd.read_csv(CHART)
    songs["rank"] = songs["rank"].astype(int)
    chosen = songs[songs["rank"].isin(PILOT_RANKS)].sort_values("rank")
    if len(chosen) != len(PILOT_RANKS):
        print("파일럿 순위를 차트에서 찾지 못했다.", file=sys.stderr)
        return 1

    MIDI_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for song in chosen.itertuples(index=False):
        path = audio_path(song.melon_song_id)
        if path is None:
            print(f"음원 없음: {int(song.rank)}", file=sys.stderr)
            return 1
        audio_sec = float(sf.info(path).duration)
        _, midi, _ = predict(str(path), MODEL)
        midi.write(str(MIDI_DIR / f"{int(song.melon_song_id)}.mid"))
        notes = [note for instrument in midi.instruments for note in instrument.notes]
        names = []
        proportions = []
        total = sum(note.end - note.start for note in notes)
        for instrument in midi.instruments:
            if instrument.is_drum:
                name = "Drums"
            else:
                name = pretty_midi.program_to_instrument_name(instrument.program)
            length = sum(note.end - note.start for note in instrument.notes)
            share = float(length / total) if total else 0.0
            names.append(name)
            proportions.append(round(share, 4))
        rows.append(
            {
                "rank": int(song.rank),
                "title": song.title,
                "artist": song.artist,
                "melon_song_id": int(song.melon_song_id),
                "audio_sec": round(audio_sec, 3),
                "midi_end_sec": round(float(midi.get_end_time()), 3),
                "n_instruments": len(midi.instruments),
                "instrument_names": "|".join(names),
                "instrument_proportions": "|".join(str(value) for value in proportions),
                "n_notes": len(notes),
                "note_duration_sec": round(float(total), 3),
                "max_polyphony": max_polyphony(notes),
            }
        )
        print(
            f"{int(song.rank):3d}  악기 {len(midi.instruments)}  음 {len(notes)}  {path.name}",
            flush=True,
        )

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT, index=False)
    print(f"저장: {OUT}")
    collapsed = bool(np.all(frame["n_instruments"].to_numpy() <= 1))
    if collapsed:
        print("악기 구분이 되지 않아 1–100위 MIDI 표로는 늘리지 않는다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
