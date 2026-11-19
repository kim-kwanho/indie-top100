"""Recalculate highlight positions from local audio with a resumable local cache.

The output JSON is a processing cache, not an additional analysis deliverable.
The integrated analysis table retains the needed diagnostics in its Parquet.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from highlight_context import HighlightConfig, detect_highlight


def audio_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def find_audio(song_id: str, audio_dirs: list[Path]) -> Path | None:
    for directory in audio_dirs:
        for suffix in ['.mp3', '.wav', '.flac', '.ogg', '.m4a']:
            path = directory / f'{song_id}{suffix}'
            if path.is_file():
                return path
    return None


def _detect_one(song: dict, audio_dirs: list[Path], prior: dict | None) -> tuple[dict, bool]:
    song_id = str(song['melon_song_id'])
    row = {**song, 'rank': int(song['rank']), 'melon_song_id': song_id}
    config = HighlightConfig()

    def failure(status, message, source_hash=None):
        return {**row, 'highlight_status': status, 'highlight_error': message,
                'highlight_config': asdict(config), 'highlight_config_fingerprint': config.fingerprint(),
                'highlight_center_sec_v2': None, 'highlight_start_sec_v2': None,
                'highlight_end_sec_v2': None, 'context_clip_starts_sec': None,
                'highlight_review_required': True, 'highlight_qa_flags': [status],
                'diagnostics': {}, 'detector_audio_sha256': source_hash}

    path = find_audio(song_id, audio_dirs)
    if path is None:
        return failure('missing_audio', 'No local audio for this song ID'), False
    source_hash = audio_hash(path)
    if (prior is not None and prior.get('highlight_status') == 'ok'
            and prior.get('highlight_config_fingerprint') == config.fingerprint()
            and prior.get('detector_audio_sha256') == source_hash
            and isinstance(prior.get('diagnostics'), dict)):
        return {**prior, **row}, True
    try:
        detected = detect_highlight(path, config)
        return {**row, **detected, 'detector_audio_sha256': source_hash, 'highlight_error': ''}, False
    except Exception as error:
        return failure('error', f'{type(error).__name__}: {error}', source_hash), False


def extract_detections(chart_path: Path, audio_dirs: list[Path], output: Path,
                       ranks: list[int] | None = None, workers: int = 2) -> list[dict]:
    if workers < 1:
        raise ValueError('workers must be positive')
    with chart_path.open(encoding='utf-8-sig', newline='') as stream:
        chart = list(csv.DictReader(stream))
    ids = [str(row['melon_song_id']) for row in chart]
    if any(not song_id for song_id in ids) or len(ids) != len(set(ids)):
        raise ValueError('Chart song IDs must be nonempty and unique')
    selected = [row for row in chart if ranks is None or int(row['rank']) in ranks]
    if ranks is not None and {int(row['rank']) for row in selected} != set(ranks):
        raise ValueError('A requested rank is absent from the chart')
    cached = {}
    if output.is_file():
        previous = json.loads(output.read_text(encoding='utf-8'))
        prior_ids = [str(row['melon_song_id']) for row in previous]
        if len(prior_ids) != len(set(prior_ids)) or set(prior_ids) - set(ids):
            raise ValueError('Detection cache has duplicated or out-of-chart IDs')
        cached = {str(row['melon_song_id']): row for row in previous}
    output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        records = sorted(cached.values(), key=lambda row: int(row['rank']))
        temporary = output.with_suffix(output.suffix + '.tmp')
        temporary.write_text(json.dumps(records, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        temporary.replace(output)

    # Warm the audio imports/JIT before concurrent work, keeping the same path
    # for a single-song run. Subsequent numpy/librosa work can use two threads.
    if not selected:
        return []
    first, *remaining = selected
    row, reused = _detect_one(first, audio_dirs, cached.get(str(first['melon_song_id'])))
    cached[str(first['melon_song_id'])] = row
    save()
    print(f"Highlight 1/{len(selected)} rank={row['rank']} status={row['highlight_status']} reused={reused}", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_detect_one, song, audio_dirs, cached.get(str(song['melon_song_id']))): song
                   for song in remaining}
        for count, future in enumerate(as_completed(futures), start=2):
            row, reused = future.result()
            cached[str(row['melon_song_id'])] = row
            save()
            print(f"Highlight {count}/{len(selected)} rank={row['rank']} status={row['highlight_status']} "
                  f"center={row.get('highlight_center_sec_v2')} reused={reused}", flush=True)
    return [cached[str(song['melon_song_id'])] for song in sorted(selected, key=lambda row: int(row['rank']))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chart', type=Path, default=Path('data/songs.csv'))
    parser.add_argument('--audio-dir', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ranks', help='Optional comma-separated ranks')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    ranks = [int(value) for value in args.ranks.split(',')] if args.ranks else None
    records = extract_detections(args.chart, args.audio_dir, args.output, ranks, args.workers)
    counts = {}
    for record in records:
        status = record['highlight_status']
        counts[status] = counts.get(status, 0) + 1
    print('Highlight statuses:', counts, flush=True)


if __name__ == '__main__':
    main()
