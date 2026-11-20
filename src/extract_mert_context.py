"""Keep six ordered MERT vectors around a detected highlight.

This pilot module deliberately does not use v1's fixed song-position cache or
average six clips into one song vector. The detector supplies a centre and six
consecutive five-second starts. All clipping decisions belong to the detector;
this module rejects invalid windows instead of clamping, padding or repeating.
"""
from __future__ import annotations

import hashlib
import argparse
import importlib.metadata
import json
from math import gcd
from pathlib import Path
import time

import numpy as np

from extract_mert_features import (
    FrozenMertExtractor, MertExtractionConfig, MODEL_ID, MODEL_REVISION,
    file_sha256, l2_normalise, validate_extraction_config, resolve_audio,
)


CONTEXT_VERSION = "highlight_context_ordered_v1"
CLIP_COUNT = 6
CLIP_SECONDS = 5.0
EMBEDDING_DIMENSION = 768
STAGES = ("before", "highlight", "after")


def _json_ready(value):
    """Restore JSON-compatible scalars/lists after a Parquet nested-struct read."""
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def _fingerprint(settings: dict) -> str:
    return hashlib.sha256(json.dumps(_json_ready(settings), sort_keys=True).encode("utf-8")).hexdigest()


def context_extraction_config(highlight_result: dict) -> dict:
    """Create a settings fingerprint that cannot match the fixed-position v1."""
    detector_config = highlight_result.get("highlight_config")
    detector_hash = highlight_result.get("highlight_config_fingerprint")
    if not isinstance(detector_config, dict) or not detector_config:
        raise ValueError("A non-empty highlight_config is required")
    if not isinstance(detector_hash, str) or detector_hash != _fingerprint(detector_config):
        raise ValueError("Highlight detector settings fingerprint does not match")
    return {
        "version": CONTEXT_VERSION,
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "sampling_rate": 24000,
        "clip_seconds": CLIP_SECONDS,
        "clip_count": CLIP_COUNT,
        "context_seconds": CLIP_COUNT * CLIP_SECONDS,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "hidden_layer": "last_hidden_state",
        "pooling": "frame_mean_then_clip_l2_preserve_six_clip_order",
        "distance": "mean_of_six_matching_position_cosine_distances",
        "stage_change_definition": "mean_of_four_cross_stage_clip_cosine_distances",
        "state_dict_compat": "legacy_weight_norm_names_strict_v1",
        "highlight_config": detector_config,
        "highlight_config_fingerprint": detector_hash,
        "rms_definition": "sqrt_mean_square_of_original_mono_clip_before_processor",
        "edge_rule": "reject_out_of_bounds_no_clamp_no_pad_no_duplicate",
    }


def validate_context_positions(highlight_result: dict, duration: float,
                               source_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Validate requested times and return their exact source-sample positions."""
    if highlight_result.get("highlight_status") != "ok":
        raise ValueError("Highlight detection must have status ok")
    centre = float(highlight_result.get("highlight_center_sec_v2", np.nan))
    starts = np.asarray(highlight_result.get("context_clip_starts_sec"), dtype=float)
    if not np.isfinite(duration) or duration < CLIP_COUNT * CLIP_SECONDS:
        raise ValueError("Recording is shorter than the 30-second context")
    if not isinstance(source_rate, (int, np.integer)) or source_rate <= 0:
        raise ValueError("Source sample rate must be a positive integer")
    if starts.shape != (CLIP_COUNT,) or not np.isfinite(starts).all() or not np.isfinite(centre):
        raise ValueError("Six finite context starts and a finite highlight centre are required")
    expected = centre - 15.0 + np.arange(CLIP_COUNT) * CLIP_SECONDS
    if not np.allclose(starts, expected, rtol=0, atol=1e-8):
        raise ValueError("Context starts must be six ordered consecutive clips centred on the highlight")
    if starts[0] < 0 or starts[-1] + CLIP_SECONDS > duration + 1e-10:
        raise ValueError("Context falls outside the recording; no clamping or padding is allowed")
    clip_frames = round(CLIP_SECONDS * source_rate)
    # Round one starting point and advance by exact five-second sample counts.
    # Rounding each .5 tie independently can otherwise break contiguity.
    samples = round(float(starts[0]) * source_rate) + np.arange(CLIP_COUNT, dtype=np.int64) * clip_frames
    total_frames = round(duration * source_rate)
    if (samples[0] < 0 or samples[-1] + clip_frames > total_frames
            or not np.all(np.diff(samples) == clip_frames)):
        raise ValueError("Rounded context samples are out of bounds or not consecutive")
    actual = samples / source_rate
    if not np.all(np.abs(actual - starts) <= .500001 / source_rate):
        raise ValueError("Context timing differs by more than half a source sample")
    return samples, actual


def validate_context_sequence(sequence) -> np.ndarray:
    """Require six finite, nonzero unit vectors; never fill a missing clip."""
    # Parquet's nested-list column can read back as a 1D object array of six
    # NumPy arrays. Restore its genuine 2D geometry before numeric validation.
    if isinstance(sequence, np.ndarray) and sequence.dtype == object:
        sequence = sequence.tolist()
    array = np.asarray(sequence, dtype=np.float32)
    if array.shape != (CLIP_COUNT, EMBEDDING_DIMENSION):
        raise ValueError("A context sequence must have shape (6, 768)")
    if not np.isfinite(array).all():
        raise ValueError("Context vectors contain non-finite values")
    if not np.allclose(np.linalg.norm(array, axis=1), 1, rtol=0, atol=1e-4):
        raise ValueError("Every context vector must already be L2-normalised")
    return array


def context_cosine_distance(sequences) -> np.ndarray:
    """Return N×N distances averaged across six matching relative positions.

    An invalid or missing sequence is an error. A caller with failed songs must
    select successful rows explicitly rather than fabricate vectors for them.
    """
    values = np.asarray(sequences, dtype=np.float32)
    if values.ndim != 3 or values.shape[1:] != (CLIP_COUNT, EMBEDDING_DIMENSION):
        raise ValueError("Expected an array of shape (N, 6, 768)")
    if len(values) == 0:
        return np.empty((0, 0), dtype=float)
    for sequence in values:
        validate_context_sequence(sequence)
    # Recompute tiny floating-point norm differences without changing inputs.
    unit = values.astype(float) / np.linalg.norm(values.astype(float), axis=2, keepdims=True)
    similarity = np.einsum("ntd,mtd->nmt", unit, unit)
    distance = np.mean(1.0 - np.clip(similarity, -1.0, 1.0), axis=2)
    np.fill_diagonal(distance, 0.0)
    return np.clip(distance, 0.0, 2.0)


def stage_change_summary(sequence, clip_rms=None) -> dict:
    """Summarise before→highlight→after changes without discarding the sequence."""
    values = validate_context_sequence(sequence)
    unit = values.astype(float) / np.linalg.norm(values.astype(float), axis=1, keepdims=True)
    # Average all four cross-stage clip comparisons; do not manufacture a stage
    # direction if two valid clip vectors happen to cancel in their mean.
    stages = [unit[2*i:2*i+2] for i in range(3)]
    result = {
        "before_highlight_cosine_distance": float(np.clip(1 - (stages[0] @ stages[1].T).mean(), 0, 2)),
        "highlight_after_cosine_distance": float(np.clip(1 - (stages[1] @ stages[2].T).mean(), 0, 2)),
    }
    if clip_rms is not None:
        rms = np.asarray(clip_rms, dtype=float)
        if rms.shape != (6,) or not np.isfinite(rms).all() or (rms < 0).any():
            raise ValueError("Clip RMS must contain six finite non-negative values")
        result.update({name + "_mean_clip_rms": float(rms[2*i:2*i+2].mean())
                       for i, name in enumerate(STAGES)})
    return result


def context_cache_matches(cached_row: dict, *, audio_sha256: str,
                          highlight_result: dict, duration: float,
                          source_rate: int) -> bool:
    """Check settings, input audio and this row's anchor before reusing a result."""
    try:
        settings = context_extraction_config(highlight_result)
        _, actual = validate_context_positions(highlight_result, duration, source_rate)
        if (cached_row.get("mert_context_status") != "ok"
                or cached_row.get("mert_context_config_fingerprint") != _fingerprint(settings)
                or cached_row.get("audio_sha256") != audio_sha256
                or cached_row.get("mert_context_highlight_config_fingerprint")
                != highlight_result["highlight_config_fingerprint"]
                or cached_row.get("mert_context_source_sr") != source_rate
                or not np.isclose(cached_row.get("audio_duration_sec", np.nan), duration,
                                  rtol=0, atol=1e-10)
                or not np.isclose(cached_row.get("mert_context_anchor_sec", np.nan),
                                  highlight_result["highlight_center_sec_v2"], rtol=0, atol=1e-10)):
            return False
        stored = np.asarray(cached_row.get("mert_context_clip_starts_sec"), dtype=float)
        requested = np.asarray(cached_row.get("mert_context_requested_clip_starts_sec"), dtype=float)
        if (stored.shape != (6,) or requested.shape != (6,)
                or not np.allclose(stored, actual, rtol=0, atol=1e-10)
                or not np.allclose(requested, highlight_result["context_clip_starts_sec"], rtol=0, atol=1e-10)):
            return False
        validate_context_sequence(cached_row.get("mert_context_sequence"))
        return True
    except (ValueError, TypeError, KeyError):
        return False


def _infer_vector(extractor: FrozenMertExtractor, audio: np.ndarray) -> np.ndarray:
    """Run the same pinned frozen encoder as v1, keeping only clip-level pooling."""
    import torch
    inputs = extractor.processor(audio, sampling_rate=24000, return_tensors="pt")
    inputs = {key: value.to(extractor.device) for key, value in inputs.items()}
    with torch.inference_mode():
        output = extractor.model(**inputs, output_hidden_states=False)
        vector = output.last_hidden_state.mean(dim=1)[0].cpu().numpy()
    if vector.shape != (EMBEDDING_DIMENSION,):
        raise ValueError("Unexpected MERT clip embedding dimension")
    return l2_normalise(vector)


def extract_context(audio_path: Path, highlight_result: dict, *,
                    extractor: FrozenMertExtractor | None = None,
                    model_cache: Path | None = None, device: str = "auto",
                    threads: int = 4, allow_download: bool = False) -> dict:
    """Extract all six clips or return an explicit failure without partial vectors.

    Pass one existing FrozenMertExtractor for a multi-song pilot to load the
    checkpoint only once. With no extractor, model_cache is required. Nothing is
    saved here: the caller can put this dict in its single pilot Parquet.
    """
    started = time.perf_counter()
    result = {"mert_context_status": "error", "mert_context_error": "",
              "mert_context_sequence": None, "mert_context_clip_rms": None,
              "mert_context_clip_starts_sec": None,
              "mert_context_requested_clip_starts_sec": highlight_result.get("context_clip_starts_sec"),
              "mert_context_anchor_sec": highlight_result.get("highlight_center_sec_v2"),
              "mert_context_highlight_config_fingerprint": highlight_result.get("highlight_config_fingerprint")}
    try:
        import soundfile as sf
        from scipy.signal import resample_poly

        settings = context_extraction_config(highlight_result)
        result["mert_context_config"] = settings
        result["mert_context_config_fingerprint"] = _fingerprint(settings)
        path = Path(audio_path)
        result["audio_sha256"] = file_sha256(path)
        with sf.SoundFile(str(path)) as recording:
            source_rate = int(recording.samplerate)
            duration = len(recording) / source_rate
            result.update(audio_duration_sec=float(duration), mert_context_source_sr=source_rate)
            samples, actual_starts = validate_context_positions(highlight_result, duration, source_rate)
            if extractor is None:
                if model_cache is None:
                    raise ValueError("model_cache is required when no frozen extractor is supplied")
                extractor = FrozenMertExtractor(model_cache, device=device, threads=threads,
                                                 allow_download=allow_download)
            validate_extraction_config(extractor.config)
            if extractor.model.training or any(p.requires_grad for p in extractor.model.parameters()):
                raise ValueError("MERT must be in eval mode with all parameters frozen")
            result["mert_context_model_metadata"] = extractor.model_metadata
            source_frames = round(CLIP_SECONDS * source_rate)
            target_samples = round(CLIP_SECONDS * settings["sampling_rate"])
            vectors, clip_rms = [], []
            for start_frame in samples:
                recording.seek(int(start_frame))
                original = recording.read(source_frames, dtype="float32", always_2d=True).mean(axis=1)
                if len(original) != source_frames or not np.isfinite(original).all():
                    raise ValueError("Context clip is truncated or contains non-finite audio")
                # Measure original mono signal before the feature extractor's normalisation.
                clip_rms.append(float(np.sqrt(np.mean(original.astype(float) ** 2))))
                audio = original
                if source_rate != settings["sampling_rate"]:
                    common = gcd(source_rate, settings["sampling_rate"])
                    audio = resample_poly(audio, settings["sampling_rate"] // common, source_rate // common)
                audio = np.asarray(audio, dtype=np.float32)
                if len(audio) != target_samples or not np.isfinite(audio).all():
                    raise ValueError("Resampling changed the exact five-second clip length")
                vectors.append(_infer_vector(extractor, audio))
            sequence = validate_context_sequence(np.stack(vectors))
            result.update(mert_context_status="ok", mert_context_sequence=sequence.tolist(),
                          mert_context_clip_rms=clip_rms,
                          mert_context_clip_starts_sec=actual_starts.tolist(),
                          mert_context_stage_changes=stage_change_summary(sequence, clip_rms))
    except Exception as error:
        result["mert_context_error"] = f"{type(error).__name__}: {error}"
        # A failed final clip must not leave five misleadingly successful vectors.
        result.update(mert_context_sequence=None, mert_context_clip_rms=None,
                      mert_context_clip_starts_sec=None)
    result["mert_context_seconds"] = time.perf_counter() - started
    return result


def read_context_cache(path: Path):
    """Read an ordered-context checkpoint and its account-independent settings."""
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    raw = (table.schema.metadata or {}).get(b"mert_context_config")
    if raw is None:
        raise ValueError("Context cache requires mert_context_config metadata")
    metadata = json.loads(raw.decode("utf-8"))
    settings = metadata.get("config")
    if not isinstance(settings, dict) or metadata.get("config_fingerprint") != _fingerprint(settings):
        raise ValueError("Context cache metadata fingerprint does not match its settings")
    return table.to_pandas(), metadata


def write_context_cache(frame, path: Path, metadata: dict) -> None:
    """Atomically save the single resumable context cache, including failures.

    Only same-configuration rows belong to one checkpoint. Empty diagnostics
    dictionaries on a failed detector are represented as null in Parquet;
    otherwise Arrow cannot encode an empty struct. No replacement vector is
    ever created for an unavailable clip.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    settings = metadata.get("config")
    fingerprint = metadata.get("config_fingerprint")
    if not isinstance(settings, dict) or fingerprint != _fingerprint(settings):
        raise ValueError("Context cache settings must have a valid fingerprint")
    if ("mert_context_config_fingerprint" not in frame
            or not frame["mert_context_config_fingerprint"].eq(fingerprint).all()):
        raise ValueError("All context cache rows must use the metadata configuration")

    def clean_empty(value):
        if isinstance(value, dict):
            return {key: clean_empty(item) for key, item in value.items()} if value else None
        if isinstance(value, (list, tuple)):
            return [clean_empty(item) for item in value]
        return value

    output = frame.copy()
    for column in output.select_dtypes(include="object"):
        output[column] = output[column].map(clean_empty)
    arrow = pa.Table.from_pandas(output, preserve_index=False)
    schema_metadata = dict(arrow.schema.metadata or {})
    schema_metadata[b"mert_context_config"] = json.dumps(_json_ready(metadata), ensure_ascii=False).encode("utf-8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(arrow.replace_schema_metadata(schema_metadata), temporary, compression="zstd")
    temporary.replace(path)


def extract_context_dataset(chart, audio_dirs, *, detections_path: Path,
                            model_cache: Path, cache_path: Path | None = None,
                            ranks=None, device: str = "auto", threads: int = 4,
                            allow_download: bool = False, progress=print):
    """Extract/resume ordered highlight contexts from precomputed detections.

    The detector JSON is an input manifest, not a source of invented features.
    Its audio hash must match the current local recording before either reuse
    or inference. All selected songs share one model/detector configuration.
    Partial pilot runs retain compatible unvisited checkpoint rows. Returned
    rows are only the selected chart rows; the checkpoint may contain more.
    """
    import pandas as pd
    import soundfile as sf

    chart = chart.copy()
    if "melon_song_id" not in chart or chart["melon_song_id"].isna().any():
        raise ValueError("Chart song IDs must be present and non-missing")
    chart["melon_song_id"] = chart["melon_song_id"].astype(str)
    if not chart["melon_song_id"].is_unique:
        raise ValueError("Chart song IDs must be unique")
    if "rank" not in chart or chart["rank"].isna().any() or not chart["rank"].is_unique:
        raise ValueError("Chart ranks must be present, non-missing and unique")
    if threads < 1:
        raise ValueError("Thread count must be positive")
    full_ids = set(chart["melon_song_id"])
    selected = chart
    if ranks is not None:
        requested = list(ranks)
        if not requested or len(requested) != len(set(requested)):
            raise ValueError("Requested ranks must be nonempty and unique")
        selected = chart.loc[chart["rank"].isin(requested)]
        if len(selected) != len(requested):
            raise ValueError("One or more requested ranks are absent from the chart")
    if selected.empty:
        raise ValueError("No chart songs selected")

    payload = json.loads(Path(detections_path).read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError("Detector manifest must be a nonempty list")
    detections = {}
    settings = None
    for detection in payload:
        if not isinstance(detection, dict) or detection.get("melon_song_id") is None:
            raise ValueError("Every detector record needs a song ID")
        song_id = str(detection["melon_song_id"])
        if song_id in detections:
            raise ValueError("Duplicate song ID in detector manifest")
        if song_id not in full_ids:
            raise ValueError("Detector manifest contains a song outside the chart")
        current = context_extraction_config(detection)
        if settings is None:
            settings = current
        elif _fingerprint(current) != _fingerprint(settings):
            raise ValueError("All detector records must share one extraction configuration")
        detections[song_id] = detection
    if set(selected["melon_song_id"]) - set(detections):
        raise ValueError("A selected chart song is missing from the detector manifest")
    fingerprint = _fingerprint(settings)
    metadata = {"config": settings, "config_fingerprint": fingerprint, "model": {}}
    metadata["versions"] = {}
    for package in ["numpy", "pandas", "pyarrow", "soundfile", "scipy", "torch", "transformers"]:
        try:
            metadata["versions"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    audio_dirs = [Path(path) for path in audio_dirs]
    cached = {}
    if cache_path is not None and Path(cache_path).is_file():
        previous, prior_metadata = read_context_cache(cache_path)
        if "melon_song_id" not in previous or previous["melon_song_id"].isna().any():
            raise ValueError("Context cache contains a missing song ID")
        previous["melon_song_id"] = previous["melon_song_id"].astype(str)
        if not previous["melon_song_id"].is_unique:
            raise ValueError("Duplicate song ID in context cache")
        if set(previous["melon_song_id"]) - full_ids:
            raise ValueError("Context cache contains a song outside the chart")
        if prior_metadata["config_fingerprint"] == fingerprint:
            if ("mert_context_config_fingerprint" not in previous
                    or not previous["mert_context_config_fingerprint"].eq(fingerprint).all()):
                raise ValueError("Context cache mixes row extraction configurations")
            cached = {row["melon_song_id"]: row for row in previous.to_dict("records")}
            metadata["model"] = prior_metadata.get("model", {})

    def initial_row(detection, record):
        row = dict(detection)
        row.update(melon_song_id=str(record["melon_song_id"]), rank=record["rank"],
                   mert_context_status="error", mert_context_error="",
                   mert_context_sequence=None, mert_context_clip_rms=None,
                   mert_context_clip_starts_sec=None,
                   mert_context_requested_clip_starts_sec=detection.get("context_clip_starts_sec"),
                   mert_context_anchor_sec=detection.get("highlight_center_sec_v2"),
                   mert_context_highlight_config_fingerprint=detection.get("highlight_config_fingerprint"),
                   mert_context_config=settings, mert_context_config_fingerprint=fingerprint,
                   mert_context_cache_reused=False)
        return row

    def compatible_pending(row):
        detection = detections.get(str(row["melon_song_id"]))
        if detection is None or row.get("mert_context_config_fingerprint") != fingerprint:
            return False
        if row.get("mert_context_status") == "ok":
            return context_cache_matches(
                row, audio_sha256=detection.get("detector_audio_sha256"),
                highlight_result=detection, duration=detection.get("audio_duration_sec", np.nan),
                source_rate=row.get("mert_context_source_sr"))
        # Keep same-configuration errors for resumability, never as successes.
        return (row.get("highlight_config_fingerprint") == detection.get("highlight_config_fingerprint")
                and row.get("detector_audio_sha256") == detection.get("detector_audio_sha256")
                and row.get("highlight_center_sec_v2") == detection.get("highlight_center_sec_v2"))

    rows = []
    extractor = None

    def checkpoint():
        if cache_path is None:
            return
        visited = {row["melon_song_id"] for row in rows}
        pending = [row for song_id, row in cached.items()
                   if song_id not in visited and compatible_pending(row)]
        write_context_cache(pd.DataFrame(rows + pending), cache_path, metadata)

    for position, record in enumerate(selected.to_dict("records"), 1):
        song_id = str(record["melon_song_id"])
        detection = detections[song_id]
        row = initial_row(detection, record)
        audio = resolve_audio(song_id, audio_dirs)
        if audio is None:
            row.update(mert_context_status="missing_audio", mert_context_error="No local audio for this song ID")
        elif detection.get("highlight_status") != "ok":
            row.update(mert_context_status="highlight_unavailable",
                       mert_context_error="Highlight detector status: " + str(detection.get("highlight_status")))
        else:
            try:
                audio_hash = file_sha256(audio)
                row["audio_sha256"] = audio_hash
                detector_hash = detection.get("detector_audio_sha256")
                if not isinstance(detector_hash, str) or len(detector_hash) != 64 or detector_hash != audio_hash:
                    raise ValueError("Detector audio SHA256 differs from the current local audio; rerun detection")
                info = sf.info(str(audio))
                source_rate, duration = int(info.samplerate), info.frames / info.samplerate
                row.update(audio_duration_sec=float(duration), mert_context_source_sr=source_rate)
                if not np.isclose(detection.get("audio_duration_sec", np.nan), duration,
                                  rtol=0, atol=1.0 / source_rate):
                    raise ValueError("Detector duration differs from the current recording")
                validate_context_positions(detection, duration, source_rate)
                prior = cached.get(song_id)
                if prior is not None and context_cache_matches(
                        prior, audio_sha256=audio_hash, highlight_result=detection,
                        duration=duration, source_rate=source_rate):
                    row.update({key: value for key, value in prior.items()
                                if key.startswith("mert_context_") or key in ["audio_sha256", "audio_duration_sec"]})
                    row["mert_context_cache_reused"] = True
                else:
                    if extractor is None:
                        try:
                            extractor = FrozenMertExtractor(model_cache, device=device, threads=threads,
                                                             allow_download=allow_download)
                            metadata["model"] = extractor.model_metadata
                        except Exception as error:
                            row["mert_context_error"] = f"{type(error).__name__}: {error}"
                            rows.append(row)
                            checkpoint()
                            raise RuntimeError("Shared MERT model could not be loaded: " + row["mert_context_error"]) from error
                    row.update(extract_context(audio, detection, extractor=extractor))
            except RuntimeError as error:
                if str(error).startswith("Shared MERT model could not be loaded:"):
                    raise
                row["mert_context_error"] = f"{type(error).__name__}: {error}"
            except Exception as error:
                row["mert_context_error"] = f"{type(error).__name__}: {error}"
        rows.append(row)
        checkpoint()
        if progress is not None:
            progress(f"MERT context {position}/{len(selected)} rank={record['rank']} id={song_id}: "
                     f"{row['mert_context_status']}" + (" (reused)" if row["mert_context_cache_reused"] else ""))
    return pd.DataFrame(rows), metadata


def main() -> None:
    """CLI for a resumable full run or an explicitly selected pilot subset."""
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart", type=Path, default=Path("data/songs.csv"))
    parser.add_argument("--audio-dir", type=Path, action="append", required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--model-cache", type=Path, required=True)
    parser.add_argument("--ranks", help="Optional comma-separated ranks, e.g. 1,4,49,63,84")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    ranks = [int(value) for value in args.ranks.split(",")] if args.ranks else None
    chart = pd.read_csv(args.chart, dtype={"melon_song_id": "string"}, encoding="utf-8-sig")
    frame, metadata = extract_context_dataset(
        chart, args.audio_dir, detections_path=args.detections,
        model_cache=args.model_cache, cache_path=args.cache, ranks=ranks,
        device=args.device, threads=args.threads, allow_download=not args.offline,
        progress=lambda message: print(message, flush=True))
    print(json.dumps({"status_counts": frame["mert_context_status"].value_counts().to_dict(),
                      "config_fingerprint": metadata["config_fingerprint"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
