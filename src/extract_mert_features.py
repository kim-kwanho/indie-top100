"""Extract one frozen MERT music embedding per song.

Five 5-second clips are centred at 15%, 30%, 50%, 70%, and 85% of each
recording. The last hidden state is averaged over frames; clip vectors are
L2-normalised, averaged, and normalised again. These are whole-song samples,
not automatically detected highlights or a time-order similarity measure.

The model and its custom Python files are pinned to a reviewed commit. Model
weights belong in a local cache, and the optional resumable Parquet cache is
an implementation cache rather than a second analysis deliverable.

Example from the repository root::

    python src/extract_mert_features.py --chart data/songs.csv \
        --audio-dir audio --cache ../audio_job/mert_cache.parquet \
        --model-cache ../.tools/hf_cache

Dependencies: torch>=2.6, transformers==4.39.3, huggingface-hub, numpy,
scipy, soundfile, pandas, and pyarrow. No training or audio upload occurs.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time
from typing import Callable, Iterable

import numpy as np
import pandas as pd


MODEL_ID = "m-a-p/MERT-v1-95M"
MODEL_REVISION = "12af15fef9d0ac838c3f475bfbbf26d2060dd4f5"
# Both files were read before loading: model/config definitions and tensor
# operations only. Pinning hashes prevents a changed upstream file executing.
REVIEWED_CODE_SHA256 = {
    "configuration_MERT.py": "ae0ec2bab8f59c724ba9878a7c20b67210189536ea62d34a56775968e9decb03",
    "modeling_MERT.py": "6c3ee73cef6f0c30ef494f88d96f891fa6925ffe663fa391b512f4b57abecc6c",
}


@dataclass(frozen=True)
class MertExtractionConfig:
    """Fixed sampling and pooling choices, independent of chart rank."""

    model_id: str = MODEL_ID
    revision: str = MODEL_REVISION
    sampling_rate: int = 24000
    clip_seconds: float = 5.0
    centre_fractions: tuple[float, ...] = (0.15, 0.30, 0.50, 0.70, 0.85)
    hidden_layer: str = "last_hidden_state"
    pooling: str = "frame_mean_then_clip_l2_then_mean_then_l2"
    embedding_dimension: int = 768
    state_dict_compat: str = "legacy_weight_norm_names_strict_v1"

    def fingerprint(self) -> str:
        """Return a stable identifier used to invalidate stale cache rows."""
        raw = json.dumps(asdict(self), sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


def validate_extraction_config(config: MertExtractionConfig) -> None:
    """Reject unreviewed model/sampling/pooling settings before cache reuse."""
    approved = asdict(MertExtractionConfig())
    changed = [key for key, value in asdict(config).items() if value != approved[key]]
    if changed:
        raise ValueError("Extraction settings differ from the fixed study: " + ", ".join(changed))


def file_sha256(path: Path) -> str:
    """Hash file contents without loading the entire recording into RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clip_start_times(duration: float, config: MertExtractionConfig) -> list[float]:
    """Return bounded clip starts; recordings under five seconds are rejected."""
    if not np.isfinite(duration) or duration < config.clip_seconds:
        raise ValueError("Recording is shorter than the fixed clip duration")
    return [
        float(np.clip(duration * fraction - config.clip_seconds / 2,
                      0, duration - config.clip_seconds))
        for fraction in config.centre_fractions
    ]


def l2_normalise(vector: np.ndarray) -> np.ndarray:
    """Normalise a finite nonzero vector, rejecting invalid embeddings."""
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(vector).all() or not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Embedding is non-finite or has zero norm")
    return vector / norm


def resolve_audio(song_id: str, audio_dirs: Iterable[Path]) -> Path | None:
    """Look up an exact song ID filename in the supplied local directories."""
    for directory in audio_dirs:
        for extension in (".wav", ".flac", ".mp3", ".ogg", ".m4a"):
            candidate = Path(directory) / f"{song_id}{extension}"
            if candidate.is_file():
                return candidate
    return None


def prepare_model_snapshot(cache_dir: Path, *, allow_download: bool = True) -> tuple[Path, dict]:
    """Download only this checkpoint, verify its custom code, and record hashes.

    The fairseq training checkpoint is deliberately excluded. A fixed
    Transformers checkpoint and its two reviewed Python files are sufficient.
    """
    from huggingface_hub import snapshot_download

    snapshot = Path(snapshot_download(
        repo_id=MODEL_ID, revision=MODEL_REVISION, cache_dir=str(cache_dir),
        allow_patterns=["config.json", "preprocessor_config.json",
                        "configuration_MERT.py", "modeling_MERT.py",
                        "pytorch_model.bin"],
        local_files_only=not allow_download,
    ))
    for name, expected in REVIEWED_CODE_SHA256.items():
        if file_sha256(snapshot / name) != expected:
            raise RuntimeError(f"Custom model code hash differs: {name}")
    metadata = {
        "model_id": MODEL_ID, "revision": MODEL_REVISION,
        "reviewed_code_sha256": REVIEWED_CODE_SHA256,
        "weights_sha256": file_sha256(snapshot / "pytorch_model.bin"),
    }
    return snapshot, metadata


class FrozenMertExtractor:
    """Load a reviewed MERT checkpoint once and reuse it for local songs."""

    def __init__(self, model_cache: Path, config: MertExtractionConfig | None = None,
                 *, device: str = "auto", threads: int = 4,
                 allow_download: bool = True):
        os.environ.setdefault("HF_MODULES_CACHE", str(Path(model_cache).resolve() / "modules"))
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        import torch
        from transformers import AutoConfig, AutoModel, Wav2Vec2FeatureExtractor

        self.config = config or MertExtractionConfig()
        validate_extraction_config(self.config)
        if self.config.model_id != MODEL_ID or self.config.revision != MODEL_REVISION:
            raise ValueError("Only the reviewed model revision is supported")
        if (self.config.hidden_layer != "last_hidden_state"
                or self.config.pooling != "frame_mean_then_clip_l2_then_mean_then_l2"
                or self.config.state_dict_compat != "legacy_weight_norm_names_strict_v1"):
            raise ValueError("Unsupported layer, pooling, or checkpoint compatibility setting")
        if threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(threads)
        torch.manual_seed(0)
        self.device = "cuda" if device == "auto" and torch.cuda.is_available() else device
        if self.device == "auto":
            self.device = "cpu"
        snapshot, self.model_metadata = prepare_model_snapshot(
            Path(model_cache), allow_download=allow_download)
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(
            str(snapshot), local_files_only=True)
        model_config = AutoConfig.from_pretrained(
            str(snapshot), trust_remote_code=True, local_files_only=True)
        self.model = AutoModel.from_config(model_config, trust_remote_code=True)
        state = torch.load(snapshot / "pytorch_model.bin", map_location="cpu", weights_only=True)
        expected = self.model.state_dict()
        renamed = {}
        for legacy, current in {
            "encoder.pos_conv_embed.conv.weight_g":
                "encoder.pos_conv_embed.conv.parametrizations.weight.original0",
            "encoder.pos_conv_embed.conv.weight_v":
                "encoder.pos_conv_embed.conv.parametrizations.weight.original1",
        }.items():
            if legacy in state and legacy not in expected and current in expected:
                if current in state:
                    raise RuntimeError("Ambiguous positional-convolution weight names")
                value = state.pop(legacy)
                state[current] = value
                # Only the key changed: keep the same tensor object and values.
                assert torch.equal(value, state[current])
                renamed[legacy] = current
        # Fail rather than accept any random/newly initialised parameter.
        loading = self.model.load_state_dict(state, strict=True)
        if loading.missing_keys or loading.unexpected_keys:
            raise RuntimeError("Checkpoint does not exactly cover the model")
        loaded = self.model.state_dict()
        if set(loaded) != set(state) or not all(torch.equal(loaded[k], v) for k, v in state.items()):
            raise RuntimeError("Loaded model tensors differ from the checkpoint")
        self.model_metadata["state_dict_loading"] = {
            "strict": True, "tensor_count": len(state), "renamed_keys": renamed,
            "missing_keys": list(loading.missing_keys),
            "unexpected_keys": list(loading.unexpected_keys),
            "all_loaded_tensors_exactly_equal": True,
        }
        del state, expected, loaded
        self.model = self.model.to(self.device)
        self.model.eval()
        self.model.requires_grad_(False)
        if self.processor.sampling_rate != self.config.sampling_rate:
            raise ValueError("Processor sampling rate differs from fixed configuration")
        self.model_metadata["device"] = self.device
        self.model_metadata["threads"] = threads

    def extract_song(self, audio_path: Path) -> dict:
        """Return the song vector, actual clip positions, and audio provenance."""
        from math import gcd
        import soundfile as sf
        from scipy.signal import resample_poly
        import torch

        cfg = self.config
        started = time.perf_counter()
        clip_vectors = []
        clip_positions = []
        with sf.SoundFile(str(audio_path)) as recording:
            source_rate = recording.samplerate
            duration = len(recording) / source_rate
            starts = clip_start_times(duration, cfg)
            frames = round(cfg.clip_seconds * source_rate)
            target_samples = round(cfg.clip_seconds * cfg.sampling_rate)
            for start in starts:
                start_frame = min(round(start * source_rate), len(recording) - frames)
                recording.seek(start_frame)
                audio = recording.read(frames, dtype="float32", always_2d=True).mean(axis=1)
                if len(audio) != frames or not np.isfinite(audio).all():
                    raise ValueError("Audio clip is truncated or non-finite")
                common = gcd(source_rate, cfg.sampling_rate)
                if source_rate != cfg.sampling_rate:
                    audio = resample_poly(audio, cfg.sampling_rate // common,
                                          source_rate // common)
                audio = np.asarray(audio[:target_samples], dtype=np.float32)
                if len(audio) != target_samples:
                    raise ValueError("Resampling changed the fixed clip length")
                inputs = self.processor(audio, sampling_rate=cfg.sampling_rate,
                                        return_tensors="pt")
                inputs = {key: value.to(self.device) for key, value in inputs.items()}
                with torch.inference_mode():
                    output = self.model(**inputs, output_hidden_states=False)
                    vector = output.last_hidden_state.mean(dim=1)[0].cpu().numpy()
                if vector.shape != (cfg.embedding_dimension,):
                    raise ValueError("Unexpected model embedding dimension")
                clip_vectors.append(l2_normalise(vector))
                clip_positions.append(start_frame / source_rate)
        embedding = l2_normalise(np.mean(clip_vectors, axis=0))
        return {
            "mert_embedding": embedding.tolist(), "mert_status": "ok", "mert_error": "",
            "audio_sha256": file_sha256(audio_path),
            "audio_duration_sec": float(duration), "mert_source_sr": int(source_rate),
            "mert_clip_starts_sec": clip_positions,
            "mert_seconds": time.perf_counter() - started,
            "mert_config_fingerprint": cfg.fingerprint(),
        }


def write_cache(frame: pd.DataFrame, path: Path, metadata: dict) -> None:
    """Atomically save a resumable Parquet with extraction metadata inside it."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    schema_metadata = dict(table.schema.metadata or {})
    schema_metadata[b"mert_config"] = json.dumps(metadata, ensure_ascii=False).encode("utf-8")
    table = table.replace_schema_metadata(schema_metadata)
    temporary = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(table, temporary, compression="zstd")
    temporary.replace(path)


def load_cache(path: Path) -> tuple[pd.DataFrame, dict]:
    """Read vectors and extraction metadata from the single local cache file."""
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    metadata = json.loads((table.schema.metadata or {}).get(b"mert_config", b"{}"))
    return table.to_pandas(), metadata


def extract_dataset(chart: pd.DataFrame, audio_dirs: Iterable[Path], *,
                    model_cache: Path, cache_path: Path | None = None,
                    config: MertExtractionConfig | None = None, device: str = "auto",
                    threads: int = 4, allow_download: bool = True,
                    progress: Callable[[str], None] | None = print) -> tuple[pd.DataFrame, dict]:
    """Extract or resume one row per chart song, retaining explicit failures.

    A cached success is reused only if both the input audio content hash and
    extraction configuration match. Missing or failed songs retain status and
    no fabricated embedding. Chart IDs, not row positions, define the join key.
    """
    cfg = config or MertExtractionConfig()
    validate_extraction_config(cfg)
    chart = chart.copy()
    if chart["melon_song_id"].isna().any():
        raise ValueError("Chart song IDs must not be missing")
    chart["melon_song_id"] = chart["melon_song_id"].astype(str)
    if not chart["melon_song_id"].is_unique:
        raise ValueError("Chart song IDs must be unique")
    audio_dirs = [Path(path) for path in audio_dirs]
    cached = {}
    if cache_path is not None and Path(cache_path).is_file():
        previous, prior_metadata = load_cache(cache_path)
        cached = {str(row["melon_song_id"]): row for row in previous.to_dict("records")}
    rows = []
    extractor = None
    metadata = {
        "config": asdict(cfg), "config_fingerprint": cfg.fingerprint(),
        "versions": {name: importlib.metadata.version(name) for name in
                     ["torch", "transformers", "numpy", "scipy", "soundfile", "pyarrow"]},
    }
    if cached and "model" in prior_metadata:
        metadata["model"] = prior_metadata["model"]
    for position, record in enumerate(chart.to_dict("records"), 1):
        song_id = str(record["melon_song_id"])
        row = {"rank": record["rank"], "melon_song_id": song_id}
        audio = resolve_audio(song_id, audio_dirs)
        prior = cached.get(song_id)
        if audio is None:
            row.update(mert_status="missing_audio", mert_error="No local audio for this song ID",
                       mert_embedding=None, mert_clip_starts_sec=None,
                       mert_config_fingerprint=cfg.fingerprint())
        elif (prior is not None and prior.get("mert_status") == "ok"
              and prior.get("mert_config_fingerprint") == cfg.fingerprint()
              and prior.get("audio_sha256") == file_sha256(audio)):
            row.update(prior)
            row["rank"] = record["rank"]
        else:
            try:
                if extractor is None:
                    extractor = FrozenMertExtractor(model_cache, cfg, device=device,
                                                     threads=threads, allow_download=allow_download)
                    metadata["model"] = extractor.model_metadata
                row.update(extractor.extract_song(audio))
            except Exception as error:
                row.update(mert_status="error", mert_error=f"{type(error).__name__}: {error}",
                           mert_embedding=None, mert_clip_starts_sec=None,
                           mert_config_fingerprint=cfg.fingerprint())
                if extractor is None:
                    # A model loading failure is shared by all songs. Stop early
                    # instead of retrying the same download/load a hundred times.
                    raise RuntimeError(row["mert_error"]) from error
        rows.append(row)
        if progress is not None:
            progress(f"MERT {position}/{len(chart)} rank={record['rank']} id={song_id}: {row['mert_status']}")
        if cache_path is not None:
            # Retain not-yet-visited cached rows so a pilot never deletes a
            # larger run's resumable results.
            visited = {str(item["melon_song_id"]) for item in rows}
            pending = [item for key, item in cached.items() if key not in visited]
            write_cache(pd.DataFrame(rows + pending), cache_path, metadata)
    return pd.DataFrame(rows), metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart", type=Path, default=Path("data/songs.csv"))
    parser.add_argument("--audio-dir", type=Path, action="append", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--model-cache", type=Path, required=True)
    parser.add_argument("--ranks", help="Optional comma-separated pilot ranks, e.g. 1,25,50")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    chart = pd.read_csv(args.chart, dtype={"melon_song_id": "string"}, encoding="utf-8-sig")
    if args.ranks:
        ranks = [int(value) for value in args.ranks.split(",")]
        chart = chart.loc[chart["rank"].isin(ranks)]
        if len(chart) != len(set(ranks)):
            parser.error("One or more requested ranks are absent from the chart")
    results, metadata = extract_dataset(
        chart, args.audio_dir, model_cache=args.model_cache, cache_path=args.cache,
        device=args.device, threads=args.threads, allow_download=not args.offline,
        progress=lambda message: print(message, flush=True),
    )
    print(json.dumps({"status_counts": results.mert_status.value_counts().to_dict(),
                      "config_fingerprint": metadata["config_fingerprint"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
