"""Locate a repeat-and-energy highlight on an explicit audio time axis.

This pilot replaces the old pooled-frame-index time conversion. CQT chroma
and RMS frames share their original timestamps, then share one-second bins.
Ten-second chroma *sequences* are compared with non-overlapping sequences;
the best recurrence score times relative RMS selects a candidate. The final
candidate must have a complete ten-second before/centre/after context.

The returned centre is a heuristic highlight candidate, not a chorus label.
Original CSV fields are never changed. No files or intermediate CSVs are
written by this module. Model inference is handled separately.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class HighlightConfig:
    version: str = 'highlight_context_v2_pilot'
    analysis_sr: int = 22050
    hop_length: int = 2048
    rms_frame_length: int = 2048
    grid_seconds: float = 1.0
    highlight_seconds: float = 10.0
    context_seconds: float = 30.0
    clip_seconds: float = 5.0
    repeat_gap_seconds: float = 2.0
    energy_percentile: float = 95.0
    minimum_rms: float = 1e-5
    review_repeat_below: float = 0.60
    score_rule: str = 'max_nonoverlap_aligned_chroma_cosine_times_relative_mean_rms'
    boundary_rule: str = 'select_only_complete_context_and_flag_if_unrestricted_best_differs'

    def fingerprint(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True).encode('utf-8')
        return hashlib.sha256(raw).hexdigest()


def _validate_config(config: HighlightConfig) -> None:
    if config.grid_seconds <= 0 or config.highlight_seconds <= 0:
        raise ValueError('Grid and highlight lengths must be positive')
    if config.context_seconds < config.highlight_seconds or config.clip_seconds <= 0:
        raise ValueError('Context must contain the highlight and positive clips')
    if config.repeat_gap_seconds < 0 or not 0 < config.energy_percentile <= 100:
        raise ValueError('Invalid recurrence gap or energy percentile')
    if config.minimum_rms < 0 or not 0 <= config.review_repeat_below <= 1:
        raise ValueError('Invalid review threshold')
    for value in [config.highlight_seconds / config.grid_seconds,
                  config.context_seconds / config.clip_seconds]:
        if not np.isclose(value, round(value)):
            raise ValueError('Highlight/grid and context/clip ratios must be integers')
    if round(config.context_seconds / config.clip_seconds) != 6:
        raise ValueError('This pilot contract requires six context clips')


def aggregate_frames(chroma: np.ndarray, rms: np.ndarray, frame_times: np.ndarray,
                     duration_sec: float, config: HighlightConfig | None = None):
    """Average both features over the same *real-time* bins.

    Bin centres are seconds on the original recording, not reinterpreted
    pooled frame numbers. An incomplete last second is not a detector bin;
    the actual recording duration is still used for audio context bounds.
    """
    cfg = config or HighlightConfig()
    _validate_config(cfg)
    chroma = np.asarray(chroma, dtype=float)
    rms, frame_times = np.asarray(rms, dtype=float), np.asarray(frame_times, dtype=float)
    if chroma.ndim != 2 or chroma.shape[0] != 12:
        raise ValueError('Expected twelve chroma rows')
    if rms.ndim != 1 or frame_times.ndim != 1 or chroma.shape[1] != len(rms) or len(rms) != len(frame_times):
        raise ValueError('Chroma, RMS and timestamps must share one frame axis')
    if not np.isfinite(duration_sec) or duration_sec <= 0:
        raise ValueError('Invalid recording duration')
    if not (np.isfinite(chroma).all() and np.isfinite(rms).all() and np.isfinite(frame_times).all()):
        raise ValueError('Non-finite audio features')
    if (chroma < 0).any() or (rms < 0).any():
        raise ValueError('Chroma and RMS must be nonnegative')
    if len(frame_times) == 0 or (np.diff(frame_times) <= 0).any():
        raise ValueError('Frame times must be nonempty and strictly increasing')
    if frame_times[0] < 0 or frame_times[-1] > duration_sec + 1e-7:
        raise ValueError('Feature timestamps outside the recording')
    bins = int(np.floor(duration_sec / cfg.grid_seconds))
    if bins == 0:
        raise ValueError('Recording has no complete detector bin')
    edges = np.arange(bins + 1, dtype=float) * cfg.grid_seconds
    indices = np.searchsorted(edges, frame_times, side='right') - 1
    valid = (indices >= 0) & (indices < bins)
    indices = indices[valid]
    counts = np.bincount(indices, minlength=bins)
    if (counts == 0).any():
        raise ValueError('Feature timestamps leave an empty detector bin')
    pooled_chroma = np.vstack([np.bincount(indices, weights=row[valid], minlength=bins) / counts
                              for row in chroma])
    pooled_rms = np.bincount(indices, weights=rms[valid], minlength=bins) / counts
    return pooled_chroma, pooled_rms, (edges[:-1] + edges[1:]) / 2


def _first_max(values: np.ndarray) -> int:
    """Earliest tied candidate, tolerating harmless dot-product roundoff."""
    return int(np.flatnonzero(np.isclose(values, np.max(values), rtol=0, atol=1e-12))[0])


def analyse_grid(chroma: np.ndarray, rms: np.ndarray, time_sec: np.ndarray,
                 duration_sec: float, config: HighlightConfig | None = None) -> dict:
    """Select a candidate from shared one-second chroma and RMS bins.

    Maximum mean aligned chroma cosine is the recurrence score. Windows
    overlapping the query or separated by less than the configured gap are
    excluded. It is a similarity score, never a repeat count or probability.
    """
    cfg = config or HighlightConfig()
    _validate_config(cfg)
    chroma, rms, times = np.asarray(chroma, float), np.asarray(rms, float), np.asarray(time_sec, float)
    result = {'highlight_status': 'no_context', 'highlight_center_sec_v2': None,
              'highlight_start_sec_v2': None, 'highlight_end_sec_v2': None,
              'context_clip_starts_sec': None, 'highlight_config': asdict(cfg),
              'highlight_config_fingerprint': cfg.fingerprint(),
              'highlight_review_required': True, 'highlight_qa_flags': [],
              'audio_duration_sec': float(duration_sec), 'diagnostics': {}}
    if not np.isfinite(duration_sec) or duration_sec <= 0:
        raise ValueError('Invalid recording duration')
    if chroma.ndim != 2 or chroma.shape[0] != 12 or rms.ndim != 1 or times.ndim != 1:
        raise ValueError('Expected twelve chroma rows and 1D RMS/time')
    if chroma.shape[1] != len(rms) or len(rms) != len(times):
        raise ValueError('Grid feature lengths differ')
    if not (np.isfinite(chroma).all() and np.isfinite(rms).all() and np.isfinite(times).all()):
        raise ValueError('Non-finite grid feature')
    if (chroma < 0).any() or (rms < 0).any():
        raise ValueError('Negative grid feature')
    expected_times = (np.arange(len(times)) + .5) * cfg.grid_seconds
    if not np.allclose(times, expected_times, atol=1e-9, rtol=0):
        raise ValueError('Detector grid must carry its true, regular bin-centre times')
    if duration_sec < cfg.context_seconds:
        result['highlight_qa_flags'] = ['recording_shorter_than_complete_context']
        return result
    width = int(round(cfg.highlight_seconds / cfg.grid_seconds))
    if len(times) < width:
        result['highlight_qa_flags'] = ['not_enough_detector_bins']
        return result
    norms = np.linalg.norm(chroma, axis=0)
    unit = np.divide(chroma, norms[None, :], out=np.zeros_like(chroma), where=norms[None, :] > 1e-12)
    windows = np.lib.stride_tricks.sliding_window_view(unit, width, axis=1)
    # Each flattened window has norm one when all its chroma frames do.
    sequences = windows.transpose(1, 2, 0).reshape(windows.shape[1], -1) / np.sqrt(width)
    similarities = np.clip(sequences @ sequences.T, 0, 1)
    starts = np.arange(len(sequences), dtype=float) * cfg.grid_seconds
    centres = starts + cfg.highlight_seconds / 2
    allowed = np.abs(starts[:, None] - starts[None, :]) >= cfg.highlight_seconds + cfg.repeat_gap_seconds - 1e-9
    masked = np.where(allowed, similarities, -np.inf)
    has_match = allowed.any(axis=1)
    matched_indices = np.zeros(len(starts), dtype=int)
    repeat = np.zeros(len(starts))
    for i in np.flatnonzero(has_match):
        matched_indices[i] = _first_max(masked[i])
        repeat[i] = masked[i, matched_indices[i]]
    window_rms = np.lib.stride_tricks.sliding_window_view(rms, width).mean(axis=1)
    energy_scale = float(np.percentile(window_rms, cfg.energy_percentile))
    relative_energy = np.clip(window_rms / energy_scale, 0, 1) if energy_scale > cfg.minimum_rms else np.zeros_like(window_rms)
    scores = repeat * relative_energy
    eligible = ((centres - cfg.context_seconds / 2 >= -1e-9) &
                (centres + cfg.context_seconds / 2 <= duration_sec + 1e-9))
    matched_centres = [float(centres[j]) if exists else None for j, exists in zip(matched_indices, has_match)]
    result['diagnostics'] = {
        'time_sec': centres.tolist(), 'rms': window_rms.tolist(), 'repeat': repeat.tolist(),
        'relative_energy': relative_energy.tolist(), 'score': scores.tolist(),
        'eligible_full_context': eligible.tolist(), 'matched_window_center_sec': matched_centres,
        'candidate_start_sec': starts.tolist(), 'candidate_end_sec': (starts + cfg.highlight_seconds).tolist(),
        'feature_time_sec': times.tolist(), 'feature_rms': rms.tolist(),
        'energy_normalisation_value': energy_scale,
        'repeat_exclusion_seconds': cfg.highlight_seconds + cfg.repeat_gap_seconds,
    }
    if not eligible.any():
        result['highlight_qa_flags'] = ['no_complete_context_candidate']
        return result
    if float(np.max(window_rms)) <= cfg.minimum_rms:
        result['highlight_status'] = 'silent'
        result['highlight_qa_flags'] = ['near_silent_audio']
        return result
    candidates = np.flatnonzero(eligible)
    selected = int(candidates[_first_max(scores[candidates])])
    unconstrained = _first_max(scores)
    h = float(centres[selected])
    clip_count = int(round(cfg.context_seconds / cfg.clip_seconds))
    clips = [h - cfg.context_seconds / 2 + k * cfg.clip_seconds for k in range(clip_count)]
    if clips[0] < -1e-8 or clips[-1] + cfg.clip_seconds > duration_sec + 1e-8:
        raise ValueError('Selected context lies outside the actual recording')
    flags = []
    if not eligible[unconstrained]:
        flags.append('boundary_constraint_applied')
    if repeat[selected] < cfg.review_repeat_below:
        flags.append('weak_recurrence_heuristic')
    if np.ptp(scores[candidates]) < 1e-6:
        flags.append('flat_candidate_scores')
    if np.mean(norms <= 1e-12) > .05:
        flags.append('more_than_5_percent_zero_chroma_bins')
    result.update({
        'highlight_status': 'ok', 'highlight_center_sec_v2': h,
        'highlight_start_sec_v2': h - cfg.highlight_seconds / 2,
        'highlight_end_sec_v2': h + cfg.highlight_seconds / 2,
        'context_clip_starts_sec': [float(x) for x in clips],
        'highlight_review_required': bool(flags), 'highlight_qa_flags': flags,
        'highlight_repeat_similarity_v2': float(repeat[selected]),
        'highlight_rms_v2': float(window_rms[selected]),
        'highlight_score_v2': float(scores[selected]),
        'highlight_matched_center_sec_v2': matched_centres[selected],
    })
    result['diagnostics'].update(selected_candidate_index=selected,
                                 unrestricted_best_center_sec=float(centres[unconstrained]))
    return result


def detect_from_frames(chroma, rms, frame_times, duration_sec,
                       config: HighlightConfig | None = None) -> dict:
    """Testable frame-to-time-to-candidate path, also used by real audio."""
    cfg = config or HighlightConfig()
    chroma_grid, rms_grid, times = aggregate_frames(chroma, rms, frame_times, duration_sec, cfg)
    return analyse_grid(chroma_grid, rms_grid, times, duration_sec, cfg)


def detect_highlight(audio_path: str | Path, config: HighlightConfig | None = None) -> dict:
    """Read a local recording and return candidate timing plus diagnostics.

    Heavy audio libraries are imported lazily so geometry/unit tests do not
    need the model environment. Feature frames use the same centred axis.
    """
    import librosa
    import soundfile as sf

    cfg = config or HighlightConfig()
    _validate_config(cfg)
    audio, source_sr = sf.read(str(audio_path), dtype='float32', always_2d=True)
    if audio.shape[0] == 0 or not np.isfinite(audio).all():
        raise ValueError('Empty or non-finite local audio')
    duration = audio.shape[0] / source_sr
    y = audio.mean(axis=1)
    if duration < cfg.context_seconds:
        # No padded audio features or fabricated context for a short file.
        result = {'highlight_status': 'no_context', 'highlight_center_sec_v2': None,
                  'highlight_start_sec_v2': None, 'highlight_end_sec_v2': None,
                  'context_clip_starts_sec': None, 'highlight_config': asdict(cfg),
                  'highlight_config_fingerprint': cfg.fingerprint(),
                  'highlight_review_required': True,
                  'highlight_qa_flags': ['recording_shorter_than_complete_context'],
                  'audio_duration_sec': duration, 'diagnostics': {}}
        return result
    if source_sr != cfg.analysis_sr:
        y = librosa.resample(y, orig_sr=source_sr, target_sr=cfg.analysis_sr)
    chroma = librosa.feature.chroma_cqt(y=y, sr=cfg.analysis_sr, hop_length=cfg.hop_length)
    rms = librosa.feature.rms(y=y, frame_length=cfg.rms_frame_length,
                              hop_length=cfg.hop_length, center=True)[0]
    # Both analyses are centred at j * hop / sr. Trim only a possible final
    # frame difference; never independently pool features onto other axes.
    common = min(chroma.shape[1], len(rms))
    times = np.arange(common, dtype=float) * cfg.hop_length / cfg.analysis_sr
    in_recording = times <= duration + 1e-7
    result = detect_from_frames(chroma[:, :common][:, in_recording], rms[:common][in_recording],
                                times[in_recording], duration, cfg)
    result['highlight_source_sr'] = int(source_sr)
    result['diagnostics']['source_frame_count'] = int(in_recording.sum())
    result['diagnostics']['source_hop_seconds'] = cfg.hop_length / cfg.analysis_sr
    return result
