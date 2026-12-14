# Copied from the lab's song-segmentation code by scripts/vendor.py: the same code, with comments
# and docstrings removed and a few error messages reworded. Do not edit here.
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, decimate, sosfiltfilt
from .io import get_project_root, load_config
__all__ = ['ChamberEnvelope', 'load_liveness_config', 'song_band_envelope', 'live_channels', 'song_active_mask', 'scorable', 'song_window', 'chamber_reference', 'pearson_or_nan', 'mic_song_corr', 'chamber_rise', 'rise_null_shifts', 'lowest_rank_counts']

def load_liveness_config(config_dir: str | Path | None=None) -> dict:
    if config_dir is None:
        config_dir = get_project_root() / 'configs'
    return load_config(Path(config_dir) / 'liveness.yaml')

@dataclass(frozen=True)
class ChamberEnvelope:
    session: str
    setup: int
    positions: tuple[str, ...]
    boards: tuple[int, ...]
    env: np.ndarray
    env_fs: float

def song_band_envelope(nine: np.ndarray, fs: int, band: Sequence[float], *, rms_ms: float, decimate_q: int=1) -> tuple[np.ndarray, float]:
    if nine.ndim != 2:
        raise ValueError(f'expected (n_channels, n_samples); got {nine.shape}')
    sos = butter(4, tuple(band), btype='band', fs=fs, output='sos')
    w = max(1, int(round(rms_ms / 1000 * fs)))
    e = np.sqrt(np.maximum(uniform_filter1d(sosfiltfilt(sos, nine, axis=-1) ** 2, w, axis=-1, mode='nearest'), 0.0)).astype(np.float32)
    env_fs = float(fs)
    if decimate_q > 1:
        q = decimate_q
        while q > 1:
            f = next((d for d in (10, 9, 8, 7, 6, 5, 4, 3, 2) if q % d == 0), q)
            e = decimate(e, f, ftype='fir', axis=-1)
            q //= f
        e = np.maximum(e, 0.0)
        env_fs = fs / decimate_q
    return (e.astype(np.float32), env_fs)
_LIVE_FLOOR_FRAC = 1e-06

def live_channels(env: np.ndarray) -> np.ndarray:
    floor = np.median(env, axis=1)
    finite = np.isfinite(floor)
    if not finite.any():
        return finite
    return finite & (floor > _LIVE_FLOOR_FRAC * float(np.nanmax(floor[finite])))

def song_active_mask(env: np.ndarray, *, active_mult: float, min_live: int=3) -> np.ndarray:
    live = live_channels(env)
    if live.sum() < min_live:
        raise ValueError(f'only {int(live.sum())} channel(s) have a usable floor (need {min_live}) — cannot locate song')
    floor = np.median(env[live], axis=1, keepdims=True)
    return np.median(env[live] / floor, axis=0) > active_mult

def scorable(mask: np.ndarray, env_fs: float, *, min_song_s: float, min_quiet_s: float) -> tuple[bool, str]:
    song_s, quiet_s = (mask.sum() / env_fs, (~mask).sum() / env_fs)
    if song_s < min_song_s:
        return (False, f'only {song_s:.2f} s of song (need {min_song_s})')
    if quiet_s < min_quiet_s:
        return (False, f'only {quiet_s:.2f} s of quiet (need {min_quiet_s}) — no floor to compare against')
    return (True, f'{song_s:.1f} s song / {quiet_s:.0f} s quiet')

def song_window(mask: np.ndarray, *, seg_frames: int) -> slice:
    if not mask.any():
        raise ValueError('no song-active frames — nothing to score')
    if mask.all():
        raise ValueError('every frame is song-active — no quiet reference exists')
    w = min(seg_frames, mask.size)
    start = int(np.convolve(mask.astype(np.float64), np.ones(w), 'valid').argmax())
    return slice(start, start + w)

def chamber_reference(win: np.ndarray, exclude: int, *, use: np.ndarray | None=None) -> np.ndarray:
    live = live_channels(win)
    keep = live.copy()
    keep[exclude] = False
    if use is not None:
        keep &= use
    if keep.sum() < 2:
        return np.full(win.shape[1], np.nan, dtype=np.float64)
    scaled = win[keep] / np.median(win[keep], axis=1, keepdims=True)
    return np.median(scaled, axis=0)

def pearson_or_nan(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size != b.size or a.size < 2:
        return np.nan
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return np.nan
    a, b = (a[ok], b[ok])
    scale_a = max(abs(float(a.mean())), float(np.abs(a).max()))
    scale_b = max(abs(float(b.mean())), float(np.abs(b).max()))
    a, b = (a - a.mean(), b - b.mean())
    if a.std() <= 1e-12 * scale_a or b.std() <= 1e-12 * scale_b:
        return np.nan
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if np.isfinite(d) and d > 0 else np.nan

def mic_song_corr(win: np.ndarray) -> np.ndarray:
    n = win.shape[0]
    live = live_channels(win)
    out = np.full(n, np.nan, dtype=np.float64)
    for m in range(n):
        if not live[m]:
            continue
        ref = chamber_reference(win, m)
        out[m] = pearson_or_nan(win[m], ref)
    return out

def chamber_rise(env: np.ndarray, mask: np.ndarray) -> np.ndarray:
    live = live_channels(env)
    out = np.full(env.shape[0], np.nan, dtype=np.float64)
    for m in np.flatnonzero(live):
        lo = float(np.median(env[m][~mask]))
        if not np.isfinite(lo) or lo <= 0:
            continue
        out[m] = float(np.median(env[m][mask]) / lo)
    return out

def lowest_rank_counts(per_channel, *, value: str, group=('session', 'setup'), n_expected: int=9):
    import pandas as pd
    df = per_channel.dropna(subset=[value]).copy()
    full = df.groupby(list(group))[value].transform('size') == n_expected
    df = df[full]
    if df.empty:
        return pd.DataFrame({'times_lowest': pd.Series(dtype=int), 'of_n': pd.Series(dtype=int)}, index=pd.MultiIndex.from_arrays([[], []], names=['setup', 'mic']))
    df['_rank'] = df.groupby(list(group))[value].rank(method='min')
    return df.groupby(['setup', 'mic']).agg(times_lowest=('_rank', lambda s: int((s == 1).sum())), of_n=('_rank', 'size'))

def rise_null_shifts(env: np.ndarray, mask: np.ndarray, *, n_shifts: int, min_lag_frames: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = int(mask.size)
    if not mask.any() or mask.all():
        raise ValueError('the mask must mark some frames and leave some unmarked')
    if 2 * min_lag_frames >= n:
        raise ValueError(f'min_lag_frames={min_lag_frames} leaves no room in {n} frames')
    lags = np.unique(np.linspace(min_lag_frames, n - min_lag_frames, int(n_shifts)).astype(int))
    rise = np.full((lags.size, env.shape[0]), np.nan, dtype=np.float64)
    overlap = np.empty(lags.size, dtype=np.float64)
    n_song = float(mask.sum())
    for i, lag in enumerate(lags):
        shifted = np.roll(mask, int(lag))
        rise[i] = chamber_rise(env, shifted)
        overlap[i] = float((shifted & mask).sum()) / n_song
    return (lags, rise, overlap)
