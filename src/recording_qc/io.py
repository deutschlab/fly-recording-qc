# Copied from the lab's song-segmentation code by scripts/vendor.py: the same code, with comments
# and docstrings removed and a few error messages reworded. Do not edit here.
from __future__ import annotations
import fnmatch
import re
import sys
import warnings
from pathlib import Path
from typing import Literal
import numpy as np
import pandas as pd
import yaml
from scipy.io import wavfile
ChannelStrategy = Literal['mean', 'max_rms', 'all']
NormalizationStrategy = Literal['peak', 'rms', 'global_zscore']

def load_config(config_path: str | Path) -> dict:
    with open(config_path, encoding='utf-8') as f:
        return yaml.safe_load(f)
_OS_METADATA_NAMES = frozenset({'Thumbs.db', 'desktop.ini', 'Icon\r', '__MACOSX'})

def is_os_metadata(name: str | Path) -> bool:
    n = Path(name).name
    return n.startswith('.') or n in _OS_METADATA_NAMES

def data_paths(directory: str | Path, pattern: str='*', *, recursive: bool=False, case_sensitive: bool | None=None) -> list[Path]:
    d = Path(directory)
    kw = {} if case_sensitive is None else {'case_sensitive': case_sensitive}
    if kw and (not _PATHLIB_HAS_CASE):
        matches = _glob_by_name(d, pattern, recursive, bool(case_sensitive))
    else:
        matches = d.rglob(pattern, **kw) if recursive else d.glob(pattern, **kw)
    return sorted((p for p in matches if not any((is_os_metadata(part) for part in p.relative_to(d).parts))))
_PATHLIB_HAS_CASE = sys.version_info >= (3, 12)

def _glob_by_name(d: Path, pattern: str, recursive: bool, case_sensitive: bool) -> list[Path]:
    if '/' in pattern or '\\' in pattern:
        raise ValueError(f'pattern {pattern!r} has a folder part; only a file-name pattern is supported')
    match = (lambda n: fnmatch.fnmatchcase(n, pattern)) if case_sensitive else lambda n: fnmatch.fnmatchcase(n.casefold(), pattern.casefold())
    return [p for p in (d.rglob('*') if recursive else d.glob('*')) if match(p.name)]

def atomic_csv(df, dest: Path) -> None:
    dest = Path(dest)
    tmp = dest.with_suffix(dest.suffix + '.tmp')
    df.to_csv(tmp, index=False, encoding='utf-8', lineterminator='\n')
    tmp.replace(dest)

def atomic_text(text: str, dest: Path) -> None:
    dest = Path(dest)
    tmp = dest.with_suffix(dest.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(dest)

def reroot_clip_path(recorded: str | Path, clips_dir: str | Path, stem: str, suffix: str='.npy', *, must_exist: bool=True) -> Path:
    clips_dir = Path(clips_dir)
    rec = Path(str(recorded))
    want = f'{stem}{suffix}'
    tail = (clips_dir.parent.name, clips_dir.name, want)
    if (rec.parent.parent.name, rec.parent.name, rec.name) != tail:
        raise ValueError(f"recorded audio_file {str(recorded)!r} does not end in {'/'.join(tail)}: the index row and the clip directory disagree about which audio clip {stem!r} is. Re-cut rather than guess.")
    path = clips_dir / want
    if must_exist and (not path.is_file()):
        raise FileNotFoundError(f'clip {stem!r} is indexed but {path} does not exist')
    return path.resolve()

def get_project_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / 'pyproject.toml').exists():
            return parent
    raise FileNotFoundError('Could not find project root (no pyproject.toml found)')

def load_paths(config_dir: str | Path | None=None) -> dict[str, Path]:
    root = get_project_root()
    if config_dir is None:
        config_dir = root / 'configs'
    raw = load_config(Path(config_dir) / 'paths.yaml')
    local = Path(config_dir) / 'paths.local.yaml'
    if local.exists():
        raw = {**raw, **(load_config(local) or {})}
    resolved: dict[str, Path] = {}
    for key, value in raw.items():
        p = Path(value).expanduser()
        resolved[key] = p if p.is_absolute() else root / p
    return resolved

def load_analysis_config(config_dir: str | Path | None=None) -> dict:
    root = get_project_root()
    if config_dir is None:
        config_dir = root / 'configs'
    return load_config(Path(config_dir) / 'analysis.yaml')

def session_base(path: str | float | None) -> str | None:
    if pd.isna(path):
        return None
    base = Path(str(path)).name
    base = re.sub('_2_daq\\.h5$', '', base)
    base = re.sub('_daq\\.h5$', '', base)
    return base

def derive_fly_keys(fly_paths: pd.Series, setups: pd.Series) -> pd.DataFrame:
    session_id = fly_paths.map(session_base)
    setups = setups.reindex(fly_paths.index)
    fly_id = pd.Series([None if pd.isna(sid) or pd.isna(st) else f'{sid}#setup{int(st)}' for sid, st in zip(session_id, setups, strict=True)], index=fly_paths.index)
    return pd.DataFrame({'session_id': session_id, 'fly_id': fly_id})

def cluster_block_bootstrap_indices(cluster_ids: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    cluster_ids = np.asarray(cluster_ids)
    labeled_mask = pd.notna(cluster_ids)
    n_dropped = int((~labeled_mask).sum())
    if n_dropped:
        warnings.warn(f'cluster_block_bootstrap_indices: dropped {n_dropped} row(s) with no cluster id ({np.count_nonzero(labeled_mask)} labeled rows kept) before resampling.', stacklevel=2)
    unique_clusters = np.unique(cluster_ids[labeled_mask])
    cluster_to_rows = {c: np.where(cluster_ids == c)[0] for c in unique_clusters}
    out = np.empty(n_boot, dtype=object)
    n_clusters = len(unique_clusters)
    if n_clusters == 0:
        raise ValueError('cluster_block_bootstrap_indices: no labelled clusters to resample')
    if n_clusters == 1:
        warnings.warn('cluster_block_bootstrap_indices: only 1 cluster — every replicate is identical and the resulting CI has zero width (no between-cluster variance is estimable). Report the point value without a bootstrap CI.', stacklevel=2)
    for b in range(n_boot):
        sampled = rng.choice(unique_clusters, size=n_clusters, replace=True)
        out[b] = [cluster_to_rows[c] for c in sampled]
    return out

def get_seeded_rng(seed: int | None=None, config_dir: str | Path | None=None) -> np.random.Generator:
    if seed is None:
        cfg = load_analysis_config(config_dir)
        seed = cfg.get('random_seed')
        if seed is None:
            raise ValueError('random_seed not set in analysis.yaml; pass seed= explicitly or add `random_seed: <int>` to configs/analysis.yaml.')
    return np.random.default_rng(int(seed))

def _apply_normalization(audio: np.ndarray, strategy: NormalizationStrategy) -> np.ndarray:
    if audio.ndim == 2:
        audio = audio - audio.mean(axis=0, keepdims=True)
    else:
        audio = audio - audio.mean()
    if strategy == 'peak':
        peak = float(np.abs(audio).max())
        return audio / peak if peak > 0 else audio
    if strategy == 'rms':
        rms = float(np.sqrt(np.mean(audio ** 2)))
        return audio / rms if rms > 0 else audio
    if strategy == 'global_zscore':
        mu = float(audio.mean())
        sigma = float(audio.std())
        if sigma == 0:
            return audio - mu
        return (audio - mu) / sigma
    raise ValueError(f"normalize must be one of 'peak', 'rms', 'global_zscore'; got {strategy!r}")

def _normalize_int_audio(data: np.ndarray) -> np.ndarray:
    info = np.iinfo(data.dtype)
    if info.min < 0:
        scale = max(abs(info.min), info.max)
        return data.astype(np.float64) / scale
    midpoint = (info.max + 1) // 2
    return (data.astype(np.float64) - midpoint) / midpoint

def load_audio(audio_path: str | Path, channel: int | ChannelStrategy='all', normalize: NormalizationStrategy | None=None) -> tuple[np.ndarray, int]:
    sample_rate, data = wavfile.read(audio_path)
    if np.issubdtype(data.dtype, np.integer):
        data = _normalize_int_audio(data)
    else:
        data = data.astype(np.float64)
    if data.ndim == 1:
        if normalize is not None:
            data = _apply_normalization(data, normalize)
        return (data, sample_rate)
    n_channels = data.shape[1]
    if isinstance(channel, int):
        if not 0 <= channel < n_channels:
            raise IndexError(f'channel={channel} out of range for audio with {n_channels} channels')
        out = data[:, channel]
    elif channel == 'all':
        out = data
    elif channel == 'mean':
        if n_channels > 2:
            warnings.warn(f"load_audio: averaging {n_channels} channels via mean destroys spatial information. Consider channel='max_rms' or an explicit integer index.", stacklevel=2)
        out = data.mean(axis=1)
    elif channel == 'max_rms':
        dropped = ~np.isfinite(data).any(axis=1)
        if dropped.any():
            warnings.warn(f"load_audio(channel='max_rms'): {int(dropped.sum())} row(s) are non-finite on every channel (a dropped acquisition row). They are excised before ranking, but the RETURNED channel still contains them — check for NaN before filtering.", stacklevel=2)
        kept = data[~dropped]
        if kept.shape[0] == 0:
            raise ValueError("channel='max_rms': every row is non-finite on every channel; the audio is empty or entirely invalid.")
        ac = kept - kept.mean(axis=0, keepdims=True)
        rms = np.sqrt(np.mean(ac ** 2, axis=0))
        finite = np.isfinite(rms)
        if not finite.any():
            raise ValueError("channel='max_rms': no channel has a finite RMS once all-channel dropouts are excised, so every remaining channel carries its OWN non-finite samples and none can be called loudest.")
        best = int(np.argmax(np.where(finite, rms, -np.inf)))
        out = data[:, best]
    else:
        raise ValueError(f"channel must be int, 'all', 'mean', or 'max_rms'; got {channel!r}")
    if normalize is not None:
        out = _apply_normalization(out, normalize)
    return (out, sample_rate)

def audio_duration(audio_path: str | Path) -> tuple[float, int]:
    sample_rate, data = wavfile.read(audio_path, mmap=True)
    return (data.shape[0] / sample_rate, sample_rate)
