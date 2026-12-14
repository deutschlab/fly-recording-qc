# Copied from the lab's song-segmentation code by scripts/vendor.py: the same code, with comments
# and docstrings removed and a few error messages reworded. Do not edit here.
from __future__ import annotations
import re
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path
import h5py
import numpy as np
from scipy import signal
import pandas as pd
from .io import get_project_root, load_config
_DAQ1_SUFFIX = '_daq.h5'
_DAQ2_SUFFIX = '_2_daq.h5'

def load_rig_config(config_dir: str | Path | None=None) -> dict:
    root = get_project_root()
    if config_dir is None:
        config_dir = root / 'configs'
    return load_config(Path(config_dir) / 'rig.yaml')

def setup_side(setup: int) -> str:
    return 'left' if int(setup) % 2 == 1 else 'right'

def mic_positions(side: str, rig: Mapping | None=None) -> list[tuple[str, int, int]]:
    if rig is None:
        rig = load_rig_config()
    if side not in ('left', 'right'):
        raise ValueError(f"side must be 'left' or 'right'; got {side!r}")
    names = rig['position_names']
    cmap = rig['channel_map'][side]
    if len(names) != len(cmap):
        raise ValueError(f'rig.yaml position_names ({len(names)}) and channel_map[{side}] ({len(cmap)}) have different lengths')
    return [(str(name), int(daq), int(col)) for name, (daq, col) in zip(names, cmap)]

def daq_pair_paths(path: str | Path) -> tuple[Path, Path]:
    p = Path(path)
    name = p.name
    if name.endswith(_DAQ2_SUFFIX):
        stem = name[:-len(_DAQ2_SUFFIX)]
        return (p.parent / f'{stem}{_DAQ1_SUFFIX}', p)
    if name.endswith(_DAQ1_SUFFIX):
        stem = name[:-len(_DAQ1_SUFFIX)]
        return (p, p.parent / f'{stem}{_DAQ2_SUFFIX}')
    raise ValueError(f'{name!r} is not a DAQ file (expected a name ending in {_DAQ1_SUFFIX!r} or {_DAQ2_SUFFIX!r})')

def _parse_analog_chans_in(attr: object) -> list[str]:
    raw = attr.encode() if isinstance(attr, str) else bytes(attr)
    return [m.decode() for m in re.findall(b'ai\\d+', raw)]

def _parse_rate(attr: object) -> int | None:
    if isinstance(attr, bytes):
        attr = attr.decode(errors='ignore')
    try:
        rate = int(round(float(attr)))
    except (TypeError, ValueError):
        return None
    return rate if rate > 0 else None

def channel_order_status(path, rig: dict | None=None) -> str:
    with h5py.File(path, 'r') as f:
        if 'samples' not in f:
            raise KeyError(f"{Path(path).name} has no '/samples' dataset (keys: {list(f.keys())})")
        chans_attr = f['samples'].attrs.get('analog_chans_in')
    if chans_attr is None:
        return 'absent'
    expected = (rig if rig is not None else load_rig_config()).get('analog_chans_in')
    found = _parse_analog_chans_in(chans_attr)
    if not expected or not found:
        return 'unparseable'
    if list(found) != list(expected):
        return 'mismatch'
    return 'verified'

def read_daq_samples(path: str | Path, rig: Mapping | None=None) -> np.ndarray:
    with h5py.File(path, 'r') as f:
        if 'samples' not in f:
            raise KeyError(f"{Path(path).name} has no '/samples' dataset (keys: {list(f.keys())})")
        ds = f['samples']
        if ds.dtype.kind != 'f' or ds.dtype.itemsize != 8:
            raise ValueError(f"{Path(path).name}: '/samples' is {ds.dtype}, not float64 volts; refusing to read it, because every threshold and model scale assumes float64")
        data = np.asarray(ds, dtype=np.float64)
        chans_attr = ds.attrs.get('analog_chans_in')
        rate_attr = ds.attrs.get('rate')
    if data.ndim != 2:
        raise ValueError(f"{Path(path).name} '/samples' is not 2-D (shape {data.shape})")
    if data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError(f"{Path(path).name} '/samples' has an empty axis (shape {data.shape})")
    if data.shape[0] == data.shape[1]:
        raise ValueError(f"{Path(path).name} '/samples' is square {data.shape}; cannot infer the channel axis by size")
    if data.shape[0] > data.shape[1]:
        data = data.T
    if data.shape[0] > 64:
        raise ValueError(f"{Path(path).name} '/samples' has {data.shape[0]} channels after orienting (shape {data.shape}); a DAQ board has ~9-11, so the channel axis could not be inferred safely")
    rig_cfg = None
    if chans_attr is not None or rate_attr is not None:
        rig_cfg = rig if rig is not None else load_rig_config()
    if chans_attr is not None:
        expected = rig_cfg.get('analog_chans_in')
        found = _parse_analog_chans_in(chans_attr)
        if expected and found and (list(found) != list(expected)):
            raise ValueError(f"{Path(path).name} '/samples' analog_chans_in {found} does not match the expected order in rig.yaml {list(expected)}; the column order the positional channel_map assumes has changed — refusing to reconstruct with a possibly-swapped mic identity")
    if rate_attr is not None:
        expected_fs = rig_cfg.get('fs_hz')
        found_fs = _parse_rate(rate_attr)
        if expected_fs is not None and found_fs is None:
            raise ValueError(f"{Path(path).name} '/samples' has an unreadable `rate` attribute ({rate_attr!r}); every band edge and ms->sample conversion downstream assumes rig.yaml fs_hz {int(expected_fs)} — refusing to read at an assumed rate")
        if expected_fs is not None and found_fs != int(expected_fs):
            raise ValueError(f"{Path(path).name} '/samples' records rate {found_fs} Hz but rig.yaml declares fs_hz {int(expected_fs)}; every band edge, envelope window and ms->sample conversion in the pipeline is taken from the config, so reading this file would rescale every one of them — refusing to read at an assumed rate")
    return data

def read_board_start_offset(daq1_path: str | Path, daq2_path: str | Path, rig: Mapping | None=None) -> int:
    if rig is None:
        rig = load_rig_config()

    def _t0(path: str | Path) -> float:
        with h5py.File(path, 'r') as f:
            if 'systemtime' not in f:
                raise KeyError(f"{Path(path).name} has no '/systemtime' dataset; cannot measure the board start offset (needed to align the two boards)")
            return float(f['systemtime'][0, 0])
    off = int(round((_t0(daq2_path) - _t0(daq1_path)) * int(rig['fs_hz'])))
    bound = int(rig.get('max_board_offset_samples', 5000))
    if abs(off) > bound:
        raise ValueError(f"measured board start offset {off} samples (~{off / int(rig['fs_hz']):.2f} s) exceeds max_board_offset_samples {bound}; the systemtime stamps look wrong — refusing to align on it")
    return off

def _ai1_lag(a: np.ndarray, b: np.ndarray, max_lag: int) -> tuple[int, float]:
    a = np.asarray(a, dtype=np.float64) - float(np.mean(a))
    b = np.asarray(b, dtype=np.float64) - float(np.mean(b))
    corr = signal.correlate(a, b, mode='full', method='fft')
    lags = np.arange(-(len(b) - 1), len(a))
    keep = np.abs(lags) <= int(max_lag)
    window = corr[keep]
    best = int(lags[keep][int(np.argmax(window))])
    ref = float(np.percentile(np.abs(window), 98))
    if not ref > 0:
        raise ValueError('ai1 correlation is identically zero (a constant/dead sync channel); cannot measure board sync from it')
    return (best, float(window.max()) / ref)

def measure_board_sync(daq1_path: str | Path, daq2_path: str | Path, rig: Mapping | None=None, window_s: float=20.0) -> dict:
    if rig is None:
        rig = load_rig_config()
    fs = int(rig['fs_hz'])
    expected = list(rig['analog_chans_in'])
    col = expected.index('ai1')
    max_lag = int(rig.get('max_board_offset_samples', 5000))
    n_win = int(round(window_s * fs))
    sync_cfg = dict(rig.get('board_sync', {}))

    def _open(path: str | Path):
        f = h5py.File(path, 'r')
        ds = f['samples']
        got = list(_parse_analog_chans_in(ds.attrs['analog_chans_in'])) if 'analog_chans_in' in ds.attrs else None
        if got is not None and got != expected:
            f.close()
            raise ValueError(f'{Path(path).name}: analog_chans_in is {got}, expected {expected}; refusing to read ai1 from a reordered file')
        if ds.ndim != 2 or ds.shape[0] < ds.shape[1]:
            f.close()
            raise ValueError(f'{Path(path).name}: samples is {ds.shape}, expected samples-first (n_samples, n_channels)')
        return (f, ds)
    f1, ds1 = _open(daq1_path)
    f2, ds2 = _open(daq2_path)
    try:
        n1, n2 = (ds1.shape[0], ds2.shape[0])

        def _read(ds, lo: int, n: int) -> np.ndarray:
            x = ds[lo:lo + n, col].astype(np.float64)
            if len(x) < n:
                raise ValueError(f'ai1 window [{lo}, {lo + n}) runs past the end of a board ({len(x)} of {n} samples); the boards are shorter than expected')
            return x
        end_lo = max(n_win, min(n1, n2) - n_win - max_lag)
        lag0, sharp0 = _ai1_lag(_read(ds1, 0, n_win), _read(ds2, 0, n_win), max_lag)
        lag1, sharp1 = _ai1_lag(_read(ds1, end_lo, n_win), _read(ds2, end_lo, n_win), max_lag)
    finally:
        f1.close()
        f2.close()
    span = float(end_lo)
    drift_ppm = float((lag1 - lag0) / span * 1000000.0) if span > 0 else 0.0
    centre0 = n_win / 2.0
    offset_at_zero = lag0 - drift_ppm * 1e-06 * centre0
    floor = float(sync_cfg['min_ai1_sharpness'])
    if min(sharp0, sharp1) < floor:
        raise ValueError(f'ai1 did not lock: sharpness {sharp0:.2f}/{sharp1:.2f} below board_sync.min_ai1_sharpness={floor}. A flat peak returns a confident WRONG lag, so this is refused rather than used.')
    max_ppm = float(sync_cfg['max_abs_drift_ppm'])
    if abs(drift_ppm) > max_ppm:
        raise ValueError(f'measured drift {drift_ppm:.1f} ppm exceeds board_sync.max_abs_drift_ppm={max_ppm}; the ai1 lock or the board pairing looks wrong.')
    return {'offset_samples': int(round(offset_at_zero)), 'offset_samples_exact': float(offset_at_zero), 'drift_ppm': drift_ppm, 'lag_start': int(lag0), 'lag_end': int(lag1), 'lag_start_centre_samples': float(centre0), 'lag_end_centre_samples': float(end_lo + centre0), 'span_samples': int(span), 'sharpness_start': float(sharp0), 'sharpness_end': float(sharp1)}

def reconstruct_setup(daq1: np.ndarray, daq2: np.ndarray, side: str, rig: Mapping | None=None, board_offset: int=0, drift_ppm: float=0.0, t0_samples: int | None=None, t0_board2_samples: int | None=None) -> np.ndarray:
    if rig is None:
        rig = load_rig_config()
    if side not in ('left', 'right'):
        raise ValueError(f"side must be 'left' or 'right'; got {side!r}")
    channel_map = rig['channel_map'][side]
    off = int(board_offset)
    off1, off2 = (off, 0) if off >= 0 else (0, -off)
    n1, n2 = (daq1.shape[1], daq2.shape[1])
    tol = int(rig.get('max_board_desync_samples', 10))
    fs = int(rig.get('fs_hz', 0))
    if fs <= 0:
        raise ValueError('rig config has no positive fs_hz; cannot check board-length consistency')
    max_tail = int(round(float(rig.get('max_board_tail_diff_s', 1.0)) * fs))
    lead2 = 0 if t0_board2_samples is None else int(t0_samples or 0) - int(t0_board2_samples)
    delta = abs(n1 - (n2 - lead2))
    whole_seconds = round(delta / fs) * fs
    if whole_seconds > max_tail or abs(delta - whole_seconds) > tol:
        raise ValueError(f"the two DAQ boards differ in length by {delta} samples, not explained by a whole-second etho tail (<= {rig.get('max_board_tail_diff_s', 1.0)} s) within {tol} samples of jitter; one board looks truncated or corrupt — refusing to reconstruct.")
    n = min(n1 - off1, n2 - off2 - max(lead2, 0))
    if n <= 0:
        raise ValueError(f'board_offset {off} leaves no overlap between the two boards (lengths {n1}, {n2}); the measured start offset is implausibly large.')
    drift = float(drift_ppm)
    src2 = None
    if drift:
        if t0_samples is None:
            raise ValueError('reconstruct_setup needs t0_samples when drift_ppm is nonzero: the drift correction depends on absolute position in the recording, so a slab read from the middle keeps drift_ppm*1e-6*t0 of the lag if it claims to start at 0. Pass 0 for a whole-recording read, or the file index the arrays start at.')
        if not np.issubdtype((out_dtype := np.result_type(daq1, daq2)), np.floating):
            raise ValueError(f'drift correction interpolates, which needs a float output; the boards are {out_dtype}. Read them as float64 (read_daq_samples does) -- assigning interpolated values into an integer array would truncate the board-2 channels only, silently.')
        t0 = float(t0_samples)
        t0b = float(t0_samples if t0_board2_samples is None else t0_board2_samples)
        edge_tol = 1.0
        rate = 1.0 - drift * 1e-06
        if rate <= 0.0:
            raise ValueError(f"drift_ppm={drift} makes board 2's clock rate {rate:.6f}: at 1e6 ppm it has stopped and beyond that it runs backwards, so there is no sample mapping to resample onto. Two DAQ clocks differ by a few ppm — this is a failed lock, not a measurement.")
        a0 = (t0 + off1) * rate - off - t0b
        n_fit = int(np.floor((n2 - 1 + edge_tol - a0) / rate)) + 1
        if n_fit < n:
            trim_cap = int((rig if rig is not None else load_rig_config())['max_board_offset_samples'])
            if n - n_fit > trim_cap:
                raise ValueError(f'drift_ppm={drift} over {n} samples from t0={t0:.0f} reaches {n - n_fit} samples past the end of board 2, more than the {trim_cap} samples of overlap (max_board_offset_samples) this may cost. The drift rate and the board lengths are inconsistent — refusing to resample on it.')
            n = n_fit
        if n <= 0:
            raise ValueError(f"board_offset={off} with drift_ppm={drift} from t0={t0:.0f} maps every board-1 sample outside board 2's 0..{n2 - 1}: the two boards do not overlap under this geometry.")
        j = t0 + off1 + np.arange(n, dtype=np.float64)
        src2 = j - (off + drift * 1e-06 * j) - t0b
        if src2.min() < -edge_tol or src2.max() > n2 - 1 + edge_tol:
            raise ValueError(f'drift_ppm={drift} pushes the board-2 read outside the array ([{src2.min():.1f}, {src2.max():.1f}] against 0..{n2 - 1}); board 2 must be read from an earlier origin for this span — `reconstruct_setup_slab` computes that lead via `board2_lead_samples`.')
        np.clip(src2, 0.0, float(n2 - 1), out=src2)
    out = np.empty((len(channel_map), n), dtype=np.result_type(daq1, daq2))
    grid2 = np.arange(n2, dtype=np.float64) if src2 is not None else None
    for position, (daq, channel) in enumerate(channel_map):
        if int(daq) == 1:
            out[position] = daq1[int(channel) - 1, off1:off1 + n]
        elif src2 is None:
            out[position] = daq2[int(channel) - 1, off2:off2 + n]
        else:
            out[position] = np.interp(src2, grid2, daq2[int(channel) - 1])
    return out

def reconstruct_setup_from_files(daq_path: str | Path, setup: int, rig: Mapping | None=None, reader: Callable[[str | Path], np.ndarray]=read_daq_samples) -> np.ndarray:
    if rig is None:
        rig = load_rig_config()
    daq1_path, daq2_path = daq_pair_paths(daq_path)
    sync = board_sync_for_files(daq1_path, daq2_path, rig)
    return reconstruct_setup(reader(daq1_path), reader(daq2_path), setup_side(setup), rig, sync['offset_samples'], sync['drift_ppm'], t0_samples=0)

def board2_lead_samples(drift_ppm: float, t0_samples: int, board_offset: int) -> int:
    return int(np.ceil(max(float(drift_ppm), 0.0) * 1e-06 * (int(t0_samples) + max(int(board_offset), 0)))) + 1

def reconstruct_setup_slab(daq1_path: str | Path, daq2_path: str | Path, side: str, rig: Mapping, lo: int, n: int, sync: Mapping, trail_pad: int | None=None) -> np.ndarray:
    drift = float(sync.get('drift_ppm', 0.0))
    off = int(sync['offset_samples'])
    trail = int(rig['max_board_offset_samples']) if trail_pad is None else int(trail_pad)
    lead2 = board2_lead_samples(drift, lo, off) if drift else 0
    lo2 = max(0, int(lo) - lead2)
    lead2 = int(lo) - lo2
    expected = list(rig['analog_chans_in'])

    def _span(path, a: int, b: int) -> np.ndarray:
        with h5py.File(path, 'r') as f:
            ds = f['samples']
            got = list(_parse_analog_chans_in(ds.attrs['analog_chans_in'])) if 'analog_chans_in' in ds.attrs else None
            if got is not None and got != expected:
                raise ValueError(f'{Path(path).name}: analog_chans_in {got} != expected {expected}')
            if ds.ndim != 2 or ds.shape[1] != len(expected):
                raise ValueError(f'{Path(path).name}: /samples is {ds.shape}, expected samples-major with {len(expected)} channel columns')
            return ds[a:b, :].T.astype(np.float64)
    hi = int(lo) + int(n) + trail
    out = reconstruct_setup(_span(daq1_path, int(lo), hi), _span(daq2_path, lo2, hi), side, rig, off, drift, t0_samples=int(lo), t0_board2_samples=lo2)
    if out.shape[1] < n:
        raise ValueError(f'slab at {lo} yielded {out.shape[1]} of {n} samples; the read ran past the end of a board')
    return out[:, :n]

def board_sync_for_files(daq1_path: str | Path, daq2_path: str | Path, rig: Mapping | None=None) -> dict:
    if rig is None:
        rig = load_rig_config()
    cfg = dict(rig.get('board_sync', {}))
    source = str(cfg['offset_source'])
    if source not in ('ai1', 'systemtime'):
        raise ValueError(f"board_sync.offset_source must be 'ai1' or 'systemtime'; got {source!r}")
    correct_drift = bool(cfg['correct_drift'])
    if source == 'systemtime':
        if correct_drift:
            raise ValueError("board_sync sets correct_drift with offset_source: systemtime. The drift is measured from ai1, and systemtime's offset is wrong by tens of samples, which is comparable to the drift being corrected. Set offset_source: ai1.")
        return {'offset_samples': int(read_board_start_offset(daq1_path, daq2_path, rig)), 'drift_ppm': 0.0, 'offset_source': 'systemtime'}
    sync = measure_board_sync(daq1_path, daq2_path, rig)
    off_ai1 = int(sync['offset_samples'])
    off_sys = int(read_board_start_offset(daq1_path, daq2_path, rig))
    bound = int(rig['max_board_offset_samples'])
    if abs(off_sys - off_ai1) > bound:
        raise ValueError(f"{Path(daq1_path).name} / {Path(daq2_path).name}: ai1 locks at {off_ai1} samples but the two files' systemtime stamps are {off_sys} samples apart, a disagreement of {off_sys - off_ai1} against a bound of {bound}. ai1 is a constant pattern and locks against any recording, so this says the two files are not from the same recording.")
    return {'offset_samples': int(sync['offset_samples']), 'systemtime_minus_ai1_samples': off_sys - off_ai1, 'drift_ppm': float(sync['drift_ppm']) if correct_drift else 0.0, 'offset_source': 'ai1', 'drift_corrected': correct_drift, 'span_samples': int(sync['span_samples']), 'sharpness_start': sync['sharpness_start'], 'sharpness_end': sync['sharpness_end']}

def _pad_samples(rig: Mapping, pad_s: float | None) -> int:
    return int(round((rig['chunk_pad_s'] if pad_s is None else pad_s) * int(rig['fs_hz'])))

def _chunk_start_index(range_start: int, pad: int, coords_one_based: bool) -> int:
    start_incl = int(range_start) - pad
    return start_incl - 1 if coords_one_based else start_incl

def extract_labeled_chunk(setup_data: np.ndarray, range_start: int, range_end: int, rig: Mapping | None=None, pad_s: float | None=None, coords_one_based: bool=True) -> np.ndarray:
    if rig is None:
        rig = load_rig_config()
    pad = _pad_samples(rig, pad_s)
    lo = _chunk_start_index(range_start, pad, coords_one_based)
    end_incl = int(range_end) + pad
    hi = end_incl if coords_one_based else end_incl + 1
    n = setup_data.shape[1]
    if lo < 0 or hi > n:
        raise ValueError(f"padded range [{lo}:{hi}] (pad={pad}) falls outside the recording (n_samples={n}); the labeled range plus {(pad_s if pad_s is not None else rig['chunk_pad_s'])} s of spares does not fit — check the coordinates and pad")
    return setup_data[:, lo:hi]

def parse_onset_samples(samples: str | float) -> np.ndarray:
    if isinstance(samples, str):
        return np.array([float(t) for t in re.findall('\\d+\\.?\\d*', samples)], dtype=np.float64)
    if samples is None or (isinstance(samples, float) and np.isnan(samples)):
        return np.empty(0, dtype=np.float64)
    return np.asarray([float(samples)], dtype=np.float64)

def onset_to_chunk_local(onsets: np.ndarray, range_start: int, rig: Mapping | None=None, pad_s: float | None=None, coords_one_based: bool=True) -> np.ndarray:
    if rig is None:
        rig = load_rig_config()
    pad = _pad_samples(rig, pad_s)
    lo = _chunk_start_index(range_start, pad, coords_one_based)
    o = np.asarray(onsets, dtype=np.float64)
    if coords_one_based:
        o = o - 1
    return o - lo

def labeled_chunk_onsets(samples: str | float, range_start: int, range_end: int, rig: Mapping | None=None, pad_s: float | None=None, coords_one_based: bool=True) -> np.ndarray:
    onsets = parse_onset_samples(samples)
    if onsets.size:
        onsets = onsets[(onsets >= range_start) & (onsets <= range_end)]
    local = onset_to_chunk_local(onsets, range_start, rig=rig, pad_s=pad_s, coords_one_based=coords_one_based)
    return np.unique(np.round(local).astype(np.int64))

def _resolve_recording(filename: str, recordings_root: str | Path | None) -> Path:
    p = Path(filename)
    if p.is_absolute():
        return p
    if recordings_root is not None:
        return Path(recordings_root) / p.name
    return p

def build_corpus(metadata: pd.DataFrame, rig: Mapping | None=None, recordings_root: str | Path | None=None, reader: Callable[[str | Path], np.ndarray]=read_daq_samples, accept: Callable[[pd.Series, np.ndarray], bool] | None=None, offset_reader: Callable[..., int]=read_board_start_offset) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    if rig is None:
        rig = load_rig_config()
    required = {'filename', 'setup', 'rangeStart', 'rangeEnd'}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f'metadata is missing required columns: {sorted(missing)}')
    meta = metadata.copy()
    meta['filename'] = meta['filename'].ffill()
    if meta['filename'].isna().any():
        raise ValueError('metadata has rows with no filename and no preceding row to inherit from')
    labeled = meta['rangeStart'].notna() & meta['rangeEnd'].notna()
    n_dropped = int((~labeled).sum())
    if n_dropped:
        warnings.warn(f'build_corpus: dropped {n_dropped} of {len(meta)} metadata row(s) with no labeled rangeStart/rangeEnd (file-boundary rows, matching the MATLAB collector)', stacklevel=2)
    meta = meta[labeled].reset_index(drop=True)
    if meta.empty:
        raise ValueError('metadata has no rows with a labeled rangeStart/rangeEnd')
    if recordings_root is not None:
        by_base: dict[str, set[str]] = {}
        for fn in meta['filename'].astype(str):
            by_base.setdefault(Path(fn).name, set()).add(fn)
        clashes = {b: sorted(v) for b, v in by_base.items() if len(v) > 1}
        if clashes:
            raise ValueError(f'recordings_root resolves filenames by basename, but these basenames map to multiple distinct metadata filenames (they would load the same file): {clashes}')
    read_cache: dict[str, np.ndarray] = {}
    setup_cache: dict[str, np.ndarray] = {}

    def cached_read(path: Path) -> np.ndarray:
        return read_cache.setdefault(str(path), reader(path))
    chunks: list[np.ndarray] = []
    kept_rows: list[int] = []
    for idx, row in meta.iterrows():
        recording = _resolve_recording(str(row['filename']), recordings_root)
        daq1_path, daq2_path = daq_pair_paths(recording)
        side = setup_side(row['setup'])
        cache_key = f'{daq1_path}#{side}'
        if cache_key not in setup_cache:
            offset = offset_reader(daq1_path, daq2_path, rig)
            setup_cache[cache_key] = reconstruct_setup(cached_read(daq1_path), cached_read(daq2_path), side, rig, offset)
        chunk = extract_labeled_chunk(setup_cache[cache_key], row['rangeStart'], row['rangeEnd'], rig)
        if accept is not None and (not accept(row, chunk)):
            continue
        chunks.append(chunk)
        kept_rows.append(idx)
    if not chunks:
        raise ValueError('no chunks were accepted; the corpus would be empty')
    sound_for_das = np.concatenate(chunks, axis=1)
    ends_of_chunks = np.cumsum([c.shape[1] for c in chunks]).astype(np.int64)
    accepted = meta.loc[kept_rows].reset_index(drop=True)
    return (sound_for_das, ends_of_chunks, accepted)
