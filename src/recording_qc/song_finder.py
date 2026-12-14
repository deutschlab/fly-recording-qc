# Copied from the lab's song-segmentation code by scripts/vendor.py: the same code, with comments
# and docstrings removed and a few error messages reworded. Do not edit here.
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import percentile_filter, uniform_filter1d
from scipy.signal import butter, decimate, find_peaks, sosfiltfilt
from .corpus import session_group_key
from .io import get_project_root, load_config
from .provenance import config_sha, module_sha
from .rig import load_rig_config
FINDER_CODE_SHA = module_sha(__file__)
_PULSE_COLS = ['filename', 'setup', 'channel', 'rangeStart', 'rangeEnd', 'pulse_sine', 'label_status', 'duration_s', 'consensus_active_ms', 'snr_x', 'n_peaks', 'n_in_train_ipis', 'in_train_frac', 'sine_ratio', 'n_live_mics', 'live_mask', 'live_basis', 'snr_peak_x', 'consensus_boards', 'n_vote_mics', 'vote_mask', 'vote_mask_any', 'n_vote_mics_any', 'consensus_boards_min', 'single_board_frac', 'group_key', 'median_ipi_ms', 'finder_sha', 'finder_code_sha', 'seed']
_SINE_COLS = ['filename', 'setup', 'channel', 'rangeStart', 'rangeEnd', 'pulse_sine', 'label_status', 'duration_s', 'eff_duration_ms', 'resid_x', 'resid_x_strict', 'strict_overlap_frac', 'n_live_mics', 'live_mask', 'live_basis', 'vote_mask', 'vote_mask_any', 'group_key', 'finder_sha', 'finder_code_sha', 'seed']
FINDER_DIAGNOSTIC_COLS = ('in_train_frac', 'live_mask', 'live_basis', 'n_live_mics', 'snr_peak_x', 'consensus_boards', 'n_vote_mics', 'vote_mask', 'vote_mask_any', 'n_vote_mics_any', 'consensus_boards_min', 'single_board_frac', 'group_key')
MASK_COLS = ('live_mask', 'vote_mask', 'vote_mask_any', 'live_mask_pulse', 'live_mask_sine')

def _board_span_stats(vote: np.ndarray, boards: np.ndarray, need: int) -> tuple[int, float, int]:
    idx = np.flatnonzero(vote.sum(axis=0) >= int(need))
    counts = [int(np.unique(boards[np.flatnonzero(vote[:, t])]).size) for t in idx]
    if not counts:
        return (0, 0.0, 0)
    return (int(min(counts)), float(np.mean([c == 1 for c in counts])), len(counts))

def _span_mean(x, active, s: int, e: int) -> float:
    a = np.asarray(active[s:e], dtype=bool)
    seg = np.asarray(x[s:e], dtype=float)
    return float(seg[a].mean()) if a.any() else float(seg.mean())

def read_finder_csv(path):
    import pandas as _pd
    head = _pd.read_csv(path, nrows=0)
    return _pd.read_csv(path, dtype={c: str for c in MASK_COLS if c in head.columns})

def load_song_finder_config(config_dir: str | Path | None=None) -> dict:
    if config_dir is None:
        config_dir = get_project_root() / 'configs'
    return load_config(Path(config_dir) / 'song_finder.yaml')

def _bandpass(x: np.ndarray, band: tuple[float, float], fs: int) -> np.ndarray:
    sos = butter(4, band, btype='band', fs=fs, output='sos')
    padlen = 3 * (2 * len(sos) + 1 - min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum())))
    if x.shape[-1] <= padlen:
        raise ValueError(f'segment of {x.shape[-1]} samples is too short to zero-phase band-pass {band} Hz (needs > {padlen}); a chunk should carry its ±1 s pad — check the cut')
    return sosfiltfilt(sos, x, axis=-1)

def _rolling_rms(x: np.ndarray, win: int) -> np.ndarray:
    return np.sqrt(np.maximum(uniform_filter1d(x ** 2, win, axis=-1, mode='nearest'), 0.0))

def _pct_rank(count: int, pct: float) -> int:
    return min(count - 1, max(0, int(round(pct / 100.0 * (count + 1))) - 1))

def _rolling_floor(env: np.ndarray, win: int, pct: float, n_coarse: int=300) -> np.ndarray:
    n = env.shape[1]
    step = max(1, win // max(3, int(n_coarse)))
    size = max(3, int(round(win / step)))
    fine = env[:, ::step]
    m = fine.shape[1]
    rank = _pct_rank(size, pct)
    coarse = percentile_filter(fine, percentile=100.0 * (rank + 0.5) / size, size=(1, size), mode='nearest')
    lo_ext, hi_ext = (size // 2, size - 1 - size // 2)
    edges = sorted(set(range(min(lo_ext, m))) | set(range(max(0, m - hi_ext), m)))
    for j in edges:
        w = fine[:, max(0, j - lo_ext):min(m, j + hi_ext + 1)]
        r = _pct_rank(w.shape[1], pct)
        coarse[:, j] = np.partition(w, r, axis=1)[:, r]
    at = np.arange(m) * step
    grid = np.arange(n)
    return np.stack([np.interp(grid, at, coarse[c]) for c in range(coarse.shape[0])])

def _peaks_prominence_then_separation(env: np.ndarray, distance: int, prominence: float) -> np.ndarray:
    cand, _ = find_peaks(env, prominence=prominence)
    if cand.size == 0:
        return cand.astype(int)
    kept: list[int] = []
    for i in np.argsort(-env[cand], kind='stable'):
        p = int(cand[i])
        if all((abs(p - k) >= distance for k in kept)):
            kept.append(p)
    return np.sort(np.asarray(kept, dtype=int))

def _hysteresis(above_hi: np.ndarray, above_lo: np.ndarray) -> np.ndarray:
    n = above_lo.shape[-1]
    pinned = above_hi | ~above_lo
    state_here = above_hi
    last = np.maximum.accumulate(np.where(pinned, np.arange(n), -1))
    out = np.zeros(n, dtype=bool)
    seen = last >= 0
    out[seen] = state_here[last[seen]]
    return out

def _mask_to_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.view(np.int8), [0]]))
    starts, ends = (np.flatnonzero(d == 1), np.flatnonzero(d == -1))
    return list(zip(starts.tolist(), ends.tolist()))

def _merge_runs(runs: list[tuple[int, int]], gap: int) -> list[tuple[int, int]]:
    if not runs:
        return []
    merged = [list(runs[0])]
    for s, e in runs[1:]:
        if s - merged[-1][1] < gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]

def _decimate(setup_data: np.ndarray, f: int) -> np.ndarray:
    x = np.asarray(setup_data, dtype=float)
    finite = np.isfinite(x)
    total = np.where(finite, x, 0.0).sum(axis=-1, keepdims=True)
    n_finite = finite.sum(axis=-1, keepdims=True)
    x = x - np.divide(total, n_finite, out=np.zeros_like(total), where=n_finite > 0)
    return decimate(x, f, ftype='fir', axis=-1) if f > 1 else x

def _fs_dec(fs: int, f: int) -> int:
    if fs % f != 0:
        raise ValueError(f'decimate_factor {f} does not divide fs {fs}; fs_dec would be non-integer and every ms-to-sample conversion below would silently drift')
    return fs // f

def _edge_ok(rs: int, re: int, n_orig: int, pad: int) -> bool:
    return rs - 1 - pad >= 0 and re + pad <= n_orig
_LIVE_FLOOR_FRAC = 1e-06

def _live_channels(floor: np.ndarray) -> np.ndarray:
    med = np.median(floor, axis=1)
    finite = np.isfinite(med)
    if not finite.any():
        return finite
    return finite & (med > _LIVE_FLOOR_FRAC * float(np.nanmax(med[finite])))

def _channel_boards(setup: int, rig: dict | None=None) -> list[int]:
    if rig is None:
        rig = load_rig_config()
    side = 'left' if int(setup) % 2 else 'right'
    return [int(board) for board, _col in rig['channel_map'][side]]

def _pulse_consensus_mask(dec, fs_dec, cfg):
    b, env, fl, p = (cfg['bands'], cfg['envelope'], cfg['floor'], cfg['pulse'])
    if p['exit_k'] > p['enter_k']:
        raise ValueError(f"pulse.exit_k ({p['exit_k']}) must be <= pulse.enter_k ({p['enter_k']}) for the hysteresis invariant to hold")
    w_rms = max(1, int(round(env['detect_rms_ms'] / 1000 * fs_dec)))
    w_thump = max(1, int(round(env['thump_rms_ms'] / 1000 * fs_dec)))
    w_floor = max(3, int(round(fl['window_s'] * fs_dec)))
    pulse_bp = _bandpass(dec, tuple(b['pulse_hz']), fs_dec)
    pulse_rms = _rolling_rms(pulse_bp, w_rms)
    thump_rms = _rolling_rms(_bandpass(dec, tuple(b['thump_ref_hz']), fs_dec), w_thump)
    floor = _rolling_floor(pulse_rms, w_floor, fl['percentile'], int(fl['n_coarse']))
    live = _live_channels(floor)
    n_live, need = (int(live.sum()), int(p['consensus_mics']))
    floor_live = int(p['min_live_mics'])
    if floor_live < need:
        raise ValueError(f'pulse.min_live_mics ({floor_live}) is below pulse.consensus_mics ({need}); a chamber could then pass the liveness floor with too few mics to satisfy the vote at all')
    if n_live and n_live < floor_live:
        raise ValueError(f"only {n_live} of {live.size} mics have a usable noise floor, fewer than pulse.min_live_mics ({floor_live}); the consensus vote would silently degrade to {n_live}-mic agreement — check the chamber's wiring before trusting its candidates")
    not_thump = pulse_rms > p['thump_ratio_min'] * np.maximum(thump_rms, 1e-12)
    per_ch = np.zeros(pulse_rms.shape, dtype=bool)
    for c in range(pulse_rms.shape[0]):
        if not live[c]:
            continue
        hi = (pulse_rms[c] > p['enter_k'] * floor[c]) & not_thump[c]
        lo = (pulse_rms[c] > p['exit_k'] * floor[c]) & not_thump[c]
        per_ch[c] = _hysteresis(hi, lo)
    consensus = per_ch.sum(axis=0) >= need
    return (consensus, pulse_rms, floor, pulse_bp, per_ch, live)

def _pulse_peaks(seg_bp: np.ndarray, fs: int, cfg: dict) -> np.ndarray:
    p = cfg['pulse']
    smooth = max(1, int(round(cfg['envelope']['pulse_smooth_ms'] / 1000 * fs)))
    dist = max(1, int(round(p['peak_min_separation_ms'] / 1000 * fs)))
    env = uniform_filter1d(np.abs(seg_bp), smooth)
    prom = max(p['ipi_peak_prominence_frac'] * np.sqrt(np.mean(seg_bp ** 2)), p['peak_prominence_noise_k'] * float(np.percentile(env, cfg['floor']['percentile'])))
    return _peaks_prominence_then_separation(env, dist, prom)

def _in_train_ipis(pk: np.ndarray, fs: int, cfg: dict) -> np.ndarray:
    p = cfg['pulse']
    if np.asarray(pk).size < 2:
        return np.array([])
    gaps = np.diff(np.asarray(pk)) / fs * 1000
    return gaps[(gaps >= p['ipi_min_distance_ms']) & (gaps <= p['ipi_max_ms'])]

def find_pulse_bouts(setup_data, fs, setup, recording, cfg=None):
    if cfg is None:
        cfg = load_song_finder_config()
    f = int(cfg['decimate_factor'])
    fs_dec = _fs_dec(fs, f)
    n_orig = setup_data.shape[1]
    pad = int(round(load_rig_config()['chunk_pad_s'] * fs))
    sha, seed = (config_sha(cfg), cfg['seed'])
    dec = _decimate(setup_data, f)
    consensus, pulse_rms, floor, pulse_bp, per_ch, live = _pulse_consensus_mask(dec, fs_dec, cfg)
    sine_bp_rms = _rolling_rms(_bandpass(dec, tuple(cfg['bands']['sine_hz']), fs_dec), max(1, int(round(cfg['envelope']['detect_rms_ms'] / 1000 * fs_dec))))
    seg, p = (cfg['segment'], cfg['pulse'])
    runs = _merge_runs(_mask_to_runs(consensus), int(round(seg['merge_gap_s'] * fs_dec)))
    runs = [(s, e) for s, e in runs if e - s >= int(round(p['min_duration_ms'] / 1000 * fs_dec))]
    runs = _merge_runs(runs, int(round(seg['pad_overlap_merge_s'] * fs_dec)))
    boards = np.asarray(_channel_boards(setup), dtype=int)
    live_str = ''.join(('1' if v else '0' for v in live))
    group = session_group_key(str(recording))
    rows = []
    for s, e in runs:
        rs, re = (s * f + 1, e * f + 1)
        if not _edge_ok(rs, re, n_orig, pad):
            continue
        act = consensus[s:e]
        act_n = int(act.sum())
        if not act.any():
            act = np.ones(e - s, dtype=bool)
        lvl = pulse_rms[:, s:e][:, act].mean(axis=1)
        flr = np.maximum(floor[:, s:e].mean(axis=1), 1e-12)
        ratio = lvl / flr
        score = np.where(live & np.isfinite(ratio), ratio, -np.inf)
        if not np.any(score > -np.inf):
            continue
        ch = int(np.nanargmax(score))
        snr = float(score[ch])
        snr_peak = float(np.max(pulse_rms[ch, s:e]) / flr[ch])
        vote = per_ch[:, s:e]
        t_vote = int(np.argmax(vote.sum(axis=0)))
        voters = np.flatnonzero(vote[:, t_vote])
        n_boards = int(np.unique(boards[voters]).size)
        n_vote = int(voters.size)
        any_vote = vote.any(axis=1)
        voters_any = np.flatnonzero(any_vote)
        boards_min, single_board_frac, n_admit = _board_span_stats(vote, boards, int(cfg['pulse']['consensus_mics']))
        if n_admit != act_n:
            raise AssertionError(f'board statistics counted {n_admit} admitting samples but this candidate was segmented on {act_n}; pulse.consensus_mics was read inconsistently')
        vote_str = ''.join(('1' if i in set(voters.tolist()) else '0' for i in range(per_ch.shape[0])))
        vote_any_str = ''.join(('1' if b else '0' for b in any_vote))
        pk = _pulse_peaks(pulse_bp[ch, s:e], fs_dec, cfg)
        ipis = _in_train_ipis(pk, fs_dec, cfg)
        if pk.size < int(p['min_pulses']) or ipis.size < int(p['min_in_train_ipis']):
            continue
        median_ipi = float(np.median(ipis)) if ipis.size else np.nan
        rows.append({'filename': str(recording), 'setup': setup, 'channel': ch + 1, 'rangeStart': rs, 'rangeEnd': re, 'pulse_sine': 'pulse', 'label_status': 'provisional_pulse', 'duration_s': round((e - s) / fs_dec, 3), 'snr_x': round(snr, 2), 'consensus_active_ms': round(act_n / fs_dec * 1000, 1), 'n_peaks': int(pk.size), 'n_in_train_ipis': int(ipis.size), 'in_train_frac': round(float(ipis.size) / (pk.size - 1), 3) if pk.size > 1 else np.nan, 'sine_ratio': round(float(sine_bp_rms[ch, s:e].mean() / max(pulse_rms[ch, s:e].mean(), 1e-12)), 2), 'n_live_mics': int(live.sum()), 'live_mask': live_str, 'live_basis': 'pulse_band', 'snr_peak_x': round(snr_peak, 2), 'consensus_boards': n_boards, 'n_vote_mics': n_vote, 'vote_mask': vote_str, 'vote_mask_any': vote_any_str, 'n_vote_mics_any': int(voters_any.size), 'consensus_boards_min': boards_min, 'single_board_frac': round(single_board_frac, 3), 'group_key': group, 'median_ipi_ms': round(median_ipi, 1) if np.isfinite(median_ipi) else np.nan, 'finder_sha': sha, 'finder_code_sha': FINDER_CODE_SHA, 'seed': seed})
    out = pd.DataFrame(rows, columns=_PULSE_COLS)
    out.attrs['liveness'] = {'n_live_mics_pulse': int(live.sum()), 'live_mask_pulse': ''.join(('1' if b else '0' for b in live))}
    return out

def sine_evidence(data9, fs, cfg, clip: bool=True):
    b = cfg['bands']
    w = max(1, int(round(cfg['envelope']['rolling_rms_ms'] / 1000 * fs)))
    e150 = _rolling_rms(_bandpass(data9, tuple(b['sine_hz']), fs), w)
    refs = [_rolling_rms(_bandpass(data9, tuple(rb), fs), w) for rb in b['mains_ref_hz']]
    resid = np.empty_like(e150)
    for c in range(data9.shape[0]):
        design = np.column_stack([r[c] for r in refs] + [np.ones(e150.shape[1])])
        coef, *_ = np.linalg.lstsq(design, e150[c], rcond=None)
        resid[c] = e150[c] - design @ coef
    return np.clip(resid, 0.0, None) if clip else resid

def find_sine_bouts(setup_data, fs, setup, recording, cfg=None, pulse_ranges_dec=None):
    if cfg is None:
        cfg = load_song_finder_config()
    f = int(cfg['decimate_factor'])
    fs_dec = _fs_dec(fs, f)
    n_orig = setup_data.shape[1]
    pad = int(round(load_rig_config()['chunk_pad_s'] * fs))
    sha, seed = (config_sha(cfg), cfg['seed'])
    dec = _decimate(setup_data, f)
    resid = sine_evidence(dec, fs_dec, cfg, clip=False)
    w_env = max(1, int(round(cfg['envelope']['rolling_rms_ms'] / 1000 * fs_dec)))
    band_env = _rolling_rms(_bandpass(dec, tuple(cfg['bands']['sine_hz']), fs_dec), w_env)
    band_floor = _rolling_floor(band_env, int(round(cfg['floor']['window_s'] * fs_dec)), cfg['floor']['percentile'], int(cfg['floor']['n_coarse']))
    live = _live_channels(band_floor)
    _sine_liveness = {'n_live_mics_sine': int(live.sum()), 'live_mask_sine': ''.join(('1' if b else '0' for b in live))}
    if not live.any():
        out = pd.DataFrame(columns=_SINE_COLS)
        out.attrs['liveness'] = _sine_liveness
        return out
    r_live = resid[live]
    fused = np.clip(r_live.max(axis=0) - np.median(r_live, axis=0), 0.0, None)
    fl, si = (cfg['floor'], cfg['sine'])
    floor = _rolling_floor(fused[None, :], int(round(fl['window_s'] * fs_dec)), fl['percentile'], int(fl['n_coarse']))[0]
    scale = float(np.median(fused))
    thr_strict = floor + si['residual_k'] * scale
    thr = thr_strict
    if pulse_ranges_dec:
        relax = np.zeros(dec.shape[1], dtype=bool)
        nb = int(round(si['neighborhood_s'] * fs_dec))
        for s, e in pulse_ranges_dec:
            relax[max(0, s - nb):min(dec.shape[1], e + nb)] = True
        thr = np.where(relax, floor + si['residual_k'] * si['neighborhood_relax'] * scale, thr_strict)
    mask = (fused > thr) & (scale > 0)
    strict_mask = (fused > thr_strict) & (scale > 0)
    seg = cfg['segment']
    w_sine = max(1, int(round(cfg['envelope']['rolling_rms_ms'] / 1000 * fs_dec)))
    min_sine = int(round(si['min_duration_ms'] / 1000 * fs_dec))

    def _runs_of(m):
        r = [(a, b) for a, b in _mask_to_runs(m) if b - a - w_sine >= min_sine]
        r = _merge_runs(r, int(round(seg['merge_gap_s'] * fs_dec)))
        return _merge_runs(r, int(round(seg['pad_overlap_merge_s'] * fs_dec)))
    runs = _runs_of(mask)
    strict_runs = _runs_of(strict_mask)
    strict_cover = np.zeros(dec.shape[1], dtype=bool)
    for a, b in strict_runs:
        strict_cover[a:b] = True
    live_str = ''.join(('1' if v else '0' for v in live))
    group = session_group_key(str(recording))
    rows = []
    for s, e in runs:
        rs, re = (s * f + 1, e * f + 1)
        if not _edge_ok(rs, re, n_orig, pad):
            continue
        sc_floor = np.maximum(band_floor[:, s:e].mean(axis=1), 1e-12)
        sc = np.where(live, np.clip(resid, 0.0, None)[:, s:e].mean(axis=1) / sc_floor, -np.inf)
        if not np.any(np.isfinite(sc) & (sc > -np.inf)):
            continue
        ch = int(np.nanargmax(np.where(np.isfinite(sc), sc, -np.inf)))
        rows.append({'filename': str(recording), 'setup': setup, 'channel': ch + 1, 'rangeStart': rs, 'rangeEnd': re, 'pulse_sine': 'sine', 'label_status': 'provisional_sine', 'duration_s': round((e - s) / fs_dec, 3), 'eff_duration_ms': round(max(0.0, e - s - w_sine) / fs_dec * 1000, 1), 'resid_x': round(float(_span_mean(fused, mask, s, e) / max(float(np.mean(thr[s:e])), 1e-12)), 2), 'resid_x_strict': round(float(_span_mean(fused, mask, s, e) / max(float(np.mean(thr_strict[s:e])), 1e-12)), 2), 'strict_overlap_frac': round(float(strict_cover[s:e].mean()), 3), 'n_live_mics': int(live.sum()), 'live_mask': live_str, 'vote_mask': '0' * int(dec.shape[0]), 'vote_mask_any': '0' * int(dec.shape[0]), 'live_basis': 'sine_band', 'group_key': group, 'finder_sha': sha, 'finder_code_sha': FINDER_CODE_SHA, 'seed': seed})
    out = pd.DataFrame(rows, columns=_SINE_COLS)
    out.attrs['liveness'] = _sine_liveness
    return out

def find_song(setup_data, fs, setup, recording, cfg=None):
    if cfg is None:
        cfg = load_song_finder_config()
    f = int(cfg['decimate_factor'])
    pulse = find_pulse_bouts(setup_data, fs, setup, recording, cfg)
    pr_dec = [((int(rs) - 1) // f, (int(re) - 1) // f) for rs, re in zip(pulse['rangeStart'], pulse['rangeEnd'])]
    sine = find_sine_bouts(setup_data, fs, setup, recording, cfg, pulse_ranges_dec=pr_dec)
    out = pd.concat([pulse, sine], ignore_index=True)
    out.attrs['liveness'] = {**pulse.attrs.get('liveness', {}), **sine.attrs.get('liveness', {})}
    return out

def select_song_channel(audio: np.ndarray, song_type: str, fs: int, cfg: dict | None=None, window: tuple[int, int] | None=None) -> int:
    if cfg is None:
        cfg = load_song_finder_config()
    if song_type == 'pulse':
        w = max(1, int(round(cfg['envelope']['rolling_rms_ms'] / 1000 * fs)))
        score = _rolling_rms(_bandpass(audio, tuple(cfg['bands']['pulse_hz']), fs), w)
    elif song_type == 'sine':
        score = sine_evidence(audio, fs, cfg)
    else:
        raise ValueError(f"song_type must be 'pulse' or 'sine'; got {song_type!r}")
    lo, hi = (0, audio.shape[1]) if window is None else window
    m = score[:, lo:hi].mean(axis=1)
    if not np.any(np.isfinite(m)):
        raise ValueError('every channel scored non-finite for song_type=%r; a constant or dead input makes the rolling RMS non-finite, and np.argmax would SELECT that channel as the loudest' % song_type)
    return int(np.nanargmax(np.where(np.isfinite(m), m, -np.inf)))

def select_annotation_channel(audio: np.ndarray, fs: int, cfg: dict | None=None) -> int:
    if cfg is None:
        cfg = load_song_finder_config()
    ac = cfg['annotation_channel']
    if not ac['hi_percentile'] > ac['lo_percentile']:
        raise ValueError(f"annotation_channel.hi_percentile ({ac['hi_percentile']}) must exceed lo_percentile ({ac['lo_percentile']}): reversed, the ratio inverts and the argmax returns the channel with the LEAST contrast, which is a plausible-looking wrong answer rather than an error")
    w = max(1, int(round(ac['rms_ms'] / 1000 * fs)))
    env = _rolling_rms(_bandpass(audio, tuple(cfg['bands']['pulse_hz']), fs), w)
    hi = np.percentile(env, ac['hi_percentile'], axis=1)
    lo = np.percentile(env, ac['lo_percentile'], axis=1)
    usable = np.isfinite(hi) & np.isfinite(lo) & (lo > _LIVE_FLOOR_FRAC * float(np.nanmax(np.where(np.isfinite(lo), lo, -np.inf))))
    ratio = np.where(usable, hi / np.where(usable, lo, 1.0), -np.inf)
    if not np.any(usable):
        raise ValueError('every channel scored non-finite or had a collapsed floor; a constant or dead input cannot be ranked by an own-floor ratio, and argmax would SELECT it')
    return int(np.nanargmax(ratio))

def raw_band_channel(audio: np.ndarray, band: tuple[float, float], fs: int, window: tuple[int, int] | None=None) -> int:
    lo, hi = (0, audio.shape[1]) if window is None else window
    rms = np.sqrt((_bandpass(audio, tuple(band), fs)[:, lo:hi] ** 2).mean(axis=1))
    if not np.any(np.isfinite(rms)):
        raise ValueError('every channel scored non-finite band RMS; check for a dead/constant input')
    return int(np.nanargmax(np.where(np.isfinite(rms), rms, -np.inf)))

def pulse_onsets_in_chunk(audio: np.ndarray, fs: int, channel: int, cfg: dict | None=None, window: tuple[int, int] | None=None) -> np.ndarray:
    if cfg is None:
        cfg = load_song_finder_config()
    lo, hi = (0, audio.shape[1]) if window is None else window
    bp = _bandpass(audio[channel], tuple(cfg['bands']['pulse_hz']), fs)
    return _pulse_peaks(bp[lo:hi], fs, cfg) + lo

def peak_onset_quality(onsets: np.ndarray, fs: int, cfg: dict | None=None) -> dict:
    if cfg is None:
        cfg = load_song_finder_config()
    g = cfg['peak_label_guard']
    lo_band, hi_band = cfg['acceptance']['ipi_band_ms']
    onsets = np.sort(np.asarray(onsets, dtype=np.float64))
    n = int(onsets.size)
    if n == 0:
        return {'n_onsets': 0, 'n_ipi': 0, 'ipi_in_band_frac': float('nan'), 'ok': False, 'reason': 'no_onsets'}
    all_gaps = np.diff(onsets) / fs * 1000
    in_band = (all_gaps >= lo_band) & (all_gaps <= hi_band)
    if all_gaps.size == 0:
        return {'n_onsets': n, 'n_ipi': 0, 'ipi_in_band_frac': float('nan'), 'ok': True, 'reason': 'too_few_to_judge'}
    touching = np.zeros(n, dtype=bool)
    touching[:-1] |= in_band
    touching[1:] |= in_band
    frac = float(touching.mean())
    if all_gaps.size >= int(g['min_ipis_to_gate']) and frac < float(g['min_ipi_in_band_frac']):
        return {'n_onsets': n, 'n_ipi': int(in_band.sum()), 'ipi_in_band_frac': round(frac, 3), 'ok': False, 'reason': 'incoherent_ipi'}
    return {'n_onsets': n, 'n_ipi': int(in_band.sum()), 'ipi_in_band_frac': round(frac, 3), 'ok': True, 'reason': 'ok'}
