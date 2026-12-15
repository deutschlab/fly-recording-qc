"""What the morning camera check measures on one camera's movie: pure numpy and scipy, no video reading.

`CameraAccumulator` is fed the decoded grey frames of the read window in file order. It keeps one float
per decoded frame (its mean grey), the previous frame, and the sampled frames: each sampled frame
together with the frame right after it, about 2 x `camera_sample_frames` frames for the planned sample,
and up to 2 x (2 x `camera_sample_frames` + 1) frames for the fallback sample (below). Its `result()`
gives unrounded values (`rounded` rounds them for the report):

- flicker: the coefficient of variation (population SD, ddof 0, over the mean) of the per-frame means of
  the frames after start-up, and start-to-end drift: the mean of the last minus the mean of the first
  `max(1, round(share * count))` of those frames (Python's round, halves to even);
- the share of consecutive decoded frames that are exact copies of the one before, and whether every
  sampled frame is an exact copy of the first;
- on the sampled frames: mean grey; the 1st, 50th and 99th percentiles, each the smallest grey level
  whose cumulative pixel count reaches that percent of all sampled pixels; the share of pixels at 0, at
  255 and at or above `camera_saturated_grey`; the mean of each quadrant of the mean image; the darkest
  sampled frame's mean grey and the largest share of a sampled frame at or above `camera_saturated_grey`;
- two noise estimates, both reported: the neighbouring-frame pair estimate (`noise_from_pairs`) and the
  spread estimate (`noise_from_spread`), and the sharpness of the mean image corrected with the spread
  estimate (`sharpness`).

Positions: with planned positions (from the timestamp rows) those frames are sampled. A second,
fallback sample is always kept as well: every s-th frame, s doubling whenever more than twice
`camera_sample_frames` are held, so it ends spread evenly over whatever was decoded. It is used when
fewer than two planned frames were decoded, and when there is no plan at all.

All settings come from `configs/qc.yaml` through `camera_settings`; a missing key raises.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

# Brightness percentiles reported for each camera.
PERCENTILES = (1, 50, 99)
# Noise gain of the two sharpness kernels on independent pixel noise of variance s2: the sum of
# squared kernel weights. 4-neighbour Laplacian [0 1 0; 1 -4 1; 0 1 0]: 1 + 1 + 1 + 1 + 16 = 20.
# Sobel [1 2 1] x [-1 0 1] in each direction: (1 + 4 + 1) * (1 + 0 + 1) = 12, so 24 for both.
_LAPLACE_NOISE_GAIN = 20
_SOBEL_NOISE_GAIN = 24
# The camera ids the movie names and the timestamp file names (`checks._video_timestamp_files`) share.
CAMERA_IDS = frozenset({"1", "2"})


class FrameSizeChanged(ValueError):
    """A decoded frame does not have the size of the first one."""


class NoFramesDecoded(ValueError):
    """The movie opened but gave no frame."""


@dataclass(frozen=True)
class CameraSettings:
    """The morning camera settings from `configs/qc.yaml`. A limit of None is not set: the measure is
    reported and its check reads `unchecked`."""

    files: Mapping[str, str]
    chambers: Mapping[str, str]
    sample_frames: int
    startup_s: float
    read_s: float
    read_frames_without_timestamps: int
    count_whole_movie: bool
    drift_edge_share: float
    decimals: int
    saturated_grey: int
    frames_tolerance: int | None
    dark_mean_below: float | None
    saturated_share_above: float | None
    focus_laplacian_below: float | None
    focus_tenengrad_below: float | None
    repeated_share_above: float | None
    focus_min_mean_grey: float

    def file_name(self, camera: str, session: str) -> str:
        return self.files[camera].replace("{session}", session)


def _number(qcfg: Mapping, key: str, lo: float, hi: float, *, nullable: bool, whole: bool = False,
            lo_open: bool = False) -> float | None:
    v = qcfg[key]
    if v is None and nullable:
        return None
    ok = (not isinstance(v, bool) and isinstance(v, (int, float)) and bool(np.isfinite(v))
          and (v > lo if lo_open else v >= lo) and v <= hi and (not whole or float(v).is_integer()))
    if not ok:
        kind = "a whole number" if whole else "a number"
        span = f"{'above' if lo_open else 'from'} {lo:g} {'up to' if lo_open else 'to'} {hi:g}"
        raise ValueError(f"qc.yaml {key} is {v!r}; it must be {'null or ' if nullable else ''}{kind} {span}")
    return float(v)


def camera_settings(qcfg: Mapping) -> CameraSettings:
    """Read and check every morning camera key of `qc.yaml`. A missing key raises KeyError; a value out
    of its range raises ValueError naming the key."""
    files = {str(k): str(v) for k, v in dict(qcfg["camera_files"]).items()}
    chambers = {str(k): str(v) for k, v in dict(qcfg["camera_chambers"]).items()}
    if set(files) != CAMERA_IDS or set(chambers) != CAMERA_IDS:
        raise ValueError(f"qc.yaml camera_files {sorted(files)} and camera_chambers {sorted(chambers)} must "
                         f"both name exactly the cameras {sorted(CAMERA_IDS)}: the timestamp files are "
                         "named by these ids")
    for cam, pattern in files.items():
        if pattern.count("{session}") != 1:
            raise ValueError(f"qc.yaml camera_files[{cam!r}] is {pattern!r}; it must hold {{session}} once")
    if len({p.casefold() for p in files.values()}) != len(files):
        raise ValueError("qc.yaml camera_files gives two cameras the same file name")
    whole = qcfg["camera_count_whole_movie"]
    if not isinstance(whole, bool):
        raise TypeError(f"qc.yaml camera_count_whole_movie is {whole!r}; it must be true or false")
    big = float(np.iinfo(np.int32).max)
    tol = _number(qcfg, "camera_frames_vs_timestamps_tolerance", 0, big, nullable=True, whole=True)
    return CameraSettings(
        files=files, chambers=chambers,
        sample_frames=int(_number(qcfg, "camera_sample_frames", 2, big, nullable=False, whole=True)),
        startup_s=float(qcfg["video_startup_s"]),
        read_s=float(_number(qcfg, "camera_read_s", 0, big, nullable=False, lo_open=True)),
        read_frames_without_timestamps=int(_number(qcfg, "camera_read_frames_without_timestamps", 2, big,
                                                   nullable=False, whole=True)),
        count_whole_movie=whole,
        drift_edge_share=float(_number(qcfg, "camera_drift_edge_share", 0, 0.5, nullable=False, lo_open=True)),
        decimals=int(_number(qcfg, "camera_report_decimals", 0, 12, nullable=False, whole=True)),
        saturated_grey=int(_number(qcfg, "camera_saturated_grey", 0, 255, nullable=False, whole=True)),
        frames_tolerance=None if tol is None else int(tol),
        dark_mean_below=_number(qcfg, "camera_dark_mean_below", 0, 255, nullable=True),
        saturated_share_above=_number(qcfg, "camera_saturated_share_above", 0, 1, nullable=True),
        focus_laplacian_below=_number(qcfg, "camera_focus_laplacian_below", 0, big, nullable=True),
        focus_tenengrad_below=_number(qcfg, "camera_focus_tenengrad_below", 0, big, nullable=True),
        repeated_share_above=_number(qcfg, "camera_repeated_frames_share_above", 0, 1, nullable=True),
        focus_min_mean_grey=float(_number(qcfg, "camera_focus_min_mean_grey", 0, 255, nullable=False)))


def sample_positions(first: int, last: int, k: int) -> list[int]:
    """`k` frame indices spread evenly from `first` to `last` (both included), rounded, duplicates
    dropped; empty when `last < first`."""
    if last < first:
        return []
    return sorted({int(x) for x in np.rint(np.linspace(first, last, k))})


def row_at(camera_clock_ns: np.ndarray, seconds: float) -> int:
    """Index of the first timestamp row at least `seconds` after the first row (camera clock, ns); the
    number of rows when no row is that late."""
    t = (np.asarray(camera_clock_ns, dtype=np.float64) - float(camera_clock_ns[0])) / 1e9
    after = np.flatnonzero(t >= seconds)
    return int(after[0]) if after.size else len(t)


startup_row = row_at


def noise_from_pairs(pairs: Sequence[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Per-pixel noise variance estimated from pairs of neighbouring frames (frame p, frame p + 1).

    Reported only. On compressed movies it reads low: an H.264 P-frame copies blocks from the frame before,
    so neighbouring frames share part of their noise and their difference holds less of it.

    For each pair the second frame is scaled to the first frame's mean grey, so a change of overall
    light or gain between the two cancels and the difference d has a spatial mean of 0. Light that
    changes slower than one frame then cancels too. Independent noise of variance s2 per frame
    gives E[d**2] = 2 * s2, so the estimate is the mean over pairs of d**2 / 2."""
    acc = None
    for a, b in pairs:
        fa, fb = a.astype(np.float64), b.astype(np.float64)
        mb = float(fb.mean())
        if mb > 0:
            fb *= float(fa.mean()) / mb
        d = fa - fb
        acc = d * d / 2 if acc is None else acc + d * d / 2
    if acc is None:
        raise ValueError("noise_from_pairs needs at least one pair")
    return acc / len(pairs)


def noise_from_spread(samples: Sequence[np.ndarray]) -> np.ndarray:
    """Per-pixel noise variance from the spread of the sampled frames: each frame is scaled to the common
    mean grey of all samples (so gain changes and flicker cancel), then each pixel's sample variance across
    the frames (ddof 1) is taken. This is the noise that enters the mean image, so the sharpness
    correction uses it. It also holds any scene change between the samples."""
    if len(samples) < 2:
        raise ValueError("noise_from_spread needs at least two frames")
    stack = np.stack([s.astype(np.float64) for s in samples])
    means = stack.reshape(len(samples), -1).mean(axis=1)
    common = float(means.mean())
    scale = np.where(means > 0, common / np.where(means > 0, means, 1.0), 1.0)
    return (stack * scale[:, None, None]).var(axis=0, ddof=1)


def sharpness(mean_img: np.ndarray, noise_var: float | None, n: int) -> dict:
    """Sharpness of a temporal mean image, each measure divided by its mean grey squared.

    `mean_img` is the mean of `n` frames and `noise_var` the mean over interior pixels of the noise
    variance per frame (`noise_from_spread`). Independent noise of variance s2 per frame leaves
    s2 / n in the mean image, and a linear filter multiplies that by the sum of its squared weights. So,
    on the interior pixels (no edge padding):

        laplacian = (var(laplace(M)) - 20 * s2 / n) / mean(M)**2
        tenengrad = (mean(sobel_x(M)**2 + sobel_y(M)**2) - 24 * s2 / n) / mean(M)**2

    The division makes both unchanged by a gain (every pixel times one factor). `*_raw` are the values
    before the noise term is removed and `*_noise_share` the part it removed. With `noise_var` None the
    corrected values are None. Every value is None when the image has no interior or a mean grey of 0.
    """
    m = np.asarray(mean_img, dtype=np.float64)
    mu = float(m.mean()) if m.size else 0.0
    keys = ("laplacian", "tenengrad", "laplacian_raw", "tenengrad_raw", "laplacian_noise_share",
            "tenengrad_noise_share")
    if m.ndim != 2 or min(m.shape) < 3 or mu <= 0:
        return dict.fromkeys(keys)
    inner = (slice(1, -1), slice(1, -1))
    lap = ndimage.laplace(m)[inner]
    gx, gy = ndimage.sobel(m, axis=1)[inner], ndimage.sobel(m, axis=0)[inner]
    lap_raw = float(lap.var())
    ten_raw = float(np.mean(gx * gx + gy * gy))
    out: dict = {"laplacian_raw": lap_raw / mu**2, "tenengrad_raw": ten_raw / mu**2}
    if noise_var is None:
        return {**dict.fromkeys(keys), **out}
    lap_noise = _LAPLACE_NOISE_GAIN * noise_var / n
    ten_noise = _SOBEL_NOISE_GAIN * noise_var / n
    return {**out, "laplacian": (lap_raw - lap_noise) / mu**2, "tenengrad": (ten_raw - ten_noise) / mu**2,
            "laplacian_noise_share": lap_noise / lap_raw if lap_raw > 0 else None,
            "tenengrad_noise_share": ten_noise / ten_raw if ten_raw > 0 else None}


def percentile_from_hist(hist: np.ndarray, q: float) -> int:
    """The smallest grey level whose cumulative count reaches q percent of all pixels."""
    cdf = np.cumsum(hist)
    need = q / 100.0 * int(cdf[-1])
    return int(np.searchsorted(cdf, need, side="left"))


def rounded(measures: Mapping, decimals: int) -> dict:
    """`measures` with every float rounded to `decimals` (nested dicts too). Refuses a non-finite value."""
    def r(v):
        if isinstance(v, dict):
            return {k: r(x) for k, x in v.items()}
        if isinstance(v, float):
            if not np.isfinite(v):
                raise ValueError(f"a camera measure is not finite ({v})")
            return round(v, decimals)
        return v
    return {k: r(v) for k, v in measures.items()}


class CameraAccumulator:
    """Running measures over one movie's decoded frames, fed in file order (`add`).

    `planned` are the sample positions from the timestamp rows, or None without a usable timestamp file.
    `first_used` is the first frame after start-up (flicker and drift use frames from there on)."""

    def __init__(self, planned: Sequence[int] | None, first_used: int, sample_frames: int) -> None:
        self.planned = None if planned is None else frozenset(int(p) for p in planned)
        self.first_used = int(first_used)
        self.sample_frames = int(sample_frames)
        self.n = 0
        self.shape: tuple[int, ...] | None = None
        self.means: list[float] = []
        self.identical_consecutive = 0
        self.all_mono = True
        self._prev: np.ndarray | None = None
        self._planned_frames: dict[int, list[np.ndarray]] = {}
        self._stride = 1
        self._fallback: dict[int, list[np.ndarray]] = {}

    def add(self, grey: np.ndarray, mono: bool) -> None:
        if grey.dtype != np.uint8 or grey.ndim != 2:
            raise ValueError(f"a frame must be 2-D uint8 grey; got {grey.dtype} {grey.shape}")
        if self.shape is None:
            self.shape = grey.shape
        elif grey.shape != self.shape:
            raise FrameSizeChanged(f"frame {self.n} is {grey.shape[1]} x {grey.shape[0]} pixels; the first "
                                   f"frame was {self.shape[1]} x {self.shape[0]}")
        self.all_mono &= bool(mono)
        self.means.append(float(grey.mean()))
        if self._prev is not None and np.array_equal(grey, self._prev):
            self.identical_consecutive += 1
        frame = grey.copy()
        self._prev = frame
        i = self.n
        for store in (self._planned_frames, self._fallback):
            if i - 1 in store and len(store[i - 1]) == 1:
                store[i - 1].append(frame)
        if self.planned is not None and i in self.planned:
            self._planned_frames[i] = [frame]
        if i % self._stride == 0:
            self._fallback[i] = [frame]
            if len(self._fallback) > 2 * self.sample_frames:
                self._stride *= 2
                self._fallback = {p: v for p, v in self._fallback.items() if p % self._stride == 0}
        self.n += 1

    def _chosen(self) -> tuple[dict[int, list[np.ndarray]], str]:
        if self.planned is not None and len(self._planned_frames) >= 2:
            return self._planned_frames, "planned"
        keys = sorted(self._fallback)
        if len(keys) > self.sample_frames:
            keys = [keys[int(j)] for j in sorted({int(x) for x in np.rint(np.linspace(0, len(keys) - 1,
                                                                                       self.sample_frames))})]
        return {p: self._fallback[p] for p in keys}, ("decoded" if self.planned is None else "fallback")

    def result(self, drift_edge_share: float, saturated_grey: int) -> dict:
        """Every measure, unrounded. Raises NoFramesDecoded when no frame was decoded."""
        if self.n == 0:
            raise NoFramesDecoded("no frame was decoded")
        chosen, source = self._chosen()
        positions = sorted(chosen)
        samples = [chosen[p][0] for p in positions]
        pairs = [(v[0], v[1]) for v in (chosen[p] for p in positions) if len(v) == 2]
        k = len(samples)
        out: dict = {
            "frames_decoded": self.n,
            "width": int(self.shape[1]) if self.shape else None,
            "height": int(self.shape[0]) if self.shape else None,
            "mono": self.all_mono,
            "identical_consecutive": self.identical_consecutive,
            "identical_consecutive_share": self.identical_consecutive / (self.n - 1) if self.n > 1 else None,
            "all_consecutive_identical": self.n >= 2 and self.identical_consecutive == self.n - 1,
            "positions_source": source,
            "sampled_positions": positions,
            "frames_sampled": k,
            "samples_without_next_frame": k - len(pairs),
            "samples_identical": (all(np.array_equal(s, samples[0]) for s in samples[1:]) if k >= 2 else None),
        }
        if self.first_used < self.n:
            used = np.asarray(self.means[self.first_used:], dtype=np.float64)
            mu = float(used.mean())
            edge = max(1, round(drift_edge_share * used.size))
            out.update({"frames_for_flicker": int(used.size),
                        "frame_mean_cv": float(used.std()) / mu if mu > 0 else None,
                        "drift_grey": float(used[-edge:].mean() - used[:edge].mean()),
                        "flicker_note": ""})
        else:
            out.update({"frames_for_flicker": 0, "frame_mean_cv": None, "drift_grey": None,
                        "flicker_note": "no frame after start-up was decoded"})
        hist = np.zeros(256, dtype=np.int64)
        means, sat_shares = [], []
        for s in samples:
            counts = np.bincount(s.ravel(), minlength=256)
            hist += counts
            means.append(float(s.mean()))
            sat_shares.append(int(counts[saturated_grey:].sum()) / s.size)
        total = int(hist.sum())
        levels = np.arange(256, dtype=np.float64)
        mean_img = np.mean(np.stack(samples).astype(np.float64), axis=0)
        h, w = mean_img.shape
        quads = {"upper_left": mean_img[: h // 2, : w // 2], "upper_right": mean_img[: h // 2, w // 2:],
                 "lower_left": mean_img[h // 2:, : w // 2], "lower_right": mean_img[h // 2:, w // 2:]}
        out.update({
            "mean_grey": float((levels * hist).sum()) / total,
            **{f"p{q}": percentile_from_hist(hist, q) for q in PERCENTILES},
            "share_at_0": int(hist[0]) / total,
            "share_at_255": int(hist[255]) / total,
            "saturated_grey": saturated_grey,
            "share_at_or_above_saturated_grey": int(hist[saturated_grey:].sum()) / total,
            "quadrant_mean_grey": {q: (float(v.mean()) if v.size else None) for q, v in quads.items()},
            "darkest_sampled_frame_mean": min(means),
            "most_saturated_sampled_frame_share": max(sat_shares),
        })
        def interior(v: np.ndarray) -> float:
            return float(v[1:-1, 1:-1].mean()) if min(v.shape) >= 3 else float(v.mean())

        out.update(dict.fromkeys(("noise_var_pairs", "noise_median_std_pairs", "noise_var_spread",
                                  "noise_median_std_spread")))
        if pairs:
            var = noise_from_pairs(pairs)
            out["noise_var_pairs"], out["noise_median_std_pairs"] = interior(var), float(np.median(np.sqrt(var)))
        if k >= 2:
            var = noise_from_spread(samples)
            out["noise_var_spread"], out["noise_median_std_spread"] = interior(var), float(np.median(np.sqrt(var)))
        out["noise_pairs"] = len(pairs)
        out.update(sharpness(mean_img, out["noise_var_spread"], k))
        return out
