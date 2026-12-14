"""Write a synthetic DAQ recording (two board files) in the delivered format, for testing QC end to end.

The pair has what QC reads on a real recording: a `/samples` dataset per board, float64 volts with the
~1.87 V pedestal in place, the `analog_chans_in` and `rate` attributes, a `/systemtime` stamp per 1 s
block, and the shared `ai1` sync pattern with board 2 starting `offset` samples after board 1. The
microphones carry independent noise and no song, so the song checks have nothing to score.

Used by the tests and by the packaged app's `--selftest`, which has no real recording to read.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np

from ..rig import load_rig_config

# A session id naming a machine that is not reserved, so QC gives the synthetic recording its full
# report (an id without a machine, or on a reserved one, gets the hardware-only report).
SYNTHETIC_SESSION = "computer_2_localhost-20250101_120000"


def ai1_pattern(n: int, seed: int = 7) -> np.ndarray:
    """An aperiodic pulse train like the rig's sync channel: peaks in a fixed but irregular order.

    The irregularity is what makes a ~100 ms board offset recoverable by cross-correlation.
    """
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    idx = np.cumsum(rng.integers(150, 260, size=n // 150 + 2))
    x[idx[idx < n]] = 1.0
    return x


def write_synthetic_pair(folder: str | Path, name: str = SYNTHETIC_SESSION, seconds: float = 45.0,
                         offset: int = 1100, rig: Mapping | None = None, seed: int = 0,
                         mutate: Callable[[str, np.ndarray, list[str]], None] | None = None
                         ) -> tuple[Path, Path]:
    """Write `<name>_daq.h5` and `<name>_2_daq.h5` into `folder` and return their paths.

    `seconds` must leave room for the sync measurement (two 20 s windows, so at least ~41 s).
    `mutate(board, samples, channel_names)` may edit each board's (n_samples, n_channels) array in
    place before it is written (`board` is "1" or "2"), to inject a fault.
    """
    import h5py

    rig = rig or load_rig_config()
    fs = int(rig["fs_hz"])
    chans = list(rig["analog_chans_in"])
    n = round(seconds * fs)
    rng = np.random.default_rng(seed)
    sync = ai1_pattern(n + abs(offset))
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    t0 = 1_750_000_000.0
    paths = []
    for board, fname, start, t_start in (("1", f"{name}_daq.h5", 0, t0),
                                         ("2", f"{name}_2_daq.h5", offset, t0 + offset / fs)):
        x = 1.87 + 0.02 * rng.standard_normal((n, len(chans)))
        x[:, chans.index("ai1")] = sync[start:start + n]
        if mutate is not None:
            mutate(board, x, chans)
        p = folder / fname
        with h5py.File(p, "w") as f:
            ds = f.create_dataset("samples", data=x)
            ds.attrs["analog_chans_in"] = ",".join(chans)
            ds.attrs["rate"] = fs
            blocks = max(1, n // fs)
            f.create_dataset("systemtime", data=(t_start + np.arange(blocks, dtype=float)).reshape(-1, 1))
        paths.append(p)
    return paths[0], paths[1]
