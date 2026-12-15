"""Write synthetic recordings for testing QC end to end: a DAQ pair (two board files) in the delivered
format, and an uncompressed camera movie.

The pair has what QC reads on a real recording: a `/samples` dataset per board, float64 volts with the
~1.87 V pedestal in place, the `analog_chans_in` and `rate` attributes, a `/systemtime` stamp per 1 s
block, and the shared `ai1` sync pattern with board 2 starting `offset` samples after board 1. The
microphones carry independent noise and no song, so the song checks have nothing to score.

Used by the tests and by the packaged app's `--selftest`, which has no real recording to read.
"""

from __future__ import annotations

import struct
from collections.abc import Callable, Iterable, Mapping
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


def _avi_chunk(fourcc: bytes, payload: bytes) -> bytes:
    """One RIFF chunk: four-character code, little-endian size, payload, padded to an even length."""
    return fourcc + struct.pack("<I", len(payload)) + payload + (b"\0" if len(payload) % 2 else b"")


def _avi_list(kind: bytes, body: bytes) -> bytes:
    return b"LIST" + struct.pack("<I", len(body) + 4) + kind + body


def _dib_rows(frame: np.ndarray) -> bytes:
    """One frame as 24-bit BI_RGB DIB pixel data: B, G, R bytes per pixel, rows bottom-up, each row
    padded to a multiple of 4 bytes."""
    bgr = np.repeat(frame[:, :, None], 3, axis=2) if frame.ndim == 2 else frame
    h, w = bgr.shape[:2]
    stride = (w * 3 + 3) // 4 * 4
    out = np.zeros((h, stride), dtype=np.uint8)
    out[:, : w * 3] = bgr[::-1].reshape(h, w * 3)
    return out.tobytes()


def write_synthetic_avi(path: str | Path, frames: Iterable[np.ndarray], fps: int = 30) -> Path:
    """Write an uncompressed AVI (24-bit BI_RGB, no codec) of `frames` to `path` and return it.

    Each frame is an 8-bit array, (height, width) grey or (height, width, 3) in B, G, R order; all
    must have the same shape. The file is built byte by byte with numpy and struct, so the same frames
    always give the same bytes and a decoder must return them exactly. `fps` only fills the header.
    """
    data = [np.ascontiguousarray(f) for f in frames]
    if not data:
        raise ValueError("write_synthetic_avi needs at least one frame")
    shape = data[0].shape
    for f in data:
        if f.dtype != np.uint8 or f.shape != shape or f.ndim not in (2, 3) or (f.ndim == 3 and f.shape[2] != 3):
            raise ValueError(f"every frame must be uint8 with one shape (H, W) or (H, W, 3); got {f.dtype} {f.shape}")
    h, w = shape[:2]
    stride = (w * 3 + 3) // 4 * 4
    size = stride * h
    n = len(data)
    avih = struct.pack("<10I4I", 1_000_000 // fps, size * fps, 0, 0x10, n, 0, 1, size, w, h, 0, 0, 0, 0)
    strh = struct.pack("<4s4sIHHIIIIIIII4h", b"vids", b"DIB ", 0, 0, 0, 0, 1, fps, 0, n, size,
                       0xFFFFFFFF, 0, 0, 0, w, h)
    strf = struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0, size, 0, 0, 0, 0)
    hdrl = _avi_list(b"hdrl", _avi_chunk(b"avih", avih)
                     + _avi_list(b"strl", _avi_chunk(b"strh", strh) + _avi_chunk(b"strf", strf)))
    movi_body, index, offset = [], [], 4      # idx1 offsets count from the 'movi' code
    for f in data:
        chunk = _avi_chunk(b"00db", _dib_rows(f))
        index.append(struct.pack("<4sIII", b"00db", 0x10, offset, size))
        movi_body.append(chunk)
        offset += len(chunk)
    body = b"AVI " + hdrl + _avi_list(b"movi", b"".join(movi_body)) + _avi_chunk(b"idx1", b"".join(index))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path
