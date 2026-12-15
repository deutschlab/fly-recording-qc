"""Read a camera movie frame by frame, in order, as 8-bit grey images. The one module that imports cv2.

Only the morning camera check reaches this module; no fly recording's video is ever opened. A movie is
opened with OpenCV's FFmpeg backend and read strictly in order (`grab` then `retrieve`), never by
seeking. Frames are streamed: only the current one is in memory, and the caller may stop reading at any
frame, or go on with `count`, which grabs the remaining frames without converting them.

A `grab` that fails ends the loop exactly as the end of the file does: OpenCV does not tell the two
apart. A movie cut short therefore reads as a shorter movie, and only the comparison of decoded frames
with the camera's timestamp rows (`morning`) catches it. A `retrieve` that fails after a successful
`grab` raises `VideoReadError`.

Grey is one formula for every frame, the ITU-R BT.601 luma weights in integer arithmetic:
`(299 R + 587 G + 114 B + 500) // 1000`. The weights sum to 1000, so a frame whose three planes are
equal (a mono camera) comes back exactly as its one plane, so for such a frame that plane is returned
directly (the same result, without the arithmetic). Whether the planes were equal is reported for every
frame.

The header's frame rate and frame count are read as information only. No decision uses them: the
number of frames is what was decoded, and frame timing comes from the camera's timestamp file.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import cv2
import numpy as np

# ITU-R BT.601 luma weights, scaled to integers that sum to LUMA_SCALE.
_LUMA_R, _LUMA_G, _LUMA_B, LUMA_SCALE = 299, 587, 114, 1000


class VideoReadError(RuntimeError):
    """The movie cannot be opened with the FFmpeg backend, or a frame fails to decode partway through."""


@dataclass(frozen=True)
class VideoHeader:
    """What the opened movie says about itself. `header_fps` and `header_frames` are information only."""

    fourcc: str
    width: int
    height: int
    header_fps: float
    header_frames: int


def decoder_info() -> dict:
    """The OpenCV version and the FFmpeg libraries it was built with, for the report's provenance."""
    build = cv2.getBuildInformation()
    libs = re.findall(r"^\s*(avcodec|avformat|avutil|swscale):\s*YES \(([^)]*)\)", build, flags=re.MULTILINE)
    return {"opencv": str(cv2.__version__),
            "ffmpeg": ", ".join(f"{name} {ver}" for name, ver in libs) or "not found in the build information"}


def grey_from_bgr(frame: np.ndarray) -> tuple[np.ndarray, bool]:
    """(8-bit grey image, whether the B, G and R planes were equal) for one decoded H x W x 3 frame."""
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise VideoReadError(f"a decoded frame has shape {frame.shape} and type {frame.dtype}; "
                             "expected height x width x 3, 8-bit")
    mono = bool(np.array_equal(frame[:, :, 0], frame[:, :, 1]) and np.array_equal(frame[:, :, 1], frame[:, :, 2]))
    if mono:
        return np.ascontiguousarray(frame[:, :, 0]), True
    b, g, r = (frame[:, :, i].astype(np.uint32) for i in range(3))
    grey = ((_LUMA_R * r + _LUMA_G * g + _LUMA_B * b + LUMA_SCALE // 2) // LUMA_SCALE).astype(np.uint8)
    return grey, False


def _fourcc(code: float) -> str:
    n = int(code)
    text = "".join(chr((n >> (8 * i)) & 0xFF) for i in range(4))
    return text if text.isprintable() else f"0x{n:08x}"


class VideoStream:
    """An open movie. Use as a context manager; iterate to get (grey frame, planes equal) in file order.

    Opening refuses a file the FFmpeg backend cannot open. Iteration stops when `grab` reports the end
    of the file, and raises `VideoReadError` when a grabbed frame cannot be retrieved.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        cap = cv2.VideoCapture(str(self.path), apiPreference=cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            raise VideoReadError(f"{self.path.name} cannot be opened as a movie")
        try:
            backend = cap.getBackendName()
        except cv2.error as exc:
            cap.release()
            raise VideoReadError(f"{self.path.name}: the movie backend cannot be named ({exc})") from exc
        if backend != "FFMPEG":
            cap.release()
            raise VideoReadError(f"{self.path.name} was opened by the {backend} backend, not FFMPEG")
        self._cap = cap
        self.header = VideoHeader(
            fourcc=_fourcc(cap.get(cv2.CAP_PROP_FOURCC)),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            header_fps=float(cap.get(cv2.CAP_PROP_FPS)),
            header_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.frames_decoded = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._cap.release()

    def __iter__(self) -> Iterator[tuple[np.ndarray, bool]]:
        while self._cap.grab():
            ok, frame = self._cap.retrieve()
            if not ok or frame is None:
                raise VideoReadError(f"{self.path.name}: frame {self.frames_decoded} could not be decoded")
            self.frames_decoded += 1
            yield grey_from_bgr(frame)

    def count(self, progress: Callable[[int], None] | None = None, every: int = 1000) -> int:
        """Grab every remaining frame without converting it and return how many there were.
        `progress(n)`, if given, is called after every `every` grabs with the number grabbed so far."""
        n = 0
        while self._cap.grab():
            n += 1
            if progress is not None and n % every == 0:
                progress(n)
        self.frames_decoded += n
        return n


def open_video(path: str | Path) -> VideoStream:
    """Open `path` for reading in file order (see `VideoStream`)."""
    return VideoStream(path)
