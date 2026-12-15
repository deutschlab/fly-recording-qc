"""Write the small H.264 test movie `tests/fixtures/h264_x264_tag.avi` with the system's ffmpeg.

The rig saves H.264 in AVI with the FourCC `x264`, in colour. This makes a tiny movie of that kind for
`tests/test_morning_camera.py`: 12 colour frames of 64 x 48 pixels at 105 frames per second, a grey
ramp with a red block, encoded with libx264 (crf 18, yuv420p, tag x264, one thread). Run once from the
repository root: `python scripts/make_h264_fixture.py`. It prints the file's sha256, which the test pins.
Needs `ffmpeg` with libx264 on the PATH. Written 15 Dec 2026.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

W, H, N, FPS = 64, 48, 12, 105
OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "h264_x264_tag.avi"


def frames() -> list[np.ndarray]:
    """The 12 frames as H x W x 3 RGB bytes: a horizontal grey ramp, a red block that moves one pixel
    to the right per frame."""
    out = []
    ramp = np.tile(np.linspace(40, 200, W).astype(np.uint8), (H, 1))
    for k in range(N):
        f = np.repeat(ramp[:, :, None], 3, axis=2)
        f[10:22, 10 + k:22 + k] = (200, 30, 30)
        out.append(f)
    return out


def main() -> int:
    if shutil.which("ffmpeg") is None:
        print("ffmpeg is not on the PATH", file=sys.stderr)
        return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "1",
           "-tag:v", "x264", str(OUT)]
    subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames()), check=True)
    print(OUT.name, hashlib.sha256(OUT.read_bytes()).hexdigest(), OUT.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
