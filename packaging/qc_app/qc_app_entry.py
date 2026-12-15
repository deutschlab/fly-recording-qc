"""Start the Recording QC app from the packaged program (double-click RecordingQC).

The packaged folder holds Python, this package, `pyproject.toml` and `configs/` side by side, so
`recording_qc.io.get_project_root` finds the configs exactly as it does in a checkout. This script only
starts the Streamlit server on a free local port and opens the browser; every check is the same
`run_qc` the command line calls.

The console window stays open while the app runs: closing it stops the app, and any error is printed
there instead of vanishing.
"""

from __future__ import annotations

import os
import socket
import sys
import threading
import webbrowser
from pathlib import Path


def _bundle_root() -> Path:
    """The folder holding the bundled package and configs (the checkout root when run from source)."""
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parents[2]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _check_bundle(root: Path) -> Path:
    """Refuse to start without the files the checks read, instead of failing mid-run."""
    app = root / "recording_qc" / "qc" / "app.py" if getattr(sys, "frozen", False) \
        else root / "src" / "recording_qc" / "qc" / "app.py"
    missing = [p for p in (app, root / "pyproject.toml", root / "configs" / "rig.yaml") if not p.exists()]
    if missing:
        raise SystemExit("This copy of Recording QC is incomplete; missing:\n  "
                         + "\n  ".join(str(p) for p in missing)
                         + "\nDownload the whole folder again and keep its files together.")
    return app


def _print_report(report) -> None:
    print(f"gate: {report.gate}   recordings: {report.n_recordings}")
    for rec in report.recordings:
        for c in rec.checks:
            print(f"  {rec.session} | {c.name}: {c.status}")
        for ch in rec.chambers:
            for c in ch.checks:
                print(f"  {rec.session} | {ch.side} | {c.name}: {c.status} | {c.detail}")


def _selftest_video(tmp: str) -> str | None:
    """Write a synthetic uncompressed AVI, decode it through the morning check's reader, and return why
    it failed, or None. A bundle without OpenCV's FFmpeg library cannot open the movie and fails here.

    The movie is uncompressed, so the decoder must return the written frames exactly: the frame count
    and the mean grey are compared for equality."""
    import numpy as np

    from recording_qc.qc import video_io
    from recording_qc.qc.synthetic import write_synthetic_avi

    frames = []
    for k in range(7):
        f = np.zeros((24, 34), dtype=np.uint8)
        f[:8] = 200                      # bright top rows: a decode flipped upside down changes the frames
        f[:, :5] = 40 + k
        frames.append(f)
    path = write_synthetic_avi(Path(tmp) / "selftest.avi", frames)
    want = float(np.mean(np.stack(frames)))
    try:
        print("movie decoder:", video_io.decoder_info())
        with video_io.open_video(path) as v:
            got = [g for g, _ in v]
    except Exception as exc:  # noqa: BLE001 -- any failure to decode is the finding
        return f"the synthetic movie could not be decoded ({type(exc).__name__}: {exc})"
    if len(got) != len(frames):
        return f"the synthetic movie gave {len(got)} frames, not {len(frames)}"
    mean = float(np.mean(np.stack(got)))
    if mean != want or not all(np.array_equal(a, b) for a, b in zip(got, frames, strict=True)):
        return f"the synthetic movie decoded to mean grey {mean}, not {want}, or to other pixels"
    return None


# The H.264 movie the rig's codec is checked on (tests/fixtures, made by scripts/make_h264_fixture.py):
# 12 colour frames whose BT.601 grey has mean 118.96 before encoding. Colour conversion and compression
# move the decoded mean by about 2 grey levels, so 3 are allowed.
H264_NAME = "h264_x264_tag.avi"
H264_SHA256 = "00ce9f9fb2e4983fb9114319b2e1939fb9f08af98ed520da85d368875d955d97"
H264_FRAMES, H264_MEAN, H264_MEAN_TOLERANCE = 12, 118.96, 3.0


def _h264_path() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "selftest" / H264_NAME
    return Path(__file__).resolve().parents[2] / "tests" / "fixtures" / H264_NAME


def _selftest_h264() -> str | None:
    """Decode the shipped H.264 movie through the morning check's reader and return why it failed, or
    None: its sha256, 12 frames, every frame in colour, and the mean grey within the tolerance."""
    import hashlib

    import numpy as np

    from recording_qc.qc import video_io

    path = _h264_path()
    if not path.is_file():
        return f"the H.264 test movie is missing ({path.name})"
    if hashlib.sha256(path.read_bytes()).hexdigest() != H264_SHA256:
        return "the H.264 test movie is not the expected file"
    try:
        with video_io.open_video(path) as v:
            got = list(v)
    except Exception as exc:  # noqa: BLE001 -- any failure to decode is the finding
        return f"the H.264 test movie could not be decoded ({type(exc).__name__}: {exc})"
    if len(got) != H264_FRAMES:
        return f"the H.264 test movie gave {len(got)} frames, not {H264_FRAMES}"
    if any(mono for _, mono in got):
        return "the H.264 test movie decoded without colour"
    mean = float(np.mean([g for g, _ in got]))
    if abs(mean - H264_MEAN) > H264_MEAN_TOLERANCE:
        return f"the H.264 test movie decoded to mean grey {mean:.2f}, not {H264_MEAN} +- {H264_MEAN_TOLERANCE}"
    return None


def selftest(folder: str | None) -> int:
    """`RecordingQC --selftest [folder]`: prove the packaged program really runs the checks.

    Without a folder (the build machine has no recordings) it writes a synthetic recording in the
    delivered format to a temporary folder and runs the full QC on it, and fails unless the file read,
    the board sync, both chamber reconstructions and both dead-microphone checks pass. With a folder
    it runs the full QC there and fails if the gate is `fail` or nothing was found. Either way it first
    decodes a synthetic movie through the morning camera check's reader (`_selftest_video`) and the
    shipped H.264 movie (`_selftest_h264`). When packaged, it
    also fails unless the configs it read are the ones inside the program: in a checkout the root
    lookup would otherwise fall back to the repository and hide a bundle that is missing them.

    Returns 0 on success, 1 on failure, so a build step can depend on it.
    """
    import tempfile

    from recording_qc.io import get_project_root, load_analysis_config
    from recording_qc.qc import checks
    from recording_qc.qc.checks import run_qc
    from recording_qc.rig import load_rig_config

    root = get_project_root()
    print("project root:", root)
    if getattr(sys, "frozen", False) and root.resolve() != Path(sys._MEIPASS).resolve():
        print(f"selftest FAILED: configs were read from {root}, not from inside the program")
        return 1
    load_rig_config()
    load_analysis_config()
    checks._load_liveness()
    checks.load_qc_config()
    import recording_qc.qc.app  # noqa: F401  (the app's own imports, incl. streamlit)

    with tempfile.TemporaryDirectory() as tmp:
        why = _selftest_video(tmp) or _selftest_h264()
    if why:
        print("selftest FAILED:", why)
        return 1

    if folder:
        report = run_qc(folder, run_finder=True)
        _print_report(report)
        if report.n_recordings == 0:
            print("selftest FAILED: no complete DAQ pair found in", folder)
            return 1
        if report.gate == "fail":
            print("selftest FAILED: the QC found a problem that makes a recording unusable (see above)")
            return 1
        print("selftest OK")
        return 0

    from recording_qc.qc.synthetic import write_synthetic_pair

    with tempfile.TemporaryDirectory() as tmp:
        write_synthetic_pair(tmp)
        report = run_qc(tmp, run_finder=True, qc_cfg={**checks.load_qc_config(), "size_probe_s": 0,
                                                       "still_writing_s": 0})
        _print_report(report)
        must_pass = {("", "read_and_channel_order"), ("", "board_sync"),
                     ("left", "reconstruct"), ("right", "reconstruct"),
                     ("left", "dead_mic"), ("right", "dead_mic")}
        got = {("", c.name): c.status for r in report.recordings for c in r.checks}
        got.update({(ch.side, c.name): c.status for r in report.recordings for ch in r.chambers
                    for c in ch.checks})
        bad = sorted(f"{side or 'pair'} {name}: {got.get((side, name), 'missing')}"
                     for side, name in must_pass if got.get((side, name)) != "pass")
        if report.n_recordings != 1 or bad:
            print("selftest FAILED on the synthetic recording:", bad or "it was not found")
            return 1
    print("selftest OK")
    return 0


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
        sys.exit(selftest(sys.argv[2] if len(sys.argv) > 2 else None))
    root = _bundle_root()
    app = _check_bundle(root)
    # RECORDING_QC_PORT pins the port (the build machine's start-up test uses it); otherwise any free one.
    port = int(os.environ.get("RECORDING_QC_PORT") or _free_port())
    url = f"http://127.0.0.1:{port}"
    print("Recording QC is starting. Your browser will open in a few seconds.", flush=True)
    print(f"If it does not, or you closed the browser tab, open {url} yourself.", flush=True)
    print("Keep this window open while you use the app. Close it to stop the app.", flush=True)
    print("Do not click inside this window while a check runs: on Windows that can pause it "
          "(press Enter to continue).\n", flush=True)

    from streamlit import config as st_config
    from streamlit.web import bootstrap

    flags = {
        "global.developmentMode": False,
        "server.headless": True,              # this script opens the browser itself, once
        "server.address": "127.0.0.1",        # never reachable from other machines on the network
        "server.port": port,
        "server.fileWatcherType": "none",
        "browser.gatherUsageStats": False,
    }
    for key, value in flags.items():
        st_config.set_option(key, value)
    threading.Thread(target=_open_when_ready, args=(url,), daemon=True).start()
    bootstrap.run(str(app), False, [], flags)


def _open_when_ready(url: str, timeout_s: float = 60.0) -> None:
    """Open the browser once the server answers, not after a fixed delay a slow start would miss."""
    import time
    import urllib.request

    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        try:
            with urllib.request.urlopen(f"{url}/_stcore/health", timeout=2) as r:
                if r.status == 200:
                    break
        except OSError:
            time.sleep(0.5)
    webbrowser.open(url)


def _hold_window() -> None:
    """Keep a double-clicked console open on an error; never block a scripted run (no terminal)."""
    if sys.stdin is not None and sys.stdin.isatty():
        input("\nPress Enter to close this window.")


if __name__ == "__main__":
    try:
        main()
    except SystemExit as exc:
        if exc.code not in (None, 0):
            print(exc.code if isinstance(exc.code, str) else f"Stopped (exit {exc.code}).")
            _hold_window()
        raise
    except Exception as exc:  # noqa: BLE001 -- any crash: keep the window open so it can be read
        import traceback

        traceback.print_exc()
        print(f"\nRecording QC stopped with an error: {type(exc).__name__}: {exc}")
        _hold_window()
        sys.exit(1)
