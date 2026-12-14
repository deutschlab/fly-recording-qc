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


def selftest(folder: str | None) -> int:
    """`RecordingQC --selftest [folder]`: prove the packaged program really runs the checks.

    Without a folder (the build machine has no recordings) it writes a synthetic recording in the
    delivered format to a temporary folder and runs the full QC on it, and fails unless the file read,
    the board sync, both chamber reconstructions and both dead-microphone checks pass. With a folder
    it runs the full QC there and fails if the gate is `fail` or nothing was found. When packaged, it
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
