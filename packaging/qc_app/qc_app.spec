# PyInstaller recipe for the standalone Recording QC app.
#
#   pip install ".[app]" pyinstaller
#   pyinstaller packaging/qc_app/qc_app.spec --noconfirm
#
# Output: dist/RecordingQC/ with RecordingQC(.exe) inside. Ship the whole folder (zipped); the program
# needs the files next to it. Built on Windows for the rig computers (see
# .github/workflows/build-qc-app.yml); a build on macOS works the same way and is how the recipe is
# tested locally. PyInstaller does not cross-compile: each system builds its own.
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

REPO = Path(SPECPATH).resolve().parents[1]  # noqa: F821 (SPECPATH is set by PyInstaller)

# `recording_qc.io.get_project_root` walks up from the package to the folder holding pyproject.toml and
# reads configs/ there. Placing both at the bundle root makes the packaged app resolve its configs the
# same way a checkout does, with no frozen-only code path. Local overrides (*.local.yaml) hold
# machine-specific paths and are never shipped.
configs = [(str(p), "configs") for p in sorted((REPO / "configs").glob("*.yaml"))
           if not p.name.endswith(".local.yaml")]

# The package's .py sources ship next to the compiled modules. Streamlit runs app.py as a script
# file, and the song finder hashes its own source for provenance (song_finder.FINDER_CODE_SHA), so
# the source must be on disk; shipping it keeps that hash equal to the one a checkout of this
# repository computes.
PKG = REPO / "src" / "recording_qc"
sources = [(str(p), str(p.parent.relative_to(PKG.parent))) for p in sorted(PKG.rglob("*.py"))
           if "__pycache__" not in p.parts]

# Written by the build machine (the commit it built), so a report from a rig computer can name the
# code that made it; the packaged folder is not a git checkout, so `git_commit` reads `unknown` there.
build_info = [(str(REPO / "build_info.json"), ".")] if (REPO / "build_info.json").exists() else []

# OpenCV's own licence and the licences of the libraries inside its wheel (FFmpeg among them) ship with
# the app. The build stops if either file is missing.
import importlib.util  # noqa: E402

CV2_DIR = Path(importlib.util.find_spec("cv2").submodule_search_locations[0])
cv2_licences = [CV2_DIR / "LICENSE.txt", CV2_DIR / "LICENSE-3RD-PARTY.txt"]
missing_licences = [str(p) for p in cv2_licences if not p.is_file()]
if missing_licences:
    raise SystemExit(f"OpenCV licence files not found: {missing_licences}")

datas = [
    (str(REPO / "pyproject.toml"), "."),
    *[(str(p), "licenses/opencv") for p in cv2_licences],
    # The H.264 movie --selftest decodes, so the packaged app is proven on the rig's codec.
    (str(REPO / "tests" / "fixtures" / "h264_x264_tag.avi"), "selftest"),
    *build_info,
    *configs,
    *sources,
    *collect_data_files("streamlit"),
    *copy_metadata("streamlit"),
]

hiddenimports = [
    *collect_submodules("recording_qc"),           # app.py is a script, so its imports are not traced
    # The movie reader (recording_qc.qc.video_io); pyinstaller-hooks-contrib's cv2 hook collects its
    # binaries, FFmpeg included. The packaged --selftest decodes a movie, so a bundle without them fails.
    "cv2",
    *collect_submodules("streamlit"),
    "tkinter", "tkinter.filedialog",            # the Browse... folder dialog, imported lazily
]

a = Analysis(  # noqa: F821
    [str(REPO / "packaging" / "qc_app" / "qc_app_entry.py")],
    pathex=[str(REPO / "src")],
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["IPython", "jupyter", "notebook", "pytest", "torch", "tensorflow"],
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(  # noqa: F821
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="RecordingQC",
    console=True,   # the window shows progress and errors; closing it stops the app
)
coll = COLLECT(exe, a.binaries, a.datas, name="RecordingQC")  # noqa: F821
