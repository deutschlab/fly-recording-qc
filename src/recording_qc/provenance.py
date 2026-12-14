# Copied from the lab's song-segmentation code by scripts/vendor.py: the same code, with comments
# and docstrings removed and a few error messages reworded. Do not edit here.
from __future__ import annotations
import hashlib
import json
import subprocess
from functools import lru_cache
from pathlib import Path
_REPO = Path(__file__).resolve().parents[2]

@lru_cache(maxsize=1)
def _repo_tracks_this_package() -> bool:
    try:
        subprocess.check_output(['git', 'ls-files', '--error-unmatch', str(Path(__file__).resolve())], text=True, stderr=subprocess.DEVNULL, cwd=str(_REPO), encoding='utf-8')
        return True
    except (subprocess.CalledProcessError, FileNotFoundError, NotADirectoryError, OSError):
        return False

def git_commit(cwd: Path | None=None) -> str:
    if cwd is None and (not _repo_tracks_this_package()):
        return 'unknown'
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], text=True, stderr=subprocess.DEVNULL, cwd=str(cwd or _REPO), encoding='utf-8').strip()
    except (subprocess.CalledProcessError, FileNotFoundError, NotADirectoryError):
        return 'unknown'

def git_dirty(cwd: Path | None=None) -> bool | None:
    if cwd is None and (not _repo_tracks_this_package()):
        return None
    try:
        out = subprocess.check_output(['git', 'status', '--porcelain'], text=True, stderr=subprocess.DEVNULL, cwd=str(cwd or _REPO), encoding='utf-8')
    except (subprocess.CalledProcessError, FileNotFoundError, NotADirectoryError):
        return None
    return bool(out.strip())

def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()

def config_sha(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]

def module_sha(path: str | Path) -> str:
    return file_sha256(path)[:12]
