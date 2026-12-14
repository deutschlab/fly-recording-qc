"""`git_commit` / `git_dirty` must answer about THIS package's repository, not the caller's CWD.

They are stamped into the QC report. If they ran `git` in the ambient process CWD, a run from a second
checkout would record that tree's commit — pinning code that did not produce the artifact, while
looking exactly like a record that does.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

from recording_qc.provenance import _REPO, _repo_tracks_this_package, git_commit, git_dirty


def _head_of(repo: Path) -> str:
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True, check=False).stdout.strip()


def test_the_commit_does_not_depend_on_where_the_caller_stands(tmp_path):
    """The whole point: the answer is a property of the code, not of the shell."""
    here = git_commit()
    assert here == _head_of(_REPO), "the stamp is not this repository's HEAD"
    cwd = os.getcwd()
    try:
        os.chdir(tmp_path)                      # outside any repo
        assert git_commit() == here, (
            "the recorded commit changed with the working directory, so an artifact built from "
            "another checkout would be stamped with that tree's commit")
        assert git_dirty() is not None, "the dirty flag went unknown when the CWD moved"
    finally:
        os.chdir(cwd)


def test_a_repo_that_does_not_track_this_package_is_reported_unknown_not_guessed():
    """`_REPO` is `parents[2]`, which assumes the `<repo>/src/recording_qc/` layout.

    Installed non-editably into a venv inside ANOTHER checkout, `parents[2]` lands in that project and
    `git` walks up and answers about a repository with nothing to do with this code. A confident wrong
    commit in every sidecar is strictly worse than 'unknown'.

    PREDICTED: the guard sees that the repo does not track this file, and both helpers decline.
    """
    root = Path(tempfile.mkdtemp())
    pkg = root / ".venv" / "lib" / "python3.13" / "site-packages" / "recording_qc"
    pkg.mkdir(parents=True)
    def run(*a):
        return subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True)

    run("init", "-q", "-b", "main")
    run("config", "user.email", "t@example.invalid")
    run("config", "user.name", "t")
    (root / "unrelated.txt").write_text("not this project")
    run("add", "unrelated.txt")
    run("commit", "-qm", "unrelated")
    assert _head_of(root), "the fixture repo has no HEAD, so this test would prove nothing"

    src = Path(__file__).resolve().parents[1] / "src" / "recording_qc" / "provenance.py"
    (pkg / "provenance.py").write_text(src.read_text())

    import importlib.util
    spec = importlib.util.spec_from_file_location("prov_elsewhere", pkg / "provenance.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod._REPO != _REPO, "the fixture did not relocate the package"
    assert mod._repo_tracks_this_package() is False
    assert mod.git_commit() == "unknown", (
        f"stamped {mod.git_commit()!r} — a commit from an unrelated repository, which is worse "
        "than declining to answer")
    assert mod.git_dirty() is None


def test_this_repo_is_recognised_as_tracking_the_package():
    """The negative test above passes trivially if the guard always says False."""
    assert _repo_tracks_this_package() is True
