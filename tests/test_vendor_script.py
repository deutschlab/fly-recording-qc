"""`scripts/vendor.py`: what it copies, renames and refuses, and when `check` fails.

No test needs the source repository: each builds a throwaway git repository in `tmp_path`, with commit
objects made by `git commit-tree` (no branch, no working-tree commit, identity given on the command line),
so `--commit` gets a real commit as in use.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("vendor", ROOT / "scripts" / "vendor.py")
vendor = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vendor)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                          check=True).stdout.strip()


def _tree(repo: Path, files: dict[str, bytes], executable: tuple[str, ...] = ()) -> str:
    """Replace the throwaway source's contents with `files` and return a commit of them."""
    _git(repo, "rm", "-rq", "--cached", "--ignore-unmatch", ".")
    for rel, data in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        os.chmod(p, 0o755 if rel in executable else 0o644)
    _git(repo, "add", *files)
    tree = _git(repo, "write-tree")
    return _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit-tree", tree,
                "-m", "t")


SOURCE = {
    "src/courtship/core.py": b'"""Uses `courtship.rig`."""\nfrom courtship.rig import f\n',
    "configs/c.yaml": b"# `courtship.core.g` reads this\nk: 1\n",
    "src/courtship/qc/tool.py": b'"""See `courtship.qc.checks`."""\nfrom courtship import core\n',
    "src/courtship/qc/README.md": b"run: from courtship import core\n",
    "scripts/go.command": b"#!/bin/bash\necho go\n",
    "configs/reservation.yaml": b"# long reasons here\nreserved_computers:\n  - computer: computer_1\n"
                                b"    reason: r\n",
}
MIRRORED = {"src/courtship/core.py": "src/recording_qc/core.py", "configs/c.yaml": "configs/c.yaml"}
FORKED = {"src/courtship/qc/tool.py": "src/recording_qc/qc/tool.py",
          "src/courtship/qc/README.md": "README.md", "scripts/go.command": "scripts/go.command",
          "configs/reservation.yaml": "configs/reservation.yaml"}


@pytest.fixture
def env(tmp_path, monkeypatch):
    src, here = tmp_path / "source", tmp_path / "here"
    src.mkdir()
    here.mkdir()
    _git(src, "init", "-q")
    tree = _tree(src, SOURCE, executable=("scripts/go.command",))
    monkeypatch.setattr(vendor, "ROOT", here)
    monkeypatch.setattr(vendor, "MANIFEST", here / "vendored.yaml")
    monkeypatch.setattr(vendor, "MIRRORED", MIRRORED)
    monkeypatch.setattr(vendor, "FORKED", FORKED)
    monkeypatch.setattr(vendor, "STRING_REPLACEMENTS", {})
    monkeypatch.setattr(vendor, "CONFIG_KEYS", {})
    return src, here, tree


def _mirrored(here_path: str, raw: bytes) -> bytes:
    return vendor.transform(here_path, raw)[0]


# ----------------------------------------------------------------------------------------- rename
@pytest.mark.parametrize("before, after, n", [
    ("from courtship import x\n", "from recording_qc import x\n", 1),
    ("import courtship.rig as r\n", "import recording_qc.rig as r\n", 1),
    ("    from courtship.qc.checks import (\n", "    from recording_qc.qc.checks import (\n", 1),
    ("see `courtship.io`\n", "see `recording_qc.io`\n", 1),
])
def test_rename_rewrites_import_forms_and_counts_each(before, after, n):
    assert vendor.rename(before.encode()) == (after.encode(), n)


@pytest.mark.parametrize("text", ["courtship_extra = 1\n", "from .courtship import y\n",
                                  "in real courtship.\n", "the `courtship` package\n",
                                  "import courtshipx\n", "data taken from\ncourtship trials\n"])
def test_rename_leaves_lookalikes_relative_imports_and_prose_alone(text):
    assert vendor.rename(text.encode()) == (text.encode(), 0)


def test_rename_is_byte_exact_outside_the_matches():
    raw = "﻿é\r\nfrom courtship import x\r\n".encode()
    out, n = vendor.rename(raw)
    assert n == 1 and out == raw.replace(b"courtship", b"recording_qc")


def test_rename_refuses_a_file_that_is_not_utf8():
    with pytest.raises(UnicodeDecodeError):
        vendor.rename(b"\xff\xfe from courtship import x")


# ------------------------------------------------------------------------------------------- copy
def test_copy_writes_mirrored_files_transformed_and_forked_python_renamed(env):
    src, here, tree = env
    vendor.copy(src, tree)
    core = (here / "src/recording_qc/core.py").read_text()
    assert core == vendor.PY_HEADER + "from courtship.rig import f\n"     # docstring gone, code kept
    assert (here / "configs/c.yaml").read_text() == vendor.YAML_HEADER + "k: 1\n"   # comment gone
    assert (here / "src/recording_qc/qc/tool.py").read_bytes() == \
        b'"""See `recording_qc.qc.checks`."""\nfrom recording_qc import core\n'
    assert (here / "README.md").read_bytes() == SOURCE["src/courtship/qc/README.md"]
    man = yaml.safe_load((here / "vendored.yaml").read_text())
    blob = subprocess.run(["git", "-C", str(src), "cat-file", "blob", f"{tree}:src/courtship/core.py"],
                          capture_output=True, check=True).stdout
    assert man["mirrored"]["src/recording_qc/core.py"] == {
        "source": "src/courtship/core.py", "source_sha256": _sha(blob),
        "sha256": _sha((here / "src/recording_qc/core.py").read_bytes())}
    assert man["forked"]["src/recording_qc/qc/tool.py"]["source_sha256"] == \
        _sha(SOURCE["src/courtship/qc/tool.py"])
    assert man["commit"] == _git(src, "rev-parse", tree)


def test_copy_keeps_the_executable_bit(env):
    src, here, tree = env
    vendor.copy(src, tree)
    assert os.access(here / "scripts/go.command", os.X_OK)
    assert not os.access(here / "configs/c.yaml", os.X_OK)


def test_copy_reads_the_commit_not_the_source_working_tree(env):
    src, here, tree = env
    (src / "src/courtship/core.py").write_bytes(b"edited = 'in the working tree'\n")
    vendor.copy(src, tree)
    assert (here / "src/recording_qc/core.py").read_bytes() == \
        _mirrored("src/recording_qc/core.py", SOURCE["src/courtship/core.py"])


@pytest.mark.parametrize("existing", ["vendored.yaml", "README.md", "configs/c.yaml",
                                      "src/recording_qc/core.py"])
def test_copy_refuses_when_anything_it_would_write_exists(env, existing):
    src, here, tree = env
    (here / existing).parent.mkdir(parents=True, exist_ok=True)
    (here / existing).write_text("x")
    with pytest.raises(SystemExit, match="refusing to copy"):
        vendor.copy(src, tree)
    assert existing == "vendored.yaml" or not (here / "vendored.yaml").exists()
    assert (here / existing).read_text() == "x"


def test_copy_and_update_need_an_explicit_commit(env):
    src, _, _ = env
    for cmd in ("copy", "update"):
        with pytest.raises(SystemExit, match="explicit --commit"):
            vendor.main([cmd, "--source", str(src)])


def test_an_unknown_commit_is_refused(env):
    src, _, _ = env
    with pytest.raises(SystemExit, match="has no commit"):
        vendor.copy(src, "0" * 40)


# ----------------------------------------------------------------------------------------- update
def test_update_rewrites_mirrored_files_and_their_records_and_never_a_forked_file(env):
    src, here, tree = env
    vendor.copy(src, tree)
    (here / "README.md").write_text("edited here, forked\n")
    new = _tree(src, {**SOURCE, "src/courtship/core.py": b"from .rig import f\n",
                      "src/courtship/qc/README.md": b"changed upstream\n"})
    vendor.update(src, new)
    man = yaml.safe_load((here / "vendored.yaml").read_text())
    want = _mirrored("src/recording_qc/core.py", b"from .rig import f\n")
    assert (here / "src/recording_qc/core.py").read_bytes() == want
    assert man["mirrored"]["src/recording_qc/core.py"]["sha256"] == _sha(want)
    assert man["commit"] == _git(src, "rev-parse", new)
    assert (here / "README.md").read_text() == "edited here, forked\n"
    assert vendor.check(src, new) == 0


# ------------------------------------------------------------------------------------------ check
def test_check_is_clean_on_an_untouched_copy(env, capsys):
    src, _, tree = env
    vendor.copy(src, tree)
    assert vendor.check(src, tree) == 0
    assert "all identical" in capsys.readouterr().out


def test_check_fails_on_a_mirrored_file_edited_here(env, capsys):
    src, here, tree = env
    vendor.copy(src, tree)
    (here / "configs/c.yaml").write_bytes(b"k: 2\n")
    assert vendor.check(src, tree) == 1
    assert "EDITED HERE" in capsys.readouterr().out


def test_check_fails_on_a_mirrored_file_deleted_here(env, capsys):
    src, here, tree = env
    vendor.copy(src, tree)
    (here / "configs/c.yaml").unlink()
    assert vendor.check(src, tree) == 1
    assert "EDITED HERE" in capsys.readouterr().out


def test_check_fails_on_a_change_in_the_source(env, capsys):
    src, _, tree = env
    vendor.copy(src, tree)
    new = _tree(src, {**SOURCE, "configs/c.yaml": b"k: 3\n"})
    assert vendor.check(src, new) == 1
    assert "DIFFERS" in capsys.readouterr().out


def test_check_fails_on_a_file_gone_from_the_source_and_checks_the_rest(env, capsys):
    src, _, tree = env
    vendor.copy(src, tree)
    gone = {k: v for k, v in SOURCE.items() if k != "configs/c.yaml"}
    new = _tree(src, {**gone, "src/courtship/core.py": b"changed = 1\n"})
    assert vendor.check(src, new) == 1
    out = capsys.readouterr().out
    assert "GONE UPSTREAM" in out and "DIFFERS" in out


def test_check_catches_a_file_and_its_manifest_hash_edited_together(env, capsys):
    src, here, tree = env
    vendor.copy(src, tree)
    (here / "configs/c.yaml").write_bytes(b"k: 9\n")
    man = yaml.safe_load((here / "vendored.yaml").read_text())
    man["mirrored"]["configs/c.yaml"]["sha256"] = _sha(b"k: 9\n")
    (here / "vendored.yaml").write_text(yaml.safe_dump(man))
    assert vendor.check(src, tree) == 1
    assert "DIFFERS" in capsys.readouterr().out


def test_a_forked_file_whose_source_moved_is_reported_but_does_not_fail(env, capsys):
    src, _, tree = env
    vendor.copy(src, tree)
    new = _tree(src, {**SOURCE, "src/courtship/qc/tool.py": b"x = 2\n"})
    assert vendor.check(src, new) == 0
    assert "forked, source moved" in capsys.readouterr().out


def test_main_returns_check_s_exit_code(env):
    src, here, tree = env
    vendor.copy(src, tree)
    (here / "configs/c.yaml").write_bytes(b"k: 2\n")
    assert vendor.main(["check", "--source", str(src), "--commit", tree]) == 1


# ------------------------------------------------------------------------- commits, tags and updates
def test_an_annotated_tag_is_recorded_as_the_commit_it_points_at(env):
    src, here, tree = env
    _git(src, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "tag", "-a", "v1", tree,
         "-m", "v1")
    vendor.copy(src, "v1")
    assert yaml.safe_load((here / "vendored.yaml").read_text())["commit"] == tree


def test_a_tree_is_not_accepted_as_a_commit(env):
    src, _, tree = env
    with pytest.raises(SystemExit, match="has no commit"):
        vendor.copy(src, _git(src, "rev-parse", f"{tree}^{{tree}}"))


def test_a_source_that_is_not_a_repository_is_named_as_such(env, tmp_path):
    src, _, tree = env
    vendor.copy(src, tree)
    with pytest.raises(SystemExit, match="not a git repository"):
        vendor.check(tmp_path / "nowhere", "HEAD")


def test_copy_records_the_full_sha_when_given_an_abbreviated_one(env):
    src, here, tree = env
    vendor.copy(src, tree[:10])
    assert yaml.safe_load((here / "vendored.yaml").read_text())["commit"] == tree


def test_rename_rewrites_every_occurrence_not_just_the_first():
    raw = b"from courtship import a\nimport courtship.b\n`courtship.c` and `courtship.d`\n"
    out, n = vendor.rename(raw)
    assert n == 4 and b"courtship" not in out


def test_update_leaves_the_forked_manifest_records_as_copy_wrote_them(env):
    src, here, tree = env
    vendor.copy(src, tree)
    before = yaml.safe_load((here / "vendored.yaml").read_text())["forked"]
    new = _tree(src, {**SOURCE, "src/courtship/qc/tool.py": b"x = 2\n", "configs/c.yaml": b"k: 5\n"})
    vendor.update(src, new)
    assert yaml.safe_load((here / "vendored.yaml").read_text())["forked"] == before


def test_update_to_a_commit_missing_a_mirrored_file_refuses_and_changes_nothing(env):
    src, here, tree = env
    vendor.copy(src, tree)
    snap = {p: p.read_bytes() for p in here.rglob("*") if p.is_file()}
    new = _tree(src, {**{k: v for k, v in SOURCE.items() if k != "configs/c.yaml"},
                      "src/courtship/core.py": b"changed = 1\n"})
    with pytest.raises(SystemExit, match="nothing was changed"):
        vendor.update(src, new)
    assert {p: p.read_bytes() for p in here.rglob("*") if p.is_file()} == snap


def test_update_refuses_when_a_file_leaves_mirrored_and_takes_in_a_new_one(env, monkeypatch, capsys):
    src, here, tree = env
    vendor.copy(src, tree)
    monkeypatch.setattr(vendor, "MIRRORED", {"src/courtship/core.py": "src/recording_qc/core.py"})
    with pytest.raises(SystemExit, match="no longer in MIRRORED"):
        vendor.update(src, tree)
    new = _tree(src, {**SOURCE, "configs/d.yaml": b"d: 1\n"})
    monkeypatch.setattr(vendor, "MIRRORED", {**MIRRORED, "configs/d.yaml": "configs/d.yaml"})
    vendor.update(src, new)
    assert (here / "configs/d.yaml").read_bytes() == _mirrored("configs/d.yaml", b"d: 1\n")
    assert "configs/d.yaml" in capsys.readouterr().out


def test_update_says_when_it_overwrites_a_local_edit(env, capsys):
    src, here, tree = env
    vendor.copy(src, tree)
    (here / "configs/c.yaml").write_bytes(b"k: 7\n")
    vendor.update(src, tree)
    assert "EDITED HERE, overwritten" in capsys.readouterr().out
    assert (here / "configs/c.yaml").read_bytes() == _mirrored("configs/c.yaml", SOURCE["configs/c.yaml"])


def test_update_sets_the_executable_bit_when_the_source_gains_it(env, monkeypatch):
    src, here, _ = env
    monkeypatch.setattr(vendor, "MIRRORED", {**MIRRORED, "scripts/go.command": "scripts/go.command"})
    monkeypatch.setattr(vendor, "FORKED",
                        {k: v for k, v in FORKED.items() if k != "scripts/go.command"})
    vendor.copy(src, _tree(src, SOURCE))
    assert not os.access(here / "scripts/go.command", os.X_OK)
    vendor.update(src, _tree(src, SOURCE, executable=("scripts/go.command",)))
    assert os.access(here / "scripts/go.command", os.X_OK)


def test_check_fails_when_the_only_difference_is_a_mirrored_file_gone_from_the_source(env, capsys):
    src, _, tree = env
    vendor.copy(src, tree)
    new = _tree(src, {k: v for k, v in SOURCE.items() if k != "configs/c.yaml"})
    assert vendor.check(src, new) == 1
    out = capsys.readouterr().out
    assert "GONE UPSTREAM  configs/c.yaml" in out and "DIFFERS" not in out


def test_check_reports_a_forked_file_gone_from_the_source_and_does_not_fail(env, capsys):
    src, _, tree = env
    vendor.copy(src, tree)
    new = _tree(src, {k: v for k, v in SOURCE.items() if k != "src/courtship/qc/tool.py"})
    assert vendor.check(src, new) == 0
    assert "forked, source moved (information only): src/recording_qc/qc/tool.py" in \
        capsys.readouterr().out


def test_check_refuses_a_manifest_commit_the_source_does_not_have(env):
    src, here, tree = env
    vendor.copy(src, tree)
    man = yaml.safe_load((here / "vendored.yaml").read_text())
    man["commit"] = "f" * 40
    (here / "vendored.yaml").write_text(yaml.safe_dump(man))
    with pytest.raises(SystemExit, match="has no commit"):
        vendor.check(src, tree)


def test_the_executable_bit_is_read_when_source_points_into_a_subfolder(env):
    src, here, tree = env
    vendor.copy(src / "src", tree)
    assert os.access(here / "scripts/go.command", os.X_OK)


# ------------------------------------------------------------------------- the reserved machines
RES2 = b"reserved_computers:\n  - computer: computer_1\n    reason: r\n  - computer: computer_2\n    reason: r\n"


def test_copy_records_the_source_s_reserved_machines(env):
    src, here, tree = env
    vendor.copy(src, tree)
    assert yaml.safe_load((here / "vendored.yaml").read_text())["reserved_computers"] == ["computer_1"]


def test_check_fails_when_the_source_reserves_another_machine(env, capsys):
    src, _, tree = env
    vendor.copy(src, tree)
    new = _tree(src, {**SOURCE, "configs/reservation.yaml": RES2})
    assert vendor.check(src, new) == 1
    assert "RESERVED MACHINES DIFFER" in capsys.readouterr().out


def test_check_fails_when_the_reservation_here_lists_another_machine(env, capsys):
    src, here, tree = env
    vendor.copy(src, tree)
    (here / "configs/reservation.yaml").write_bytes(RES2)
    assert vendor.check(src, tree) == 1
    assert "RESERVED MACHINES DIFFER" in capsys.readouterr().out


def test_a_reduced_reservation_with_the_same_machines_passes(env):
    src, here, tree = env
    vendor.copy(src, tree)
    (here / "configs/reservation.yaml").write_bytes(
        b"reserved_computers:\n  - computer: computer_1\n    reason: short\n")
    assert vendor.check(src, tree) == 0


def test_update_records_a_new_reservation_and_says_the_file_here_must_change(env, capsys):
    src, here, tree = env
    vendor.copy(src, tree)
    vendor.update(src, _tree(src, {**SOURCE, "configs/reservation.yaml": RES2}))
    assert yaml.safe_load((here / "vendored.yaml").read_text())["reserved_computers"] == \
        ["computer_1", "computer_2"]
    assert "RESERVED MACHINES CHANGED" in capsys.readouterr().out


@pytest.mark.parametrize("text, want", [
    (b"reserved_computers: UNSET\n", ["UNSET"]),
    (b"reserved_computers: []\nreserved_none_reason: decided\n", []),
    ((b"reserved_computers:\n  - computer: computer_3\n    reason: r\n"
      b"  - computer: computer_1\n    reason: r\n"), ["computer_1", "computer_3"]),
])
def test_reserved_in_reads_every_form(text, want):
    assert vendor.reserved_in(text) == want


# ------------------------------------------------------------------------------------- transform
def test_transform_removes_comments_and_docstrings_and_keeps_the_code():
    src = (b'"""Module note."""\n# a comment\nimport os\n\n\ndef f(x):\n    """Doc."""\n'
           b'    return x + 1  # inline\n\n\nclass C:\n    """Doc."""\n')
    out = vendor.transform("src/recording_qc/m.py", src)[0].decode()
    body = out[len(vendor.PY_HEADER):]
    assert "note" not in body and "comment" not in body and "Doc" not in body and "inline" not in body
    ns = {}
    exec(compile(body, "m", "exec"), ns)  # noqa: S102 -- runs the transformed test module
    assert ns["f"](1) == 2 and isinstance(ns["C"], type)


def test_transform_replaces_a_listed_string_by_the_hash_of_its_old_text(monkeypatch):
    old = "an error naming something private"
    monkeypatch.setattr(vendor, "STRING_REPLACEMENTS", {_sha(old.encode()): "a neutral error"})
    out, used = vendor.transform("src/recording_qc/m.py", f'raise ValueError(f"{{x}}{old}")\n'.encode())
    assert b"private" not in out and b"a neutral error" in out and used == {_sha(old.encode())}


def test_copy_refuses_when_a_listed_replacement_no_longer_matches(env, monkeypatch):
    src, here, tree = env
    monkeypatch.setattr(vendor, "STRING_REPLACEMENTS", {"0" * 64: "x"})
    with pytest.raises(SystemExit, match="no longer match"):
        vendor.copy(src, tree)
    assert not (here / "vendored.yaml").exists()


def test_transform_keeps_only_the_listed_config_keys_and_the_values(monkeypatch):
    monkeypatch.setattr(vendor, "CONFIG_KEYS", {"configs/a.yaml": ("keep",)})
    raw = b"# private note\nkeep:\n  x: 1  # why\ndrop: secret\n"
    out = vendor.transform("configs/a.yaml", raw)[0]
    assert b"private" not in out and b"secret" not in out and b"why" not in out
    assert yaml.safe_load(out) == {"keep": {"x": 1}}


def test_transform_leaves_a_file_that_is_neither_python_nor_yaml_as_it_is():
    assert vendor.transform("scripts/go.command", b"#!/bin/bash\n# note\n") == \
        (b"#!/bin/bash\n# note\n", set())


def test_every_listed_replacement_is_used_by_the_real_mirrored_files():
    # The real repo: each STRING_REPLACEMENTS entry must have changed some mirrored module, which the
    # copy enforces; here the mirrored files themselves must no longer hold the replaced wording.
    texts = [(ROOT / h).read_text() for h in vendor.MIRRORED.values() if h.endswith(".py")]
    for new in vendor.STRING_REPLACEMENTS.values():
        assert any(new in t for t in texts), new[:40]


def test_check_fails_when_the_manifest_records_other_reserved_machines(env, capsys):
    src, here, tree = env
    vendor.copy(src, tree)
    man = yaml.safe_load((here / "vendored.yaml").read_text())
    man["reserved_computers"] = ["computer_2"]
    (here / "vendored.yaml").write_text(yaml.safe_dump(man))
    assert vendor.check(src, tree) == 1
    assert "RESERVED MACHINES DIFFER" in capsys.readouterr().out


def test_update_to_a_commit_without_a_reservation_changes_nothing(env):
    src, here, tree = env
    vendor.copy(src, tree)
    snap = {p: p.read_bytes() for p in here.rglob("*") if p.is_file()}
    new = _tree(src, {**{k: v for k, v in SOURCE.items() if k != "configs/reservation.yaml"},
                      "src/courtship/core.py": b"changed = 2\n"})
    with pytest.raises(SystemExit, match="nothing was changed"):
        vendor.update(src, new)
    assert {p: p.read_bytes() for p in here.rglob("*") if p.is_file()} == snap


def test_check_reports_a_source_without_a_reservation_and_fails(env, capsys):
    src, _, tree = env
    vendor.copy(src, tree)
    new = _tree(src, {k: v for k, v in SOURCE.items() if k != "configs/reservation.yaml"})
    assert vendor.check(src, new) == 1
    assert "RESERVED MACHINES DIFFER" in capsys.readouterr().out


@pytest.mark.parametrize("text", [b"", b"other: 1\n", b"reserved_computers:\n  - computer_1\n"])
def test_a_malformed_reservation_is_refused_with_a_message(text):
    with pytest.raises(SystemExit, match="expected form"):
        vendor.reserved_in(text)
