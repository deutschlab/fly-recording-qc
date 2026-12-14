#!/usr/bin/env python3
"""Copy the audio core from the lab's song-segmentation repository, keep it identical, and check it.

    python scripts/vendor.py copy   --source <source checkout> --commit <sha>
    python scripts/vendor.py update --source <checkout> --commit <sha>
    python scripts/vendor.py check  --source <checkout> [--commit <sha>]

All three read the source repository from git (`git show <commit>:<path>`), never from its working tree.

MIRRORED files (the audio core and its configs) are the source's files put through one fixed transform,
so they carry the same code and settings without the source's private notes:
- a Python module is parsed and written back with every comment and docstring removed
  (`ast.unparse`, Python 3.13), and the few error messages listed in STRING_REPLACEMENTS by the sha256 of
  their original text are replaced with neutral wording. The code is otherwise the source's, statement
  for statement; every module imports its neighbours relatively, so nothing is renamed;
- a config is parsed and written back without comments, keeping only the keys in CONFIG_KEYS when the
  file is listed there.
They are never edited here. `vendored.yaml` records the commit, each source blob's sha256 and the sha256
of the transformed file; `tests/test_vendored.py` fails if a file differs from that, and `check` re-runs
the transform on the source.

FORKED files (the QC package, packaging, workflow, README, tests) are written once by `copy`, with the
package name `courtship` renamed to `recording_qc` in Python import statements and backticked module
names, and belong to this repository from then on.

- `copy` makes the first copy. It refuses if the manifest or any destination file already exists.
- `update` rewrites only the mirrored files from `--commit`, and their manifest records, in one step:
  the way a change made in the source repository comes in. Forked files are never touched.
- `check` compares every mirrored file with the source at `--commit` (default: the source's HEAD) and
  exits 1 on any difference: edited here, different in the source, or gone from the source; and on a
  difference between the reserved machines of the source, of `configs/reservation.yaml` here and of the
  manifest. It also lists forked files whose source has moved since the copy, for information; those do
  not fail.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

PYTHON = f"{sys.version_info[0]}.{sys.version_info[1]}"
ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "vendored.yaml"

IMPORT = re.compile(r"\b(from|import)([ \t]+)courtship\b")
BACKTICK = re.compile(r"`courtship\.")

# source path -> path here
MIRRORED = {
    **{f"src/courtship/{m}.py": f"src/recording_qc/{m}.py"
       for m in ("io", "corpus", "provenance", "recordings", "reservation", "rig", "liveness",
                 "song_finder")},
    **{f"configs/{c}.yaml": f"configs/{c}.yaml" for c in ("rig", "liveness", "analysis", "song_finder")},
}
FORKED = {
    **{f"src/courtship/qc/{m}.py": f"src/recording_qc/qc/{m}.py"
       for m in ("__init__", "app", "app_launch", "checks", "cli", "explain", "report", "rigview",
                 "synthetic", "viz")},
    "src/courtship/qc/README.md": "README.md",
    "configs/qc.yaml": "configs/qc.yaml",
    # Kept to what QC reads, so this repository does not publish the lab's study design or session
    # records. The reserved machines must still agree with the source: see RESERVATION.
    "configs/reservation.yaml": "configs/reservation.yaml",
    "configs/metadata_supplement.yaml": "configs/metadata_supplement.yaml",
    "packaging/qc_app/qc_app.spec": "packaging/qc_app/qc_app.spec",
    "packaging/qc_app/qc_app_entry.py": "packaging/qc_app/qc_app_entry.py",
    ".github/workflows/build-qc-app.yml": ".github/workflows/build-qc-app.yml",
    "scripts/setup_qc.command": "scripts/setup_qc.command",
    "scripts/launch_qc_app.command": "scripts/launch_qc_app.command",
    **{f"tests/{t}.py": f"tests/{t}.py"
       for t in ("test_qc", "test_qc_flow", "test_qc_new_recordings", "test_config_reads",
                 "test_provenance_repo")},
    # The audio core's own tests stay in the source repository, where that code is developed; here the
    # core is guarded to be the source's code (tests/test_vendored.py, `check`).
}
# The reserved machines decide which recordings get a hardware-only report, so this repository's list must
# equal the source's even though the file itself is reduced here.
RESERVATION = "configs/reservation.yaml"

# Modules in src/recording_qc/ that are this repository's own, not copies.
LOCAL_CORE = {"src/recording_qc/__init__.py"}

HEADER = ("# Written by scripts/vendor.py. Mirrored files must keep `sha256` (tests/test_vendored.py);\n"
          "# forked files belong to this repository and record where they came from only.\n")


# Error messages whose original wording describes the lab's other work, by the sha256 of that wording.
# Only the hash of the old text is kept here; the replacement must say what the message needs to say.
STRING_REPLACEMENTS = {
    "15193dc02cb6a05c0e9f881a7eea804dad73d6ce281440b833abeeb0b292bf14":
        " — the chamber may have changed since. Refusing to guess: run the liveness check on this "
        "recording and record the result before this chamber is used.",
    "2a7210bc6183fb46dfc4bee715d85066ae67ac996520587e055224669dd84f66":
        ": the apparatus reservation is not declared. This file names the machines listed as reserved. "
        "Create it (see configs/reservation.yaml) before running anything that reads the recordings.",
    "13df4ec705343776816b25ae1b6ae7b6a658f72b1f2776e5168d0e6eb8962779":
        ". Refusing to proceed: an unset reservation read as 'reserve nothing' would let a reserved machine "
        "through with nothing on disk to say so. Set it in that file -- an explicit empty list with a "
        "stated reason is a legitimate answer, silence is not.",
    "822b8ce9baa47a1ae7b6f1c3951d22421ac5e7bb102378096ca0661a0c902013":
        ". The reason is required, so that an entry can be audited or safely removed later.",
    "a7113d6b5b9e4fd8bfd39032c20773c9c2ef43bcaf504b5834af789c8fce55a9":
        ". A flat peak returns a confident WRONG lag, so this is refused rather than used.",
    "f9f122be53123cb3334c3e4338664c47fa4c0e69a79e0bfac2b49821784e4344":
        "; the ai1 lock or the board pairing looks wrong.",
    "a301c327b4e7548a6243736b6f97a2789faf743fcdba8919ac1d279bbd1b3b7f":
        " decides which of those are reserved and does not widen the set. First example per machine: ",
    "d74de8b96335408a61f25ab78383f7076319dfb50f5f37b5b4050937f856e0ca":
        ". Recordings from a machine listed as reserved should not reach this step; the step that was "
        "supposed to drop them did not, and dropping them now would hide that. Re-run the step that "
        "builds this input against the current configs/reservation.yaml.",
}
# Keys kept from a config that QC reads only in part.
CONFIG_KEYS = {"configs/analysis.yaml": ("ingest_gate", "random_seed")}
PY_HEADER = ("# Copied from the lab's song-segmentation code by scripts/vendor.py: the same code, with comments\n"
             "# and docstrings removed and a few error messages reworded. Do not edit here.\n")
YAML_HEADER = ("# Copied from the lab's song-segmentation configs by scripts/vendor.py: the same settings, without\n"
               "# comments. Do not edit here.\n")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(source: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(source), *args], capture_output=True, check=True)


def show(source: Path, commit: str, path: str) -> bytes:
    return _git(source, "show", f"{commit}:{path}").stdout


def is_executable(source: Path, commit: str, path: str) -> bool:
    # --full-tree: paths from the repository root, as `git show <c>:<path>` reads them.
    out = _git(source, "ls-tree", "--full-tree", commit, "--", path).stdout.decode()
    return out.startswith("100755")


def resolve(source: Path, commit: str) -> str:
    """The full sha of the COMMIT `commit` names (a tag is peeled to its commit), or refuse."""
    try:
        _git(source, "rev-parse", "--git-dir")
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"{source} is not a git repository") from exc
    try:
        return _git(source, "rev-parse", "--verify", "--quiet",
                    f"{commit}^{{commit}}").stdout.decode().strip()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"{source} has no commit {commit!r}") from exc


def reserved_in(text: bytes | str) -> list[str]:
    """The reserved machines a reservation.yaml lists (sorted), or ["UNSET"]; refuse anything else."""
    try:
        entries = yaml.safe_load(text)["reserved_computers"]
        if entries == "UNSET":
            return ["UNSET"]
        return sorted(str(e["computer"]).strip() for e in entries)
    except (KeyError, TypeError, AttributeError) as exc:
        raise SystemExit(f"{RESERVATION} does not list reserved machines in the expected form") from exc


def source_reserved(source: Path, sha: str) -> list[str]:
    try:
        return reserved_in(show(source, sha, RESERVATION))
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"{RESERVATION} is not in {source} at {sha[:7]}; nothing was changed") from exc


class _Strip(ast.NodeTransformer):
    """Drop docstrings and replace the listed string constants."""

    def __init__(self) -> None:
        self.replaced: set[str] = set()
        self.counts: dict[str, int] = {}

    def _body(self, node):
        # Every bare string statement: docstrings, and the attribute notes that follow an assignment.
        node.body = [s for s in node.body
                     if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)
                             and isinstance(s.value.value, str))] or [ast.Pass()]
        return node

    def visit_Module(self, node):
        return self.generic_visit(self._body(node))

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = visit_Module

    def visit_Constant(self, node):
        if isinstance(node.value, str):
            h = sha256(node.value.encode("utf-8"))
            if h in STRING_REPLACEMENTS:
                self.replaced.add(h)
                self.counts[h] = self.counts.get(h, 0) + 1
                return ast.copy_location(ast.Constant(STRING_REPLACEMENTS[h]), node)
        return node


def transform(path_here: str, raw: bytes) -> tuple[bytes, set[str]]:
    """The mirrored form of a source file, and which STRING_REPLACEMENTS it used."""
    if path_here.endswith(".py"):
        strip = _Strip()
        tree = ast.fix_missing_locations(strip.visit(ast.parse(raw.decode("utf-8"))))
        twice = sorted(h[:12] for h, n in strip.counts.items() if n != 1)
        if twice:
            raise SystemExit(f"{path_here}: STRING_REPLACEMENTS {twice} match more than one string; make "
                             "each entry match exactly one before copying")
        return (PY_HEADER + ast.unparse(tree) + "\n").encode("utf-8"), strip.replaced
    if not path_here.endswith((".yaml", ".yml")):
        return raw, set()
    data = yaml.safe_load(raw)
    keep = CONFIG_KEYS.get(path_here)
    if keep is not None:
        data = {k: data[k] for k in keep}
    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100)
    return (YAML_HEADER + text).encode("utf-8"), set()


def rename(data: bytes) -> tuple[bytes, int]:
    """Forked Python files only: the package name in import statements and backticked names."""
    text, n1 = IMPORT.subn(r"\1\2recording_qc", data.decode("utf-8"))
    text, n2 = BACKTICK.subn("`recording_qc.", text)
    return text.encode("utf-8"), n1 + n2


def _write(dest: Path, data: bytes, executable: bool) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    if executable:
        os.chmod(dest, 0o755)


def _mirror(source: Path, sha: str) -> dict:
    """Read every mirrored file at `sha` first, and write only when all of them were read, so a
    commit missing one of them changes nothing here."""
    blobs, used = {}, set()
    for src, here in MIRRORED.items():
        try:
            raw = show(source, sha, src)
        except subprocess.CalledProcessError as exc:
            raise SystemExit(f"{src} is not in {source} at {sha[:7]}; nothing was changed") from exc
        out, rep_used = transform(here, raw)
        used |= rep_used
        blobs[here] = (src, raw, out, is_executable(source, sha, src))
    unused = set(STRING_REPLACEMENTS) - used
    if unused:
        raise SystemExit(f"STRING_REPLACEMENTS {sorted(h[:12] for h in unused)} no longer match any string "
                         f"at {sha[:7]}: the source wording changed; review it before copying. Nothing was "
                         "changed")
    for here, (_, _, out, exe) in blobs.items():
        _write(ROOT / here, out, exe)
    return {here: {"source": src, "source_sha256": sha256(raw), "sha256": sha256(out)}
            for here, (src, raw, out, _) in blobs.items()}


def _save(man: dict) -> None:
    MANIFEST.write_text(HEADER + yaml.safe_dump(man, sort_keys=False), encoding="utf-8")


def copy(source: Path, commit: str) -> None:
    sha = resolve(source, commit)
    reserved = source_reserved(source, sha)            # before anything is written
    present = [p for p in [MANIFEST, *(ROOT / h for h in (*MIRRORED.values(), *FORKED.values()))]
               if p.exists()]
    if present:
        raise SystemExit(f"refusing to copy over {len(present)} existing file(s), e.g. {present[0]}; "
                         "the first copy is made once, and mirrored files come in with `update`")
    mirrored = _mirror(source, sha)
    forked = {}
    for src, here in FORKED.items():
        raw = show(source, sha, src)
        out = rename(raw)[0] if src.endswith(".py") else raw
        _write(ROOT / here, out, is_executable(source, sha, src))
        forked[here] = {"source": src, "source_sha256": sha256(raw)}
    _save({"source_repository": "the lab's song-segmentation repository", "commit": sha,
           "transform_python": PYTHON,
           "reserved_computers": reserved,
           "mirrored": mirrored, "forked": forked})
    print(f"copied {len(mirrored)} mirrored and {len(forked)} forked files from {sha[:7]}")


def update(source: Path, commit: str) -> None:
    man = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    sha = resolve(source, commit)
    reserved = source_reserved(source, sha)            # before anything is written
    before = {h: r["sha256"] for h, r in man["mirrored"].items()}
    dropped = sorted(set(before) - set(MIRRORED.values()))
    if dropped:
        raise SystemExit(f"no longer in MIRRORED but still mirrored here: {dropped}. Delete those "
                         "files or move them to FORKED first, so none is left without a guard")
    edited = [h for h, s in before.items()
              if not (ROOT / h).exists() or sha256((ROOT / h).read_bytes()) != s]
    for h in edited:
        print(f"EDITED HERE, overwritten from {sha[:7]}: {h}")
    man["mirrored"] = _mirror(source, sha)
    man["commit"] = sha
    man["transform_python"] = PYTHON
    man["reserved_computers"] = reserved
    _save(man)
    local = reserved_in((ROOT / RESERVATION).read_bytes())
    if local != man["reserved_computers"]:
        print(f"RESERVED MACHINES CHANGED: the source reserves {man['reserved_computers']}, "
              f"{RESERVATION} here lists {local}. Edit it to match; tests/test_vendored.py fails until then")
    changed = [h for h, r in man["mirrored"].items() if before.get(h) != r["sha256"]]
    print(f"mirrored files now at {sha[:7]}; changed: {changed or 'none'}")


def check(source: Path, commit: str) -> int:
    man = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    sha = resolve(source, commit)
    if man.get("transform_python") != PYTHON:
        print(f"NOTE: the mirrored Python files were written by Python {man.get('transform_python')}; "
              f"this is {PYTHON}, whose ast.unparse may format differently. Run check with that version.")
    if resolve(source, man["commit"]) != man["commit"]:
        raise SystemExit(f"vendored.yaml names {man['commit']}, which is not a commit sha")
    bad = 0
    for here, rec in man["mirrored"].items():
        local = ROOT / here
        if not local.exists() or sha256(local.read_bytes()) != rec["sha256"]:
            print(f"EDITED HERE    {here}")
            bad += 1
        try:
            raw = show(source, sha, rec["source"])
        except subprocess.CalledProcessError:
            print(f"GONE UPSTREAM  {here} ({rec['source']} not at {sha[:7]})")
            bad += 1
            continue
        if sha256(transform(here, raw)[0]) != rec["sha256"]:
            print(f"DIFFERS        {here}: source at {sha[:7]}, copy from {man['commit'][:7]}")
            bad += 1
    try:
        src_res = reserved_in(show(source, sha, RESERVATION))
    except subprocess.CalledProcessError:
        src_res = ["(no reservation.yaml in the source)"]
    local_res = reserved_in((ROOT / RESERVATION).read_bytes())
    if not (src_res == local_res == man.get("reserved_computers")):
        print(f"RESERVED MACHINES DIFFER: source at {sha[:7]} {src_res}, {RESERVATION} here {local_res}, "
              f"recorded {man.get('reserved_computers')}")
        bad += 1
    moved = []
    for here, rec in man.get("forked", {}).items():
        try:
            if sha256(show(source, sha, rec["source"])) != rec["source_sha256"]:
                moved.append(here)
        except subprocess.CalledProcessError:
            moved.append(here)
    for here in moved:
        print(f"forked, source moved (information only): {here}")
    print(f"{len(man['mirrored'])} mirrored files checked against {sha[:7]}: "
          f"{'all identical' if not bad else f'{bad} difference(s)'}")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("copy", "update", "check"))
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--commit", default="HEAD")
    a = ap.parse_args(argv)
    if a.command in ("copy", "update") and a.commit == "HEAD":
        raise SystemExit(f"{a.command} needs an explicit --commit")
    if a.command == "copy":
        copy(a.source, a.commit)
        return 0
    if a.command == "update":
        update(a.source, a.commit)
        return 0
    return check(a.source, a.commit)


if __name__ == "__main__":
    sys.exit(main())
