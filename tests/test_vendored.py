"""The copied audio core is unchanged, complete, and the only copy.

Mirrored files change only in the source repository and come in with `scripts/vendor.py update`; these
tests make an edit here, a dropped manifest entry, an unlisted module or a stray import of the source
package fail on every run, without the source repository.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MAN = yaml.safe_load((ROOT / "vendored.yaml").read_text(encoding="utf-8"))
_spec = importlib.util.spec_from_file_location("vendor", ROOT / "scripts" / "vendor.py")
vendor = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vendor)


def test_the_manifest_mirrors_exactly_what_vendor_py_mirrors():
    assert set(MAN["mirrored"]) == set(vendor.MIRRORED.values())
    assert {r["source"] for r in MAN["mirrored"].values()} == set(vendor.MIRRORED)
    assert len(MAN["commit"]) == 40 and int(MAN["commit"], 16) >= 0


def test_every_mirrored_file_matches_its_recorded_hash():
    changed = [p for p, rec in MAN["mirrored"].items()
               if not (ROOT / p).exists()
               or hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != rec["sha256"]]
    assert not changed, (f"edited or missing here: {changed}. Mirrored files change only in "
                         "the source repository and come in through scripts/vendor.py update")


def test_every_module_in_the_package_core_is_mirrored_or_declared_local():
    core = {f"src/recording_qc/{p.name}" for p in (ROOT / "src" / "recording_qc").glob("*.py")}
    unlisted = core - set(MAN["mirrored"]) - vendor.LOCAL_CORE
    assert not unlisted, f"modules in the core that are neither mirrored nor local: {unlisted}"


# These two test the rename and this check, so they spell the old name in strings.
_NAMES_THE_OLD_PACKAGE_ON_PURPOSE = {"tests/test_vendored.py", "tests/test_vendor_script.py"}


def test_nothing_here_imports_or_names_the_source_package():
    hits = []
    for folder in ("src", "tests", "packaging", "scripts"):
        for py in sorted((ROOT / folder).rglob("*.py")):
            rel = py.relative_to(ROOT).as_posix()
            tree = ast.parse(py.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module]
                elif (isinstance(node, ast.Constant) and isinstance(node.value, str)
                      and node.value.startswith("courtship.") and rel not in MAN["mirrored"]
                      and rel not in _NAMES_THE_OLD_PACKAGE_ON_PURPOSE):
                    names = [node.value]
                hits += [f"{rel}:{node.lineno} {n}" for n in names
                         if n == "courtship" or n.startswith("courtship.")]
    assert not hits, hits


def test_each_mirrored_file_records_its_own_source_not_a_neighbours():
    assert {h: r["source"] for h, r in MAN["mirrored"].items()} == \
        {here: src for src, here in vendor.MIRRORED.items()}


def test_the_manifest_lists_exactly_the_forked_files_vendor_py_forks():
    assert {h: r["source"] for h, r in MAN["forked"].items()} == \
        {here: src for src, here in vendor.FORKED.items()}


def test_only_the_package_init_is_local_to_the_core():
    assert vendor.LOCAL_CORE == {"src/recording_qc/__init__.py"}


def test_no_forked_file_names_the_source_package_in_any_form():
    """What the AST check above skips: the .spec, shell launchers, the workflow, configs/qc.yaml, and a
    bare "courtship" handed to importlib."""
    hits = []
    for here in vendor.FORKED.values():
        if here.endswith(".md") or here.startswith("tests/"):
            continue
        text = (ROOT / here).read_text(encoding="utf-8")
        if here.endswith((".py", ".spec")):
            for node in ast.walk(ast.parse(text)):
                if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                        and re.fullmatch(r"courtship(\.\w+)*", node.value)):
                    hits.append(f"{here}:{node.lineno} {node.value!r}")
        else:
            hits += [f"{here}:{i} {ln.strip()}" for i, ln in enumerate(text.splitlines(), 1)
                     if re.search(r"(?<![\w-])courtship(\.\w|/)|-m courtship\b", ln)]
    assert not hits, hits


def test_the_reserved_machines_here_equal_those_recorded_from_the_source():
    here = vendor.reserved_in((ROOT / vendor.RESERVATION).read_bytes())
    assert MAN["reserved_computers"] and here == MAN["reserved_computers"], (
        f"{vendor.RESERVATION} lists {here}; the song-segmentation repository reserves "
        f"{MAN['reserved_computers']}")
