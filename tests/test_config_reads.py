"""No config key may be read with a default that silently substitutes different behaviour.

A default that differs from the configured value runs silently when the key is lost or renamed: for
example `offset_source` and `correct_drift` defaulting to a mutually-consistent WRONG board alignment
that raises nothing, or `min_ai1_sharpness`/`max_abs_drift_ppm` defaulting to values that make their
own guards unfalsifiable.

A regex over one spelling (`cfg["section"].get("key", literal)`) cannot see an alias such as
`m.get(...)`, a key containing a digit, a default containing a bracket (`float("inf")`), single
quotes, a multi-line call, or another section or config. This walks the AST instead, over every `.get`/`.pop` with a literal default in `src/` and `scripts/`,
and judges any key that appears as a leaf in ANY `configs/*.yaml`.
"""
from __future__ import annotations

import ast
from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parents[1]

# Key names that also occur in a config but are read here off something that is NOT a config —
# a report, a DAS result, a DataFrame row. Keyed by (file stem, key) so a new collision has to be
# stated rather than absorbed, and so this list cannot silently excuse a real config read elsewhere.
_NOT_CONFIG_READS: set[tuple[str, str]] = set()

# A default that is REFUSED on the next line is not a silent substitution — it is a sentinel, and the
# refusal gives a better message than a bare KeyError would. Each entry names the line that refuses.
_SENTINEL_THEN_REFUSED = {
    ("rig", "fs_hz"),                    # rig.py: `if fs <= 0: raise ValueError(...)` immediately after
}


def _config_leaf_values() -> dict[str, set[str]]:
    """Every scalar leaf key across every config, mapped to the repr(s) it is configured with."""
    out: dict[str, set[str]] = {}

    def walk(node) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if not isinstance(v, (dict, list)):
                    out.setdefault(k, set()).add(repr(v))
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    for yml in sorted((_REPO / "configs").glob("*.yaml")):
        walk(yaml.safe_load(yml.read_text()))
    return out


def test_no_config_key_is_read_with_a_default_that_differs_from_the_config():
    leaves = _config_leaf_values()
    assert "hardware_only_reserved" in leaves and "min_ai1_sharpness" in leaves, (
        "the config scan found none of the keys this test exists for, so it would pass vacuously")

    offenders = []
    checked = 0
    for root in ((_REPO / "src"), (_REPO / "scripts")):
        for py in sorted(root.rglob("*.py")):
            tree = ast.parse(py.read_text())
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr in ("get", "pop") and len(node.args) == 2
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)):
                    continue
                key = node.args[0].value
                if key not in leaves or (py.stem, key) in _NOT_CONFIG_READS:
                    continue
                if (py.stem, key) in _SENTINEL_THEN_REFUSED:
                    continue
                try:
                    default = ast.literal_eval(node.args[1])
                except (ValueError, SyntaxError):
                    continue          # a non-literal default cannot be compared to a config value
                checked += 1
                if repr(default) not in leaves[key]:
                    offenders.append(
                        f"{py.relative_to(_REPO)}:{node.lineno} reads {key!r} with default "
                        f"{default!r}; the config says {sorted(leaves[key])}")

    assert checked, "the AST walk matched no config reads at all — the scan is broken, not clean"
    assert not offenders, (
        "a configured key is read with a default that is NOT its configured value, so losing or "
        "renaming the key silently substitutes different behaviour:\n  " + "\n  ".join(offenders))
