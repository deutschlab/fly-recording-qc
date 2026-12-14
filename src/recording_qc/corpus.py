# Copied from the lab's song-segmentation code by scripts/vendor.py: the same code, with comments
# and docstrings removed and a few error messages reworded. Do not edit here.
from __future__ import annotations
import re
import warnings
from collections.abc import Iterable, Mapping
import numpy as np
import pandas as pd
from .io import get_seeded_rng
SESSION_COMPUTER_RE = re.compile('(computer_\\d+)_localhost-')

def session_group_key(session_id: str) -> str:
    s = str(session_id)
    m = re.search('(computer_\\d+)_localhost-(\\d{8})', s)
    if m:
        return f'{m.group(1)}|{m.group(2)}'
    m = re.search('localhost-(\\d{8})', s)
    return m.group(1) if m else s

def session_date_or_none(session_id: str) -> str | None:
    m = re.search('localhost-(\\d{8})', str(session_id))
    return m.group(1) if m else None

def genotype_components(pairs: Iterable[tuple[str, str | None]]) -> list[list[str]]:
    rows = [(str(g), lvl) for g, lvl in pairs]
    parent = {g: g for g, _ in rows}

    def _root(g: str) -> str:
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g
    by_level: dict[str, set[str]] = {}
    for g, lvl in rows:
        if lvl is not None:
            by_level.setdefault(str(lvl), set()).add(g)
    for genos in by_level.values():
        linked = sorted(genos)
        for g in linked[1:]:
            parent[_root(g)] = _root(linked[0])
    comp: dict[str, list[str]] = {}
    for g in parent:
        comp.setdefault(_root(g), []).append(g)
    return sorted((sorted(c) for c in comp.values()))

class SetupExclusionUndecided(ValueError):
    pass

def setup_excluded(session_id: str, setup: int, cfg: Mapping) -> bool:
    excluded = {int(x) for x in cfg['exclude_setups']}
    if setup not in excluded:
        return False
    through = str(cfg['exclude_setups_through_date'])
    m = re.search('localhost-(\\d{8})', str(session_id))
    if m is None:
        return True
    if m.group(1) <= through:
        return True
    raise SetupExclusionUndecided(f'{session_id} is setup {setup}, which assemble.exclude_setups lists, but it was recorded after exclude_setups_through_date={through} — the chamber may have changed since. Refusing to guess: run the liveness check on this recording and record the result before this chamber is used.')

def assign_group_split(group_ids: np.ndarray, fractions: tuple[float, float, float]=(0.7, 0.15, 0.15), rng: np.random.Generator | None=None, labels: tuple[str, str, str]=('train', 'val', 'test')) -> np.ndarray:
    group_ids = np.asarray(group_ids)
    if rng is None:
        rng = get_seeded_rng()
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError(f'fractions must sum to 1; got {fractions} (sum={sum(fractions)})')
    uniq = np.unique(group_ids)
    shuffled = uniq[rng.permutation(len(uniq))]
    n = len(shuffled)
    targets = np.asarray(fractions, dtype=float) * n
    counts = np.floor(targets).astype(int)
    remainder = int(n - counts.sum())
    if remainder > 0:
        order = np.argsort(-(targets - counts), kind='stable')
        counts[order[:remainder]] += 1
    cut_train = int(counts[0])
    cut_val = int(counts[0] + counts[1])
    empty = [labels[i] for i in range(3) if counts[i] == 0 and fractions[i] > 0]
    if empty:
        warnings.warn(f'assign_group_split: split(s) {empty} got 0 of {n} groups under fractions={fractions}; held-out metrics on them are undefined.', stacklevel=2)
    group_to_split = {}
    for i, grp in enumerate(shuffled):
        group_to_split[grp] = labels[0] if i < cut_train else labels[1] if i < cut_val else labels[2]
    return np.array([group_to_split[g] for g in group_ids])

def apply_leakage_safe_split(manifest: pd.DataFrame, rng: np.random.Generator, fractions: tuple[float, float, float]=(0.7, 0.15, 0.15), session_col: str='session_id', fly_col: str='fly_id') -> np.ndarray:
    for col in (session_col, fly_col):
        missing = manifest[col].isna()
        if missing.any():
            raise ValueError(f'{col} is missing on {int(missing.sum())} row(s) (index {manifest.index[missing][:5].tolist()}); a leakage-safe split cannot be asserted for a row with no {col}')
    groups = np.asarray([session_group_key(str(x)) for x in manifest[session_col]], dtype=object)
    split = assign_group_split(groups, fractions=fractions, rng=rng)
    check = manifest.assign(_split=split, _group=groups)
    for id_col in ('_group', session_col, fly_col):
        spans = check.groupby(id_col, dropna=False)['_split'].nunique()
        if not (spans == 1).all():
            raise RuntimeError(f'{id_col} leaks across splits: {spans[spans > 1].index.tolist()}')
    return split
