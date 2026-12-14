# Copied from the lab's song-segmentation code by scripts/vendor.py: the same code, with comments
# and docstrings removed and a few error messages reworded. Do not edit here.
from __future__ import annotations
import io as _io
import re
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import numpy as np
import pandas as pd
from .io import data_paths, get_project_root, is_os_metadata, load_config, session_base
CONDITIONS = frozenset({'fly_pair', 'empty'})

@dataclass(frozen=True)
class Recording:
    genotype: str | None
    session: str
    board1: tuple[Path, str]
    board2: tuple[Path, str]
    condition: str = 'fly_pair'

    def __post_init__(self) -> None:
        if self.condition not in CONDITIONS:
            raise ValueError(f'unknown condition {self.condition!r}; expected one of {sorted(CONDITIONS)}')

def _read_experiment_sheet(folder: Path) -> pd.DataFrame:
    for z in data_paths(folder, '*.zip'):
        with zipfile.ZipFile(z) as zf:
            sheets = sorted((n for n in zf.namelist() if n.lower().endswith('.xlsx') and (not any((is_os_metadata(part) for part in PurePosixPath(n).parts)))))
            if sheets:
                _refuse_ambiguous_sheet(sheets, f'{folder.name}/{z.name}')
                df = pd.read_excel(_io.BytesIO(zf.read(sheets[0])))
                return df.dropna(how='all').reset_index(drop=True)
    loose = data_paths(folder, '*.xlsx')
    if loose:
        _refuse_ambiguous_sheet([p.name for p in loose], folder.name)
        return pd.read_excel(loose[0]).dropna(how='all').reset_index(drop=True)
    raise FileNotFoundError(f'no experiment-list .xlsx found in {folder}')

def _refuse_ambiguous_sheet(names: list[str], where: str) -> None:
    if len(names) > 1:
        raise ValueError(f'{where} holds {len(names)} experiment sheets ({names}); this function reads the first and would silently ignore the rest, so every recording logged only in the others would lose its genotype, setup and husbandry. Keep one sheet per folder, or merge them upstream in data/raw/.')

def _find_col(columns, *needles: str) -> str | None:
    for c in columns:
        name = ' '.join(str(c).lower().split())
        if all((n in name for n in needles)):
            return c
    return None
_SHEET_NAME = re.compile('^(computer_\\d+_localhost-\\d{8}_\\d{6})(_2)?(?:_daq\\.h5)?$')

def _recording_name(row: pd.Series) -> str | None:
    for v in row:
        if not isinstance(v, str):
            continue
        m = _SHEET_NAME.match(v.strip())
        if m:
            return f"{m.group(1)}{m.group(2) or ''}_daq.h5"
    return None
_COP = re.compile('cou?pulat(?:e|es|ed|ing|ion)')
_COP_NEG_PRE = re.compile('(no|not|without|un-?success\\w*|fail\\w*|attempt\\w*)\\s+(?:\\w+\\s+){0,2}cou?pulat(?:e|es|ed|ing|ion)')
_COP_NEG_POST = re.compile("cou?pulat(?:e|es|ed|ing|ion)\\b[^.;,]*\\b(did\\s?n'?t|did not|does not|was not|were not|never|fail\\w*|un-?success\\w*|attempt\\w*|not\\s+(occur|happen|succe))")

def _logs_copulation(row: pd.Series) -> bool:
    for v in row:
        if not isinstance(v, str):
            continue
        t = v.lower()
        if not _COP.search(t):
            continue
        if _COP_NEG_PRE.search(t) or _COP_NEG_POST.search(t):
            continue
        return True
    return False

def load_experiment_metadata(folder: Path, config_dir: str | Path | None=None) -> pd.DataFrame:
    df = _read_experiment_sheet(Path(folder))
    fname = df.apply(_recording_name, axis=1)
    setup_c = _find_col(df.columns, 'setup')
    geno_c = _find_col(df.columns, 'fly1', 'genotype')
    age_c = _find_col(df.columns, 'fly1', 'age')
    temp_c = _find_col(df.columns, 'temp')
    hum_c = _find_col(df.columns, 'humid')
    date_c = _find_col(df.columns, 'date')
    unresolved = [label for label, col in (('Setup number', setup_c), ('Fly1 genotype', geno_c)) if col is None]
    if unresolved:
        raise KeyError(f'{Path(folder).name}: no column matched {unresolved} in the experiment sheet (headers: {[str(c) for c in df.columns]}). These name the chamber and the fly for every row, and a missing one is silent -- it empties the column rather than failing, so the recordings become metadata-less faults in an otherwise green run.')
    copulation = df.apply(_logs_copulation, axis=1)

    def board(name: object) -> str | None:
        if not isinstance(name, str):
            return None
        return '2' if name.endswith('_2_daq.h5') else '1'

    def num(col: str | None):
        return pd.to_numeric(df[col], errors='coerce') if col else np.nan
    out = pd.DataFrame({'source_file': fname.to_numpy(), 'session': fname.map(session_base).to_numpy(), 'board': fname.map(board).to_numpy(), 'setup': pd.to_numeric(df[setup_c], errors='coerce').astype('Int64') if setup_c else pd.array([pd.NA] * len(df), dtype='Int64'), 'genotype': df[geno_c].to_numpy() if geno_c else None, 'age_days': num(age_c), 'temperature_c': num(temp_c), 'humidity_pct': num(hum_c), 'copulation': copulation.to_numpy(), 'date': df[date_c].to_numpy() if date_c else pd.NaT})
    out = _apply_metadata_supplement(out, Path(folder), config_dir)
    return _restore_copulations(out, Path(folder), config_dir)
REQUIRED_SUPPLEMENT_COLS = ('source_file', 'session', 'board', 'setup', 'genotype', 'copulation', 'date')

def _apply_metadata_supplement(md: pd.DataFrame, folder: Path, config_dir: str | Path | None=None) -> pd.DataFrame:
    rows = [r for r in load_metadata_supplement(config_dir) if r.get('folder') == folder.name]
    if not rows:
        return md
    have = set(zip(md['session'], md['board']))
    clash = [(r['session'], r['board']) for r in rows if (r['session'], str(r['board'])) in have]
    if clash:
        raise ValueError(f'metadata_supplement.yaml would override rows the sheet already has: {clash}. The supplement is add-only; delete the row or fix the sheet upstream.')
    sup = pd.DataFrame(rows).reindex(columns=md.columns)
    missing = sorted((c for c in REQUIRED_SUPPLEMENT_COLS if sup[c].isna().any() or (sup[c].astype(str).str.strip() == '').any()))
    if missing:
        raise ValueError(f'metadata_supplement.yaml row(s) for {folder.name} omit {missing}. A missing `copulation` reads as True and a missing `genotype` drops the row from every genotype grouping, so neither may be defaulted; supply the value or delete the row.')
    non_bool = [v for v in sup['copulation'] if not isinstance(v, (bool, np.bool_))]
    if non_bool:
        raise ValueError(f"metadata_supplement.yaml row(s) for {folder.name} give copulation {non_bool!r}, which is not a boolean. Quoted 'no'/'false'/'0' are all TRUE under truthiness; write an unquoted true or false.")
    sup['board'] = sup['board'].astype(str)
    sup['setup'] = pd.to_numeric(sup['setup'], errors='coerce').astype('Int64')
    sup['copulation'] = sup['copulation'].astype(bool)
    sup['date'] = pd.to_datetime(sup['date']).astype(md['date'].dtype)
    for col in ('age_days', 'temperature_c', 'humidity_pct'):
        sup[col] = pd.to_numeric(sup[col], errors='coerce')
    return pd.concat([md, sup], ignore_index=True)

def _restore_copulations(md: pd.DataFrame, folder: Path, config_dir: str | Path | None=None) -> pd.DataFrame:
    entries = [r for r in load_copulation_restorations(config_dir) if r.get('folder') == folder.name]
    sessions = {str(s) for s in md['session']}
    entries = [e for e in entries if str(e['session']) in sessions]
    if not entries:
        return md
    keyed = {(str(s), str(b)): i for i, (s, b) in enumerate(zip(md['session'], md['board']))}
    absent = [(e['session'], e['board']) for e in entries if (str(e['session']), str(e['board'])) not in keyed]
    if absent:
        raise ValueError(f"metadata_supplement.yaml `copulation_restored` names board(s) {absent}, and {folder.name}'s sheet carries that session but not that board. This key CORRECTS a row the sheet has; adding a row the sheet lacks is what `rows:` does. Fix the board.")
    already = [(e['session'], e['board']) for e in entries if bool(md['copulation'].iloc[keyed[str(e['session']), str(e['board'])]])]
    if already:
        raise ValueError(f'metadata_supplement.yaml `copulation_restored` names {already}, but the sheet already records the copulation. The delivery has been fixed upstream; delete the entry rather than leaving it here asserting something the sheet no longer contradicts.')
    md = md.copy()
    for e in entries:
        md.iloc[keyed[str(e['session']), str(e['board'])], md.columns.get_loc('copulation')] = True
    return md

def load_copulation_restorations(config_dir: str | Path | None=None) -> list[dict]:
    if config_dir is None:
        config_dir = get_project_root() / 'configs'
    path = Path(config_dir) / 'metadata_supplement.yaml'
    if not path.exists():
        return []
    return list(load_config(path).get('copulation_restored') or [])

def load_metadata_supplement(config_dir: str | Path | None=None) -> list[dict]:
    if config_dir is None:
        config_dir = get_project_root() / 'configs'
    path = Path(config_dir) / 'metadata_supplement.yaml'
    if not path.exists():
        return []
    return list(load_config(path).get('rows') or [])

def recording_setups(folder: Path) -> dict[str, dict[str, int]]:
    md = load_experiment_metadata(folder)
    md = md[md['session'].notna() & md['setup'].notna()]
    out: dict[str, dict[str, int]] = {}
    for session, g in md.groupby('session'):
        by_board = {r.board: int(r.setup) for r in g.itertuples()}
        if {'1', '2'} <= by_board.keys():
            s1, s2 = (by_board['1'], by_board['2'])
            if s1 % 2 == 0 or s2 % 2 == 1:
                raise ValueError(f'{session}: DAQ1 is tagged setup {s1} and DAQ2 setup {s2}, but the wiring requires DAQ1=odd/left and DAQ2=even/right; a same-parity or swapped pair would reconstruct a chamber with the wrong channel map')
            out[str(session)] = {'left': s1, 'right': s2}
    return out

def control_setups(session: str) -> dict[str, int]:
    return computer_setups(session)

def computer_setups(session: str) -> dict[str, int]:
    m = re.search('computer_(\\d+)_', str(session))
    if m is None:
        raise ValueError(f"cannot read a computer number from {session!r}; the computer->setup rule needs one to place the recording's chambers")
    comp = int(m.group(1))
    from .rig import load_rig_config
    n_setups = int(load_rig_config()['n_setups'])
    left, right = (2 * comp - 1, 2 * comp)
    if not 1 <= left <= n_setups:
        raise ValueError(f'{session!r} names computer {comp}, whose chambers would be {left} and {right}; configs/rig.yaml describes {n_setups} setups. The computer->setup rule would place a chamber on a rig this repository does not describe, with no channel map behind it.')
    if right > n_setups:
        raise ValueError(f'{session!r} names computer {comp} on a {n_setups}-setup rig, so its right chamber ({right}) does not exist. A recording covers BOTH chambers of its machine, so there is no correct pair to return here — the rig description and the recording disagree about how many chambers this machine has.')
    return {'left': left, 'right': right}

def recording_copulations(folder: Path) -> dict[str, dict[int, bool]]:
    md = load_experiment_metadata(folder)
    md = md[md['session'].notna() & md['setup'].notna()]
    out: dict[str, dict[int, bool]] = {}
    for session, g in md.groupby('session'):
        out[str(session)] = {int(r.setup): bool(r.copulation) for r in g.itertuples()}
    return out

def _folder_male_genotype(folder: Path) -> str:
    df = _read_experiment_sheet(folder)
    col = _find_col(df.columns, 'fly1', 'genotype')
    if col is None:
        raise KeyError(f"{folder.name}: no 'Fly1 genotype' column in the experiment list")
    genos = sorted((str(g) for g in df[col].dropna().unique()))
    if len(genos) != 1:
        raise ValueError(f'{folder.name}: expected one male genotype, found {genos}')
    return genos[0]

def load_control_folders(config_dir: str | Path | None=None) -> set[str]:
    if config_dir is None:
        config_dir = get_project_root() / 'configs'
    path = Path(config_dir) / 'metadata_supplement.yaml'
    if not path.exists():
        return set()
    return {str(c['folder']) for c in load_config(path).get('control_folders') or []}

def fly_folders(root: Path, config_dir: str | Path | None=None) -> list[Path]:
    controls = load_control_folders(config_dir)
    return [p for p in sorted(root.iterdir()) if p.is_dir() and (not is_os_metadata(p)) and (p.name not in controls)]

def fly_recordings(recordings: list[Recording]) -> list[Recording]:
    return [r for r in recordings if r.condition == 'fly_pair']

def _is_zip(container: Path) -> bool:
    return container.suffix.lower() == '.zip'

def discover_recordings(root: Path, config_dir: str | Path | None=None, *, include_controls: bool=False) -> list[Recording]:
    controls = load_control_folders(config_dir)
    recordings: list[Recording] = []
    seen_sessions: dict[str, str] = {}
    for folder in sorted((p for p in root.iterdir() if p.is_dir() and (not is_os_metadata(p)))):
        zips = data_paths(folder, '*.zip')
        loose = data_paths(folder, '*_daq.h5')
        nested = sorted({f.parent.relative_to(folder).as_posix() for pat in ('*_daq.h5', '*.zip') for f in data_paths(folder, pat, recursive=True) if f.parent != folder})
        if nested:
            raise ValueError(f'{folder.name}: recording files live in subdirector(ies) {nested}, which this walk does not read — they would be absent from the corpus while still counted on disk. Move them up into {folder.name}/, or move a set-aside batch out of the corpus root.')
        if not zips and (not loose):
            continue
        if zips and loose:
            warnings.warn(f'{folder.name}: both .zip and loose *_daq.h5 present; reading the zip(s) and ignoring {len(loose)} loose file(s) — remove one delivery to be unambiguous', stacklevel=2)
        is_control = folder.name in controls
        if is_control:
            sheets = [p.name for p in data_paths(folder, '*.xlsx')]
            for z in data_paths(folder, '*.zip'):
                with zipfile.ZipFile(z) as zf:
                    sheets += [f'{z.name}:{n}' for n in zf.namelist() if n.lower().endswith('.xlsx') and (not any((is_os_metadata(part) for part in PurePosixPath(n).parts)))]
            if sheets:
                raise ValueError(f'{folder.name} is declared as a no-fly control in metadata_supplement.yaml but ships an experiment sheet ({sheets[0]}); a chamber with no fly logs no flies. Resolve which is right before any count is taken.')
            genotype = None
        else:
            genotype = _folder_male_genotype(folder)
        boards: dict[str, dict[str, tuple[Path, str]]] = {}
        if zips:
            for z in zips:
                with zipfile.ZipFile(z) as zf:
                    h5_names = [n for n in zf.namelist() if n.lower().endswith('.h5') and (not any((is_os_metadata(part) for part in PurePosixPath(n).parts)))]
                for name in h5_names:
                    base = name.rsplit('/', 1)[-1]
                    board = '2' if base.endswith('_2_daq.h5') else '1'
                    boards.setdefault(session_base(base), {})[board] = (z, name)
        else:
            for h5 in loose:
                base = h5.name
                board = '2' if base.endswith('_2_daq.h5') else '1'
                boards.setdefault(session_base(base), {})[board] = (h5, base)
        for session, bd in sorted(boards.items()):
            if bd.keys() == {'1', '2'}:
                if session in seen_sessions:
                    raise ValueError(f'session {session!r} appears in two genotype folders ({seen_sessions[session]} and {folder.name}); one of the two genotype labels is wrong and the corpus count would be inflated by one. Resolve the delivery before any count is taken from it')
                seen_sessions[session] = folder.name
                recordings.append(Recording(genotype, session, bd['1'], bd['2'], condition='empty' if is_control else 'fly_pair'))
            else:
                present = ' and '.join((f'board {b}' for b in sorted(bd)))
                warnings.warn(f'{folder.name}/{session}: only {present} present (need both 1 and 2) — this session is NOT in the corpus; deliver the missing board or it stays dropped', stacklevel=2)
    return recordings if include_controls else fly_recordings(recordings)

def extract_pair(rec: Recording, tmp: Path) -> Path:
    for container, inner in (rec.board1, rec.board2):
        if _is_zip(container):
            with zipfile.ZipFile(container) as zf:
                (tmp / inner.rsplit('/', 1)[-1]).write_bytes(zf.read(inner))
    c1, i1 = rec.board1
    return tmp / i1.rsplit('/', 1)[-1] if _is_zip(c1) else c1

def cleanup_pair(rec: Recording, tmp: Path) -> None:
    for container, inner in (rec.board1, rec.board2):
        if _is_zip(container):
            (tmp / inner.rsplit('/', 1)[-1]).unlink(missing_ok=True)
