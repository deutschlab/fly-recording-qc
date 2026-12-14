# Copied from the lab's song-segmentation code by scripts/vendor.py: the same code, with comments
# and docstrings removed and a few error messages reworded. Do not edit here.
from __future__ import annotations
import re
from collections.abc import Iterable
from pathlib import Path
from .corpus import SESSION_COMPUTER_RE as _SHARED_SESSION_COMPUTER_RE
from .io import get_project_root, load_config
from .provenance import file_sha256
RESERVATION_YAML = 'reservation.yaml'
UNSET = 'UNSET'
_COMPUTER_RE = re.compile('computer_[1-9]\\d*')
_SESSION_COMPUTER_RE = _SHARED_SESSION_COMPUTER_RE
UNKNOWN_COMPUTER = 'unknown'

class ReservationError(RuntimeError):
    pass

class ReservationUnset(ReservationError):
    pass

class UnknownApparatus(ValueError):
    pass

class UnknownMachine(ReservationError):
    pass

class ReservedApparatus(ReservationError):
    pass

def reservation_path(config_dir: str | Path | None=None) -> Path:
    if config_dir is None:
        config_dir = get_project_root() / 'configs'
    return Path(config_dir) / RESERVATION_YAML

def load_reservation(config_dir: str | Path | None=None) -> dict:
    path = reservation_path(config_dir)
    if not path.exists():
        raise ReservationUnset(f'no {path}: the apparatus reservation is not declared. This file names the machines listed as reserved. Create it (see configs/reservation.yaml) before running anything that reads the recordings.')
    cfg = load_config(path) or {}
    if 'reserved_computers' not in cfg:
        raise ReservationUnset(f"{path} has no `reserved_computers` key. It must be present and either UNSET or an explicit list; an absent key is indistinguishable from 'reserve nothing', which is the one reading this file exists to make impossible.")
    entries = cfg['reserved_computers']
    if entries == UNSET:
        return {'reserved_computers': UNSET, 'reserved_none_reason': cfg.get('reserved_none_reason')}
    if not isinstance(entries, list):
        raise ValueError(f'{path}: `reserved_computers` must be the string {UNSET!r} or a list of {{computer, reason}} entries, got {type(entries).__name__}')
    seen: dict[str, str] = {}
    for i, e in enumerate(entries):
        if not isinstance(e, dict) or 'computer' not in e or 'reason' not in e:
            raise ValueError(f'{path}: `reserved_computers[{i}]` must be a mapping with both `computer` and `reason`, got {e!r}. The reason is required, so that an entry can be audited or safely removed later.')
        comp = str(e['computer']).strip()
        if not _COMPUTER_RE.fullmatch(comp):
            raise ValueError(f'{path}: `reserved_computers[{i}].computer` is {comp!r}; the apparatus key is `computer_N` (the machine), NOT a setup/chamber number and not a bare integer. Reserving a machine reserves both of its chambers.')
        reason = str(e['reason']).strip()
        if not reason or reason == UNSET:
            raise ValueError(f'{path}: `reserved_computers[{i}].reason` is empty or {UNSET}; state what establishes that this machine is the reserved one.')
        if comp in seen:
            raise ValueError(f'{path}: {comp} is listed twice; one entry per machine so the reason for reserving it is unambiguous')
        seen[comp] = reason
    if not seen:
        none_reason = str(cfg.get('reserved_none_reason') or '').strip()
        if not none_reason or none_reason == UNSET:
            raise ValueError(f'{path}: `reserved_computers` is an empty list but `reserved_none_reason` is not set. Reserving nothing is a legitimate decision and has to be recorded as one -- otherwise an empty list is indistinguishable from a key nobody has thought about.')
    return {'reserved_computers': seen, 'reserved_none_reason': cfg.get('reserved_none_reason')}

def reserved_computers(config_dir: str | Path | None=None) -> frozenset[str]:
    cfg = load_reservation(config_dir)
    entries = cfg['reserved_computers']
    if entries == UNSET:
        raise ReservationUnset(f"{reservation_path(config_dir)}: `reserved_computers` is {UNSET}. Refusing to proceed: an unset reservation read as 'reserve nothing' would let a reserved machine through with nothing on disk to say so. Set it in that file -- an explicit empty list with a stated reason is a legitimate answer, silence is not.")
    return frozenset(entries)

def reservation_reasons(config_dir: str | Path | None=None) -> dict[str, str]:
    cfg = load_reservation(config_dir)
    if cfg['reserved_computers'] == UNSET:
        reserved_computers(config_dir)
    return dict(cfg['reserved_computers'])

def session_computer(session_id: str) -> str:
    m = _SESSION_COMPUTER_RE.search(str(session_id))
    if m is None:
        raise UnknownApparatus(f'cannot read a machine (`computer_N`) from session id {session_id!r}, so it cannot be shown to be off the reserved machine. Refusing to assume it is: an id with no apparatus key needs its machine supplied from the delivery path before it can be used while a reservation is in force.')
    return m.group(1)

def session_computer_or_none(session_id: str) -> str | None:
    m = _SESSION_COMPUTER_RE.search(str(session_id))
    return m.group(1) if m else None

def is_reserved(session_id: str, reserved: Iterable[str]) -> bool:
    reserved = frozenset(reserved)
    if not reserved:
        return False
    return session_computer(session_id) in reserved

def assert_known_machines(sessions: Iterable[str], where: str, known: Iterable[str] | None=None, config_dir: str | Path | None=None, declared: Iterable[str] | None=None) -> None:
    known = frozenset(known if known is not None else expected_machines(config_dir))
    if not known:
        return
    stray = sorted(frozenset(declared if declared is not None else reserved_computers(config_dir)) - known)
    if stray:
        raise UnknownMachine(f'{where}: {reservation_path(config_dir)} reserves {stray}, which this rig does not have -- it is described as {sorted(known)} (from `n_setups` in configs/rig.yaml). A machine name that matches no session reserves NOTHING while every sidecar records a reservation as in force, so this is refused rather than ignored. Fix the name, or raise `n_setups` if the rig genuinely gained a machine.')
    unknown: dict[str, str] = {}
    for s in sessions:
        m = session_computer_or_none(str(s))
        if m is not None and m not in known:
            unknown.setdefault(m, str(s))
    if unknown:
        raise UnknownMachine(f'{where}: recording(s) from machine(s) {sorted(unknown)}. This rig is described as having {sorted(known)} (from `n_setups` in configs/rig.yaml); the reservation in {reservation_path(config_dir)} decides which of those are reserved and does not widen the set. First example per machine: {unknown}. Two things could be true and they need different fixes: the rig genuinely gained a machine, in which case raise `n_setups` in configs/rig.yaml and then decide in the reservation whether the new machine is held out; or this recording should not be in the corpus at all. Adding the machine to `reserved_computers` alone will NOT clear this refusal.')

def drop_reserved_recordings(recordings: list, where: str, reserved: Iterable[str] | None=None, key=lambda r: r.session, config_dir: str | Path | None=None) -> tuple[list, list[str]]:
    reserved = reserved_computers(config_dir) if reserved is None else frozenset(reserved)
    ids = [str(key(r)) for r in recordings]
    assert_known_machines(ids, where, config_dir=config_dir, declared=reserved)
    kept_ids, dropped = partition_reserved(ids, reserved)
    keep = set(kept_ids)
    return ([r for r in recordings if str(key(r)) in keep], list(dropped))

def expected_machines(config_dir: str | Path | None=None) -> frozenset[str]:
    from .rig import load_rig_config
    rig = load_rig_config(config_dir)
    if 'n_setups' not in rig:
        raise KeyError('configs/rig.yaml has no `n_setups`. It is the pinned chamber count, and the apparatus reservation derives the expected machine set from it (computer N runs chambers 2N-1 and 2N, so n_setups chambers means ceil(n_setups/2) machines). Without it there is no way to tell a machine this rig has from one it does not, and the unknown-machine guard cannot run. Add it rather than defaulting: a guessed count silently widens or narrows the set the guard compares against.')
    raw = rig['n_setups']
    if isinstance(raw, bool):
        raise ValueError(f'configs/rig.yaml `n_setups` is the boolean {raw!r}. YAML reads bare `yes`/`no`/`true` as a boolean and int() would turn it into 1 or 0, quietly shrinking this rig to one machine or none — every recording from the other machines would then be refused as unknown, and the message would blame the recordings. Write the chamber count as a number.')
    n_setups = int(raw)
    if n_setups < 1:
        raise ValueError(f'configs/rig.yaml `n_setups` is {n_setups}; a rig has at least one chamber. The bound is 1 rather than 2 because a single-chamber rig is a smaller rig, not an invalid one -- computer 1 would simply run chamber 1 alone. What is refused is a count that makes the expected machine set EMPTY, because an empty set turns the unknown-machine guard into a silent no-op, which is the one failure it exists to prevent.')
    return frozenset((f'computer_{i}' for i in range(1, -(-n_setups // 2) + 1)))

def partition_reserved(sessions: Iterable[str], reserved: Iterable[str]) -> tuple[list[str], list[str]]:
    reserved = frozenset(reserved)
    keep, drop = ([], [])
    for s in sessions:
        (drop if is_reserved(s, reserved) else keep).append(s)
    return (keep, drop)

def assert_none_reserved(sessions: Iterable[str], where: str, reserved: Iterable[str] | None=None, config_dir: str | Path | None=None) -> None:
    reserved = reserved_computers(config_dir) if reserved is None else frozenset(reserved)
    bad = sorted({str(s) for s in sessions if is_reserved(str(s), reserved)})
    if bad:
        raise ReservedApparatus(f"{where}: {len(bad)} session(s) come from a reserved machine ({sorted(reserved)}): {bad[:5]}{(' ...' if len(bad) > 5 else '')}. Recordings from a machine listed as reserved should not reach this step; the step that was supposed to drop them did not, and dropping them now would hide that. Re-run the step that builds this input against the current configs/reservation.yaml.")

def computer_counts(machines) -> dict[str, int]:
    import pandas as pd
    col = pd.Series(list(machines), dtype=object)
    col = col.where(col.notna() & (col != ''), UNKNOWN_COMPUTER)
    return {str(k): int(v) for k, v in col.value_counts().items()}

def reservation_provenance(config_dir: str | Path | None=None) -> dict:
    cfg = load_reservation(config_dir)
    entries = cfg['reserved_computers']
    return {'reservation_yaml_sha256': file_sha256(reservation_path(config_dir)), 'reserved_computers': UNSET if entries == UNSET else sorted(entries), 'reserved_reasons': None if entries == UNSET else dict(entries), 'reserved_none_reason': cfg.get('reserved_none_reason')}
