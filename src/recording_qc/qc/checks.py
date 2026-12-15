"""The QC check battery: read raw DAQ recordings, run integrity checks, return a structured report.

`run_qc` walks a folder of DAQ-pair recordings and, for each pair, checks the things that must be
right before DAS reads the audio: both boards present, the saved channel order matches the wiring, the
two boards align in time, each chamber reconstructs to nine channels, no microphone is dead, nothing
clips, the DC pedestal sits where it should, and (optionally) the recording actually contains song.
Every check returns a `CheckResult` with a pass/info/unchecked/warn/fail status, so the caller can render a report
and gate DAS inference on it.

Recordings in a declared no-fly control folder (`metadata_supplement.yaml: control_folders`) are not
checked as fly recordings. They get the morning camera check instead (`recording_qc.qc.morning`), with
its own verdict, `QCReport.morning_gate`, which never moves `gate`.

Thresholds come from `configs/analysis.yaml:ingest_gate`, `configs/rig.yaml`, `configs/liveness.yaml`
and `configs/qc.yaml`, never hardcoded here.
"""

from __future__ import annotations

import json
import re
import time
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np

from ..corpus import session_date_or_none
from ..io import data_paths, get_project_root, load_analysis_config, load_config
from ..provenance import config_sha, git_commit, git_dirty
from ..recordings import _folder_male_genotype, load_control_folders, recording_setups
from ..reservation import reserved_computers, session_computer_or_none
from ..rig import (
    _ai1_lag,
    board_sync_for_files,
    channel_order_status,
    load_rig_config,
    mic_positions,
    read_board_start_offset,
    read_daq_samples,
    reconstruct_setup,
)

Status = Literal["pass", "info", "unchecked", "warn", "fail"]


@dataclass
class CheckResult:
    """One check's outcome: a name, a pass/info/unchecked/warn/fail status, a detail, and optional data."""

    name: str
    status: Status
    detail: str
    data: dict = field(default_factory=dict)


@dataclass
class ChamberReport:
    """QC for one chamber (one side of a DAQ pair): its setup label and per-chamber checks."""

    side: str
    setup: int | None
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def worst(self) -> Status:
        return _worst(c.status for c in self.checks)


@dataclass
class RecordingReport:
    """QC for one DAQ-pair recording: pair-level checks plus a report per chamber."""

    session: str
    genotype: str | None
    folder: str
    checks: list[CheckResult] = field(default_factory=list)
    chambers: list[ChamberReport] = field(default_factory=list)
    # Why this recording's report shows hardware checks only (no song, no genotype), or "" when it
    # shows everything. See `hardware_only_reason`.
    hardware_only: str = ""

    @property
    def worst(self) -> Status:
        return _worst([c.status for c in self.checks] + [ch.worst for ch in self.chambers])


@dataclass
class CameraReport:
    """The morning check of one camera: which camera, the chamber it films, its movie, and its checks."""

    camera: str
    chamber: str
    file: str | None
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def worst(self) -> Status:
        return _worst(c.status for c in self.checks)


@dataclass
class MorningReport:
    """The morning camera check of one recording in a no-fly control folder.

    `checks` holds the recording-level camera check (`video_frames`), `cameras` one report per camera.
    `folder_hidden` says why the folder path is not shown (a reserved machine), or is "" when it is.
    """

    session: str
    folder: str
    folder_hidden: str = ""
    checks: list[CheckResult] = field(default_factory=list)
    cameras: list[CameraReport] = field(default_factory=list)

    @property
    def worst(self) -> Status:
        return _worst([c.status for c in self.checks] + [cam.worst for cam in self.cameras])


@dataclass(frozen=True)
class MorningItem:
    """A recording found in a no-fly control folder: its session, folder, the label used in lists of
    sessions not checked, and whether one of its files is still being written."""

    session: str
    folder: Path
    label: str
    still_writing: bool = False


@dataclass
class QCReport:
    """The whole run: provenance, every recording's report, and one overall gate for DAS inference."""

    root: str
    generated_utc: str
    git_commit: str
    git_dirty: bool | None
    rig_config_sha: str
    n_recordings: int
    # Which checks were even attempted. A --no-finder report is otherwise byte-comparable to a full
    # one minus two entries, and a reader cannot tell the two apart.
    run_finder: bool = True
    # The fingerprint of every config that decides a status, not only the wiring: the gate, the
    # liveness thresholds, the QC settings and the finder all move verdicts.
    config_shas: dict = field(default_factory=dict)
    # The commit a packaged app was built from (its folder is not a git checkout, so `git_commit` reads
    # `unknown` there). None when run from a checkout.
    app_build: str | None = None
    # Sessions with only one board file. They are NOT in `recordings` and not in `n_recordings`, so
    # without this the report cannot distinguish "29 recordings, all clean" from "30 delivered, one
    # of which nobody can read". A warning alone is lost the moment stderr is redirected.
    unpaired_sessions: list[str] = field(default_factory=list)
    # Pairs not checked because a board file is still being written. Checked later, never reported clean.
    still_writing: list[str] = field(default_factory=list)
    recordings: list[RecordingReport] = field(default_factory=list)
    # The morning camera check of every recording in a no-fly control folder. Not in `recordings`,
    # not in `n_recordings`, and never part of `gate`.
    morning: list[MorningReport] = field(default_factory=list)
    # Control-folder recordings with a file still being written: listed, not checked.
    morning_still_writing: list[str] = field(default_factory=list)
    # Movies in a control folder with no board file of their session: listed, not checked.
    morning_not_checked: list[str] = field(default_factory=list)
    # The movie decoder (OpenCV version and its FFmpeg libraries) when the morning check ran, else None.
    video_decoder: dict | None = None

    @property
    def morning_only(self) -> bool:
        """True when the run found no fly item at all (no pair, no lone board file, no pair still being
        written) and at least one control recording: then the exit code follows `morning_gate` alone and
        the fly part is shown as empty, not as a problem. `gate` itself is unchanged."""
        return (not self.recordings and not self.unpaired_sessions and not self.still_writing
                and self.morning_gate is not None)

    @property
    def gate(self) -> Status:
        """The most severe status any recording reached: fail > warn > unchecked > info/pass.

        `unchecked` is NOT a pass. It means a chamber was never tested for a disconnected
        microphone -- which `dead_mic` structurally cannot see, because an unplugged mic still
        carries a normal electrical level -- so the run is uncertified rather than clean.

        Sessions outside `recordings` count too. A session with only one board file is a delivered
        recording nobody can read, so it warns; a pair still being written was not looked at, so it
        is `unchecked`. Without these a folder of 30 with one missing file would gate on the 29.
        A run with nothing in it at all is a `fail`: there is nothing to certify."""
        statuses = [r.worst for r in self.recordings]
        if self.unpaired_sessions:
            statuses.append("warn")
        if self.still_writing:
            statuses.append("unchecked")
        return _worst(statuses) if statuses else "fail"

    @property
    def morning_gate(self) -> Status | None:
        """The morning camera check's own verdict, ordered as `gate`; None when the run held no
        control-folder recording. A recording still being written makes it at least `unchecked`, a
        movie with no board file beside it at least `warn`."""
        if not self.morning and not self.morning_still_writing and not self.morning_not_checked:
            return None
        statuses = [m.worst for m in self.morning]
        if self.morning_still_writing:
            statuses.append("unchecked")
        if self.morning_not_checked:
            statuses.append("warn")
        return _worst(statuses)


# `unchecked` outranks `pass` because "we did not look" must never read as "we looked and it was
# fine": `mic_liveness` is the ONLY check that can see a microphone which is unplugged but carries a
# normal electrical level, and it does not always run. `info` stays level with `pass` on purpose --
# it is `song_present`'s GOOD outcome, so promoting it would gate every healthy chamber.
_ORDER = {"pass": 0, "info": 0, "unchecked": 1, "warn": 2, "fail": 3}


def _worst(statuses) -> Status:
    """The most severe status in an iterable (fail > warn > unchecked > info/pass); `pass` if empty.

    `unchecked` outranks `pass` so "we did not look" never reads as "we looked and it was fine";
    `info` stays level with `pass` because it is `song_present`'s GOOD outcome."""
    worst: Status = "pass"
    for s in statuses:
        if _ORDER[s] > _ORDER[worst]:
            worst = s
    return worst


def _load_liveness() -> dict:
    """Load `configs/liveness.yaml` (the mic-liveness thresholds)."""
    return load_config(get_project_root() / "configs" / "liveness.yaml")


def load_qc_config() -> dict:
    """Load `configs/qc.yaml` (recording length, still-being-written and windowed-silence settings)."""
    return load_config(get_project_root() / "configs" / "qc.yaml")


def _app_build() -> str | None:
    """The commit a packaged app was built from, from the `build_info.json` its build writes, else None."""
    import sys

    if not getattr(sys, "frozen", False):
        return None       # a checkout names its git commit; a stray build_info.json must not hide it
    p = get_project_root() / "build_info.json"
    if not p.exists():
        return None
    try:
        return str(json.loads(p.read_text(encoding="utf-8-sig")).get("commit") or "unknown")
    except (OSError, ValueError):
        return "unreadable build_info.json"


def _board_of(name: str) -> tuple[str, str] | None:
    """(session base, board) for a DAQ board file name, case-insensitively; None if it is not one.

    Windows globbing ignores case, so `X_DAQ.H5` and `X_2_DAQ.H5` reach here; matching only the
    lower-case spelling would split one recording into two unpaired "board 1" sessions.
    """
    low = name.lower()
    if low.endswith("_2_daq.h5"):
        return name[: -len("_2_daq.h5")], "2"
    if low.endswith("_daq.h5"):
        return name[: -len("_daq.h5")], "1"
    return None


def _still_writing(files: list[Path], qcfg: Mapping) -> set[Path]:
    """Board files that look like they are still being written: modified very recently, or growing.

    The size probe waits once for the whole folder (not per file), because Windows may not update a
    file's modified time until the writer closes it.
    """
    def stat(f: Path):
        try:
            return f.stat()
        except OSError:   # renamed or removed since the scan: certainly not finished and settled
            return None

    now = time.time()
    recent = float(qcfg["still_writing_s"])
    # abs(): a modified time in the future (a share whose clock runs ahead) is not evidence of age.
    first = {f: stat(f) for f in files}
    busy = {f for f, st in first.items() if st is None or abs(now - st.st_mtime) < recent}
    probe = float(qcfg["size_probe_s"])
    if probe > 0 and files:
        time.sleep(probe)
        for f, st in first.items():
            again = stat(f)
            if st is None or again is None or again.st_size != st.st_size:
                busy.add(f)
    return busy


def _where(folder: Path, base: str, qcfg: Mapping | None, reserved: frozenset[str] | None) -> str:
    """`folder/session` for the lists of sessions not checked, or just `session` for one that gets a
    hardware-only report: folders are often named by genotype."""
    # A partial settings dict (a direct caller, the tests) names folders as before; run_qc passes the
    # whole qc.yaml, whose hardware_only keys it has already read without a default.
    if qcfg and "hardware_only_reserved" in qcfg and hardware_only_reason(base, qcfg, reserved):
        return base
    return f"{folder.name}/{base}"


def in_control_folder(folder: Path, controls: set[str]) -> bool:
    """Whether any part of `folder`'s absolute path is a declared no-fly control folder name
    (case-insensitively, as Windows names folders). The chosen root and its parents count too."""
    return any(part.casefold() in controls for part in folder.absolute().parts)


def camera_movie_files(folder: Path, session: str, patterns: Mapping) -> dict[str, list[Path]]:
    """The files in `folder` whose name is a camera's movie name for `session` (`qc.yaml:
    camera_files`, `{session}` filled in), matched case-insensitively on the exact name, per camera."""
    want = {str(p).replace("{session}", session).casefold(): str(cam) for cam, p in patterns.items()}
    found: dict[str, list[Path]] = {cam: [] for cam in want.values()}
    for p in sorted(folder.iterdir(), key=lambda q: q.name):
        cam = want.get(p.name.casefold())
        if cam is not None and p.is_file():
            found[cam].append(p)
    return found


def _orphan_movies(root: Path, controls: set[str], morning_files: Mapping[tuple[Path, str], list[Path]],
                   qcfg: Mapping, reserved: frozenset[str] | None) -> list[str]:
    """Movies (`*.avi`) in a control folder that belong to no session with a board file there: labels for
    the report, so they are named rather than dropped. The folder is shown only when the session the name
    points to gets the full report (`hardware_only_reason`)."""
    taken = {p for files in morning_files.values() for p in files}
    out = []
    for avi in data_paths(root, "*.avi", recursive=True, case_sensitive=False):
        if avi in taken or not avi.is_file() or not in_control_folder(avi.parent, controls):
            continue
        patterns = sorted((str(v) for v in dict(qcfg["camera_files"]).values()), key=len, reverse=True)
        base = avi.name
        for pat in patterns:
            head, _, tail = pat.partition("{session}")
            if avi.name.casefold().endswith(tail.casefold()) and avi.name.casefold().startswith(head.casefold()):
                base = avi.name[len(head): len(avi.name) - len(tail)]
                break
        shown = (f"{avi.parent.name}/{avi.name}" if not hardware_only_reason(base, qcfg, reserved)
                 else avi.name)
        out.append(f"{shown} (no board file of this session beside it)")
    return sorted(out)


def _discover_pairs(root: Path, qcfg: Mapping | None = None,
                    reserved: frozenset[str] | None = None
                    ) -> tuple[list[tuple[str, Path, Path, Path]], list[str], list[str], list[MorningItem]]:
    """Every complete `_daq.h5` / `_2_daq.h5` pair under `root`, as (session, folder, daq1, daq2).

    Pairs are found by globbing and folding the `_2_daq` suffix, so this works on any folder of
    recordings, not only the training-corpus layout.

    Returns `(complete_pairs, unpaired, still_writing, morning)`. `unpaired` and `still_writing` are
    labels returned rather than only warned about: each names a session absent from every count QC
    reports, and a warning is lost the moment stderr is redirected. `morning` holds every session with
    a board file in a no-fly control folder (`in_control_folder`), paired or not: these get the morning
    camera check, never the fly checks. With `qcfg`, a morning session whose board files or camera
    movies (`qc.yaml: camera_files`) are still being written is marked so.
    """
    boards: dict[tuple[Path, str], dict[str, Path]] = {}
    controls = {c.casefold() for c in load_control_folders()}
    morning_files: dict[tuple[Path, str], list[Path]] = {}
    # Case-insensitive, as Windows names files: `X_DAQ.H5` is a board file too.
    for h5 in data_paths(root, "*_daq.h5", recursive=True, case_sensitive=False):
        parsed = _board_of(h5.name)
        if parsed is None or not h5.is_file():
            continue
        base, which = parsed
        # A no-fly control has no sheet and no song, so as a fly recording it would read as a broken
        # sheet and a silent chamber. It gets the morning camera check instead.
        if in_control_folder(h5.parent, controls):
            morning_files.setdefault((h5.parent, base), []).append(h5)
            continue
        boards.setdefault((h5.parent, base), {})[which] = h5
    pairs: list[tuple[str, Path, Path, Path]] = []
    unpaired: list[str] = []
    for (folder, base), bd in sorted(boards.items(), key=lambda kv: str(kv[0])):
        if bd.keys() == {"1", "2"}:
            pairs.append((base, folder, bd["1"], bd["2"]))
        else:
            unpaired.append(f"{_where(folder, base, qcfg, reserved)} (only board {'/'.join(sorted(bd))})")
    if unpaired:
        # NAMED, not silently skipped. A recording whose second board file has not been uploaded is
        # invisible to every count QC reports -- `n_recordings` counts complete pairs -- so a run over
        # thirty recordings would report twenty-nine with a clean gate and say nothing about the
        # thirtieth. A board-2 file can arrive separately, long after its partner. A chamber's nine
        # microphones are split across BOTH boards, so a
        # half-delivered session cannot be reconstructed at all -- it is not a degraded recording, it
        # is an absent one, and the delivery is what needs fixing.
        warnings.warn(
            f"{len(unpaired)} session(s) have only one board file and are NOT checked: "
            f"{unpaired[:5]}{' ...' if len(unpaired) > 5 else ''}. A chamber's nine microphones are "
            "split across both boards, so neither chamber of these sessions can be reconstructed — "
            "the missing file has to be delivered.", stacklevel=2)
    writing: list[str] = []
    if qcfg is not None and morning_files:
        for (folder, base), files in morning_files.items():
            files += [p for ps in camera_movie_files(folder, base, qcfg["camera_files"]).values() for p in ps]
            files += list(_video_timestamp_files(folder, base).values())
    busy: set[Path] = set()
    if qcfg is not None and (pairs or morning_files):
        busy = _still_writing([f for _, _, d1, d2 in pairs for f in (d1, d2)]
                              + [f for fs in morning_files.values() for f in fs], qcfg)
        writing = [_where(folder, base, qcfg, reserved) for base, folder, d1, d2 in pairs if {d1, d2} & busy]
        pairs = [p for p in pairs if not ({p[2], p[3]} & busy)]
    morning = [MorningItem(base, folder, _where(folder, base, qcfg, reserved), bool(set(files) & busy))
               for (folder, base), files in sorted(morning_files.items(), key=lambda kv: str(kv[0]))]
    if qcfg is not None:
        orphans = _orphan_movies(root, controls, morning_files, qcfg, reserved)
        morning += [MorningItem("", root, label, False) for label in orphans]
    return pairs, unpaired, writing, morning


def _ac_rms_rows(nine: np.ndarray) -> np.ndarray:
    """Each channel's AC level (RMS about its own mean), computed one row at a time.

    One row at a time on purpose: the whole-array form makes two full-size temporaries, and on a
    30-minute recording each is about 1.3 GB.
    """
    return np.array([float(np.std(row)) for row in nine])


def _silent_window_frac(row: np.ndarray, floor: float, w: int) -> float:
    """Share of the row's `w`-sample windows whose AC level is below `floor` (each window de-meaned)."""
    k = row.size // w
    if k == 0:
        return float(np.std(row) < floor)
    return float((row[: k * w].reshape(k, w).std(axis=1) < floor).mean())


def _dead_mic_check(nine: np.ndarray, side: str, rig, gate: dict, qcfg: Mapping | None = None
                    ) -> CheckResult:
    """Flag channels with no signal: over the whole recording, or for part of it.

    A channel whose AC level over the whole recording is below `dead_mic_abs_floor` FAILS: no
    microphone with a live amplifier reads that low (a live microphone's quietest 1 s window stays
    well above the floor). The same floor is also tested in
    `qc.yaml: dead_window_s` windows, because a microphone that stops halfway keeps a normal
    whole-file level: silent in at least `dead_fail_frac` of its windows FAILS, in any window WARNS.

    Two things it does not catch, and both matter:

    A microphone that still picks up board noise reads a normal AC level and passes here. Finding
    one needs the song-tracking check (`_mic_liveness_check`), which asks whether the mic follows
    the chamber's song during a bout.

    At the shipped thresholds the relative test never decides anything. It only binds when
    `dead_mic_peak_frac * loudest` rises above `dead_mic_abs_floor`, which is above the AC levels
    this rig produces, so the absolute floor is what fires. A mic that is quiet only compared with
    its neighbours is not flagged. `configs/analysis.yaml` carries the arithmetic. When it does bind,
    it warns: quiet compared with the others is not the same as dead.

    Non-finite channels are separated out before any threshold is applied. One NaN sample makes a
    channel's RMS NaN, `.max()` carries that into `loudest`, and every comparison against a NaN
    threshold is False -- so the chamber would report that all nine mics carry AC signal while its
    audio is broken. A non-finite channel is a data fault, not a verdict about a microphone, so it
    is reported under its own key and never sets the reference level.
    """
    ac_rms = _ac_rms_rows(nine)
    positions = [p[0] for p in mic_positions(side, rig)]

    finite = np.isfinite(ac_rms)
    nonfinite = [positions[i] for i in range(len(ac_rms)) if not finite[i]]
    if not finite.any():
        return CheckResult("dead_mic", "fail",
                           "every channel's AC level is non-finite — this chamber cannot be scored",
                           {"dead": [], "nonfinite": nonfinite, "loudest_ac_rms": None})

    loudest = float(ac_rms[finite].max())
    rel_floor = float(gate["dead_mic_peak_frac"]) * loudest
    abs_floor = float(gate["dead_mic_abs_floor"])
    dead, quiet, partly = [], [], []
    w = fail_frac = None
    if qcfg is not None:
        # Read without a default: a missing or tiny window makes every one-sample window "silent"
        # (its std is 0) and would fail every healthy microphone.
        w = round(float(qcfg["dead_window_s"]) * int(rig["fs_hz"]))
        if w < 2:
            raise ValueError(f"qc.yaml dead_window_s gives a {w}-sample window; it must be >= 2 samples")
        fail_frac = float(qcfg["dead_fail_frac"])
    for i in range(len(ac_rms)):
        if not finite[i]:
            continue
        frac = _silent_window_frac(nine[i], abs_floor, w) if w is not None else 0.0
        entry = {"position": positions[i], "ac_rms": round(float(ac_rms[i]), 5),
                 "silent_frac": round(frac, 3)}
        if ac_rms[i] < abs_floor or (fail_frac is not None and frac >= fail_frac):
            dead.append(entry)
        elif frac > 0:
            partly.append(entry)
        elif ac_rms[i] < rel_floor:
            quiet.append(entry)
    detail = {"dead": dead, "partly_silent": partly, "quiet": quiet, "nonfinite": nonfinite,
              "loudest_ac_rms": round(loudest, 5), "abs_floor": abs_floor,
              "window_s": (w / int(rig["fs_hz"])) if w is not None else None}
    parts = []
    if dead:
        parts.append(f"{len(dead)} channel(s) with no signal: {', '.join(d['position'] for d in dead)}")
    if partly:
        parts.append(f"{len(partly)} channel(s) silent for part of the recording: "
                     + ", ".join(f"{d['position']}({100 * d['silent_frac']:.0f}% of it)" for d in partly))
    if quiet:
        parts.append(f"{len(quiet)} channel(s) far quieter than the loudest: "
                     + ", ".join(d["position"] for d in quiet))
    if nonfinite:
        parts.append(f"{len(nonfinite)} with non-finite samples: {', '.join(nonfinite)}")
    if dead:
        return CheckResult("dead_mic", "fail", "; ".join(parts), detail)
    if parts:
        return CheckResult("dead_mic", "warn", "; ".join(parts), detail)
    return CheckResult("dead_mic", "pass", "all 9 mics carry signal", detail)


def _true_runs(mask: np.ndarray) -> np.ndarray:
    """Lengths of every run of consecutive True values in a 1-D bool array (empty when none)."""
    if not mask.any():
        return np.zeros(0, dtype=np.int64)
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    return edges[1::2] - edges[0::2]


def rail_saturation(ch: np.ndarray, gate: Mapping, fs: int) -> dict:
    """How one channel's raw samples sit in the amplifier's two rail bands.

    THE RAILS ARE THE AMPLIFIER'S, measured on the delivered float64 corpus, not the converter's: the
    converter spans about +-10 V, and the microphone amplifiers saturate well inside it. The high rail
    tracks each channel's own resting level -- `2 * median - rail_hi_below_2x_pedestal_v` -- and the
    low rail sits a few millivolts above 0 V for every channel. The saturated level is NOISY (several
    millivolts sample to sample), so a run of samples EXACTLY equal to the channel's extreme, which is
    what this check used to look for, essentially never occurs; that test found nothing on the corpus,
    including on channels clipped on purpose. A sample counts as railed when it lies within
    `rail_band_v` of a rail, and a saturation EVENT is a run of at least `clip_run_min` such samples.

    The median is the resting level only while the channel spends most of its time away from the rails.
    A channel stuck high for much of a recording drags its median up and moves its own high band out of
    reach; the pedestal check catches that case, because its mean leaves the idle window long before
    the median moves.

    Returns per-rail event counts, the longest railed run, the railed fraction of all samples, and the
    largest railed fraction of any `rail_window_s` window, which is what separates a channel STUCK at a
    rail from one that clips briefly on loud song.

    Thresholds are volts on the float64 delivery with its pedestal in place. A delivery in another
    format (16-bit codes, a removed pedestal) needs all three rail constants re-measured.
    """
    if ch.size == 0 or not np.isfinite(ch).all():
        # A NaN median makes every comparison False, so the channel would read as never railed: an
        # unmeasured channel reported clean. The callers screen these out; this keeps it that way.
        raise ValueError("rail_saturation needs a non-empty, finite channel")
    run_min = int(gate["clip_run_min"])
    band = float(gate["rail_band_v"])
    rail_hi = 2.0 * float(np.median(ch)) - float(gate["rail_hi_below_2x_pedestal_v"])
    rail_lo = float(gate["rail_lo_v"])
    hi, lo = ch >= rail_hi - band, ch <= rail_lo + band
    runs_hi, runs_lo = _true_runs(hi), _true_runs(lo)
    railed = hi | lo
    w = max(1, round(float(gate["rail_window_s"]) * fs))
    if railed.size <= w:
        window_frac = float(railed.mean()) if railed.size else 0.0
    else:
        c = np.cumsum(np.r_[0, railed.astype(np.int64)])
        window_frac = float((c[w:] - c[:-w]).max()) / w
    events_hi, events_lo = int((runs_hi >= run_min).sum()), int((runs_lo >= run_min).sum())
    return {"events_hi": events_hi, "events_lo": events_lo,
            "longest_run": int(max(runs_hi.max(initial=0), runs_lo.max(initial=0))),
            "railed_frac": float(railed.mean()) if railed.size else 0.0,
            "max_window_frac": window_frac,
            "rail_hi": round(rail_hi, 4), "rail_lo": round(rail_lo, 4),
            "saturating": events_hi + events_lo > 0,
            "stuck": window_frac >= float(gate["rail_stuck_frac"])}


def _clipping_check(nine: np.ndarray, side: str, rig, gate: dict) -> CheckResult:
    """Report each channel's saturation at the amplifier rails (`rail_saturation`).

    Brief saturation is NORMAL on this rig: loud song close to a microphone drives the amplifier to its
    rail in almost every chamber, and the model will meet the same audio at inference. It is therefore
    reported as `info`, with counts, and never moves the gate. What does warn is a channel STUCK at a
    rail -- railed for at least `rail_stuck_frac` of some `rail_window_s` window. No other check sees
    that: the rail's own noise keeps its AC level above the dead-mic floor, and it is not constant.

    Four conditions besides saturation are reported, and all of them warn:
      * stuck         railed for most of some window (above);
      * constant      max == min, so the channel has no dynamic range. Not clipping;
      * non-finite    a NaN or inf anywhere. NaN passes through both max and min, and comparing it
                      against itself is False, so without this branch the channel would match
                      neither of the tests above and drop out of the report altogether;
      * empty         no samples at all, which would otherwise raise inside `.max()`.
    All findings are reported together, because `report.render_html` shows only the message. If one
    condition short-circuited the others, a real fault would survive in the JSON and vanish from the
    page a person actually reads.
    """
    fs = int(rig["fs_hz"])
    positions = [p[0] for p in mic_positions(side, rig)]
    clipped, stuck, constant, nonfinite, empty = [], [], [], [], []
    for i in range(nine.shape[0]):
        ch = nine[i]
        if ch.size == 0:                      # `.max()` on an empty array raises, aborting the run
            empty.append(positions[i])
            continue
        hi_i, lo_i = float(ch.max()), float(ch.min())
        # NaN/inf propagates through max AND min, and `nan <= nan` is False -- so without this
        # branch a non-finite channel falls through BOTH tests and vanishes from the report
        # entirely, leaving the chamber reading clean. That is worse than a wrong label.
        if not (np.isfinite(hi_i) and np.isfinite(lo_i)):
            nonfinite.append(positions[i])
            continue
        if hi_i == lo_i:
            constant.append(positions[i])
            continue
        sat = rail_saturation(ch, gate, fs)
        if sat["stuck"]:
            stuck.append({"position": positions[i], "max_window_frac": round(sat["max_window_frac"], 3),
                          # A channel sitting near 0 V lands in the LOW rail band, but it is not a mic
                          # driven to its rail; it is an input that is not acquiring. Say which.
                          "near_zero_v": bool(np.median(ch) <= sat["rail_lo"] + float(gate["rail_band_v"]))})
        if sat["saturating"]:
            clipped.append({"position": positions[i], **{k: v for k, v in sat.items()
                                                          if k not in ("saturating", "stuck")}})
    detail = {"clipped": clipped, "stuck": stuck, "constant": constant, "nonfinite": nonfinite,
              "empty": empty, "n_channels": int(nine.shape[0])}
    faults = []
    if stuck:
        at_zero = [s for s in stuck if s["near_zero_v"]]
        at_rail = [s for s in stuck if not s["near_zero_v"]]
        if at_rail:
            faults.append(f"{len(at_rail)} channel(s) STUCK at an amplifier rail: "
                          + ", ".join(f"{s['position']}({100 * s['max_window_frac']:.0f}% of a "
                                      f"{float(gate['rail_window_s']):g} s window)" for s in at_rail))
        if at_zero:
            faults.append(f"{len(at_zero)} channel(s) sitting at about 0 V (not acquiring): "
                          + ", ".join(s["position"] for s in at_zero))
    if constant:
        faults.append(f"{len(constant)} constant (no dynamic range): {', '.join(constant)}")
    if nonfinite:
        faults.append(f"{len(nonfinite)} with non-finite samples: {', '.join(nonfinite)}")
    if empty:
        faults.append(f"{len(empty)} with no samples: {', '.join(empty)}")
    brief = ([f"{len(clipped)} channel(s) briefly saturate at an amplifier rail, normal for loud song "
              "near a microphone: " + ", ".join(
                  f"{c['position']}({c['events_hi'] + c['events_lo']} events, longest {c['longest_run']})"
                  for c in clipped)] if clipped else [])
    if faults:
        return CheckResult("clipping", "warn", "; ".join(faults + brief), detail)
    if brief:
        return CheckResult("clipping", "info", brief[0], detail)
    return CheckResult("clipping", "pass", "no channel reaches an amplifier rail", detail)


def _pedestal_check(nine: np.ndarray, side: str, rig) -> CheckResult:
    """Flag channels whose DC pedestal sits outside the expected idle window.

    Each channel idles near ~1.87 V before the pipeline removes the offset. A mean far outside the
    configured window is a miswired channel or one that is not acquiring, not a real pedestal.

    Non-finite channels are split out for the same reason as in the sibling checks, and for one
    that is specific here: a NaN mean is not inside `[lo, hi]`, so it would be reported as outside
    the idle window with a literal `nan` as its value. `json.dumps` writes that as a bare `NaN`,
    which is not valid JSON, and this report is what the DAS-inference gate reads.
    """
    lo, hi = (float(v) for v in rig["daq_dc_pedestal_v"])
    means = nine.mean(axis=1)
    positions = [p[0] for p in mic_positions(side, rig)]
    finite = np.isfinite(means)
    nonfinite = [positions[i] for i in range(len(means)) if not finite[i]]
    off = [
        {"position": positions[i], "mean_v": round(float(means[i]), 3)}
        for i in range(len(means))
        if finite[i] and not (lo <= means[i] <= hi)
    ]
    detail = {"off": off, "nonfinite": nonfinite}
    parts = []
    if off:
        parts.append(f"{len(off)} channel(s) outside {lo}-{hi} V idle window: "
                     + ", ".join(f"{o['position']}({o['mean_v']}V)" for o in off))
    if nonfinite:
        parts.append(f"{len(nonfinite)} with a non-finite mean: {', '.join(nonfinite)}")
    if parts:
        return CheckResult("dc_pedestal", "warn", "; ".join(parts), detail)
    return CheckResult("dc_pedestal", "pass", f"all pedestals within {lo}-{hi} V", detail)


def _plain_scorable(reason: str) -> str:
    """`liveness.scorable`'s reason in the report's words: "only 1.5 s of loud pulse song (the test
    needs 5 s)". The raw reason is kept in the check's data; an unrecognised one is shown as it is."""
    m = re.match(r"only ([0-9.]+) s of (song|quiet) \(need ([0-9.]+)\)", reason)
    if not m:
        return reason
    what = "loud pulse song" if m.group(2) == "song" else "time without song"
    return f"only {float(m.group(1)):.1f} s of {what} (the test needs {float(m.group(3)):g} s)"


def _mic_liveness_check(nine: np.ndarray, side: str, rig: dict, live: dict,
                        amber: float | None = None) -> CheckResult:
    """The reliable dead-mic test: does each mic follow the chamber's song during a bout?

    During a song bout every live mic in the chamber lights up together, so their song-band envelopes
    correlate strongly. A microphone that is not transducing does not follow the song and its envelope
    stays flat, even though its channel may still read a normal board level (which is why the plain
    AC-RMS check misses it). It flags any mic whose correlation with the chamber falls below
    `dead_max`, and REPORTS the raw level (`dead_rms`) beside it.

    The level is reported, never diagnosed. An unplugged microphone, a half-seated connector, a
    blocked port, a torn diaphragm and a mic that is connected but no longer transducing all look
    the same here. Telling them apart needs a bench check, not audio, so nothing in this check may
    name a physical cause.

    Every step comes from `recording_qc.liveness`, the single implementation this shares with the
    lab's song-segmentation code. Four of those steps decide verdicts on their own and
    must not be reimplemented here: the RMS window comes from the config; decimation is filtered, not
    bare striding; the reference is a median over per-channel normalised envelopes that EXCLUDES the
    microphone being scored, since including it can push its own score to 1.00; and the scored window
    is chosen by song content, not by broadband energy, which would maximise loudness instead. The
    "did it sing" gate is the duration gate `scorable`, never a correlation threshold — correlation
    cannot express "there was enough song to test".
    """
    from ..liveness import (
        mic_song_corr,
        scorable,
        song_active_mask,
        song_band_envelope,
        song_window,
    )

    fs = int(rig["fs_hz"])
    positions = [p[0] for p in mic_positions(side, rig)]
    dead_max, dead_rms = float(live["dead_max"]), float(live["dead_rms"])

    try:
        env, env_fs = song_band_envelope(nine, fs, tuple(live["song_band_hz"]),
                                         rms_ms=float(live["rms_ms"]),
                                         decimate_q=int(live["decimate_q"]))
        mask = song_active_mask(env, active_mult=float(live["active_mult"]))
        ok, reason = scorable(mask, env_fs, min_song_s=float(live["min_song_s"]),
                              min_quiet_s=float(live["min_quiet_s"]))
        if not ok:
            return CheckResult("mic_liveness", "unchecked",
                               f"not enough song to test the microphones: {_plain_scorable(reason)}",
                               {"reason": reason})
        win = env[:, song_window(mask, seg_frames=int(float(live["seg_seconds"]) * env_fs))]
    except ValueError as exc:
        # Undetermined is not a verdict. A chamber we cannot score must never read as a fault.
        return CheckResult("mic_liveness", "unchecked", f"cannot test mic liveness: {exc}",
                           {"reason": str(exc)})

    corrs = mic_song_corr(win)
    finite = np.isfinite(corrs)
    corr_by_pos = {positions[i]: (round(float(corrs[i]), 2) if finite[i] else None)
                   for i in range(len(corrs))}
    base = {"chamber_tracking": round(float(np.nanmedian(corrs)), 2) if finite.any() else None,
            "corr_by_pos": corr_by_pos, "dead_max": dead_max, "scorable": reason,
            "undetermined": [positions[i] for i in range(len(corrs)) if not finite[i]],
            "amber": amber}

    raw_rms = _ac_rms_rows(nine)
    med_raw = float(np.median(raw_rms))
    flagged = [
        {"position": positions[i], "song_corr": round(float(corrs[i]), 2),
         "kind": ("low song-tracking, channel level normal" if raw_rms[i] >= dead_rms * med_raw
                  else "low song-tracking, channel level also low")}
        for i in range(len(corrs)) if finite[i] and corrs[i] < dead_max
    ]
    if flagged:
        names = ", ".join(f"{f['position']}({f['song_corr']}, {f['kind']})" for f in flagged)
        return CheckResult("mic_liveness", "warn", f"{len(flagged)} mic(s) not tracking the song: {names}",
                           {**base, "flagged": flagged})
    if not finite.all():
        return CheckResult("mic_liveness", "warn",
                           f"{int((~finite).sum())} mic(s) undetermined: {base['undetermined']}", base)
    return CheckResult("mic_liveness", "pass",
                       f"all 9 mics track the song ({reason})", base)


def _song_presence_check(nine: np.ndarray, setup: int | None, session: str, fs: int) -> CheckResult:
    """Run the finder and report whether the chamber contains any candidate song at all.

    This is a sanity read, not a measurement: the finder is a recall-biased proposer, so zero candidates
    across a whole recording almost always means the audio is empty or wrong, not that the fly was
    silent.
    """
    from ..song_finder import find_song, load_song_finder_config

    cands = find_song(nine, fs, setup if setup is not None else 0, session, load_song_finder_config())
    n_pulse = int((cands["pulse_sine"] == "pulse").sum())
    n_sine = int((cands["pulse_sine"] == "sine").sum())
    if n_pulse + n_sine == 0:
        return CheckResult("song_present", "warn", "finder found no candidate song in this chamber",
                           {"n_pulse": 0, "n_sine": 0})
    return CheckResult("song_present", "info",
                       f"{n_pulse} pulse + {n_sine} sine candidate range(s)",
                       {"n_pulse": n_pulse, "n_sine": n_sine})


# Checks whose status and wording come from the hardware alone. Every other check is song-dependent
# and does not run in a hardware-only report.
HARDWARE_CHECKS = ("read_and_channel_order", "recording_length", "board_sync", "board_continuity",
                   "video_frames", "metadata", "reconstruct", "dc_pedestal", "dead_mic", "clipping")
# In a hardware-only report these keep their status (dead_mic: only its song-independent part) and
# the positions of affected microphones, but lose every measured value: `clipping` counts brief
# saturation, which is loud song; `dead_mic` gives per-channel AC levels, which song raises;
# `dc_pedestal` gives each channel's mean, which loud song near a rail moves in the last digits;
# `metadata` can name the experiment sheet. clipping's `warn` (a channel stuck at a rail) is kept:
# reaching rail_stuck_frac 0.5 of a 1 s window takes a sine driven past full scale for half a second,
# and a pulse train's gaps keep it well below. Song touches the rail; it does not stick.
_WITHHELD_DETAIL = ("dead_mic", "clipping", "metadata", "dc_pedestal")


def hardware_only_reason(session: str, qcfg: Mapping, reserved: frozenset[str] | None = None) -> str:
    """Why `session` gets a hardware-only report, or "" when it gets the full one.

    A session in `qc.yaml: hardware_only_sessions` always does. With `hardware_only_reserved` on, so
    does a session recorded on a reserved machine (`configs/reservation.yaml`) and, while any machine
    is reserved, a session whose id names no machine (it cannot be shown to be off the reserved one).
    `reserved` is the reserved set, read once per run; None reads it here.
    """
    if not qcfg:
        return ""                     # no QC settings at all (a direct caller): the full report
    if session in set(qcfg["hardware_only_sessions"] or []):
        return "listed in qc.yaml: hardware_only_sessions"
    # Read without a default: a lost key must stop the run, not quietly show a reserved machine's song.
    if not qcfg["hardware_only_reserved"]:
        return ""
    reserved = reserved_computers() if reserved is None else reserved
    if not reserved:
        return ""
    machine = session_computer_or_none(session)
    if machine is None:
        return "no machine in the session id, so it cannot be shown to be off the reserved machine"
    if machine in reserved:
        return f"recorded on {machine}, a reserved machine"
    return ""


def _positions(items) -> list:
    return [x["position"] if isinstance(x, dict) else x for x in items or []]


def _scrub(text: str, folder: Path | None) -> str:
    """`text` with the recording's folder path replaced: error messages from the OS and h5py quote the
    full path, and folders are often named by genotype. Only whole paths are replaced, so a short
    folder name never rewrites an ordinary word."""
    if folder is None:
        return text
    for s in sorted({str(folder), str(folder.resolve())} - {"", "."}, key=len, reverse=True):
        text = text.replace(s, "<recording folder>")
    return text


def _scrub_value(v, folder: Path | None):
    """`v` with the folder path replaced in every string it holds, inside dicts, lists and tuples too."""
    if isinstance(v, str):
        return _scrub(v, folder)
    if isinstance(v, dict):
        return {k: _scrub_value(x, folder) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return type(v)(_scrub_value(x, folder) for x in v)
    return v


def _scrub_check(c: CheckResult, folder: Path | None) -> CheckResult:
    """The check with the folder path replaced in its detail and in every string of its data."""
    return CheckResult(c.name, c.status, _scrub(c.detail, folder), _scrub_value(dict(c.data or {}), folder))


def _hardware_only(report: RecordingReport, reason: str, folder: Path | None = None) -> RecordingReport:
    """The same report with song content removed: no genotype, no folder path (folders are often
    named by genotype, so it is also scrubbed from every kept detail and error), no measured value
    that song can change, and `clipping`'s `info` (brief saturation on loud song) read as `pass`. A
    check that crashed keeps its error text, scrubbed."""
    def redact(c: CheckResult) -> CheckResult:
        if c.name == "mic_liveness":
            return CheckResult(c.name, "unchecked", "not run: hardware-only report (" + reason + ")")
        if c.name not in _WITHHELD_DETAIL or "error" in (c.data or {}):
            return _scrub_check(c, folder)
        status: Status = "pass" if c.name == "clipping" and c.status == "info" else c.status
        d, kept = c.data or {}, {}
        if c.name == "dead_mic":
            # Song can never CREATE a finding here: a channel with no signal, or silent below the
            # absolute floor for part of the run. It could hide one only on a channel whose own noise
            # is under the floor yet still picks up song, and a live channel's quietest song-free 1 s
            # window stays well above the floor. "Far quieter than the loudest" is dropped,
            # because loud song raises the loudest channel and would turn that warning ON.
            kept = {k: [{"position": p} for p in _positions(d.get(k))] for k in ("dead", "partly_silent")}
            kept["nonfinite"] = _positions(d.get("nonfinite"))
            status = ("fail" if kept["dead"] or ("loudest_ac_rms" in d and d["loudest_ac_rms"] is None)
                      else "warn" if kept["partly_silent"] or kept["nonfinite"] else "pass")
        elif c.name == "dc_pedestal":
            kept = {"off": [{"position": p} for p in _positions(d.get("off"))],
                    "nonfinite": _positions(d.get("nonfinite"))}
        elif c.name == "clipping":
            kept = {"stuck": [{"position": x["position"], "near_zero_v": x.get("near_zero_v", False)}
                              for x in d.get("stuck", [])],
                    **{k: list(d.get(k, [])) for k in ("constant", "nonfinite", "empty")}}
        named = sorted({p for v in kept.values() for p in _positions(v)})
        detail = (f"{status}; measured values are not shown in a hardware-only report"
                  + (f" (microphones: {', '.join(named)})" if named else ""))
        return CheckResult(c.name, status, detail, kept)
    report.genotype = None
    report.folder = ""
    report.hardware_only = reason
    report.checks = [redact(c) for c in report.checks if c.name in HARDWARE_CHECKS]
    for ch in report.chambers:
        ch.checks = [redact(c) for c in ch.checks if c.name in HARDWARE_CHECKS + ("mic_liveness",)]
    return report


def _guarded(name: str, on_error: Status, fn: Callable[..., CheckResult], *args) -> CheckResult:
    """Run one check; if it raises, report THAT as the check's result instead of aborting the folder.

    Without this, one unreadable file (a lock, a dropped network share, too little memory) would end
    the whole run and lose every recording already checked.
    """
    try:
        return fn(*args)
    except Exception as exc:  # noqa: BLE001 -- any failure is reported in place, never swallowed
        msg = f"{type(exc).__name__}: {exc}"
        return CheckResult(name, on_error, f"the check could not run: {msg}", {"error": msg})


def _check_recording(session: str, folder: Path, daq1: Path, daq2: Path, rig: dict, gate: dict,
                     live: dict, run_finder: bool, qcfg: Mapping | None = None,
                     reserved: frozenset[str] | None = None) -> RecordingReport:
    """Run every pair-level and chamber-level check for one recording, catching data faults per check."""
    reason = hardware_only_reason(session, qcfg or {}, reserved)
    if reason:
        report = _check_recording_full(session, folder, daq1, daq2, rig, gate, live, False, qcfg)
        return _hardware_only(report, reason, folder)
    return _check_recording_full(session, folder, daq1, daq2, rig, gate, live, run_finder, qcfg)


def _check_recording_full(session: str, folder: Path, daq1: Path, daq2: Path, rig: dict, gate: dict,
                          live: dict, run_finder: bool, qcfg: Mapping | None = None) -> RecordingReport:
    genotype, setups, meta_errors, sheet_found = None, {}, [], False
    try:
        genotype = _folder_male_genotype(folder)
    except FileNotFoundError:
        genotype = None   # no experiment sheet at all: reported as `info` below, not as a broken sheet
    except Exception as exc:  # noqa: BLE001 -- reported in the metadata row below
        meta_errors.append(f"genotype: {type(exc).__name__}: {exc}")
    try:
        setups = recording_setups(folder).get(session, {})
        sheet_found = True
    except FileNotFoundError:
        setups = {}       # no experiment sheet at all: reported as `info` below
    except Exception as exc:  # noqa: BLE001 -- reported in the metadata row below
        meta_errors.append(f"setup numbers: {type(exc).__name__}: {exc}")

    report = RecordingReport(session=session, genotype=genotype, folder=str(folder))
    fs = int(rig["fs_hz"])

    # 1. Read both boards. read_daq_samples asserts the saved channel order against the wiring, so a
    #    reordered file (wrong mic identity) fails here.
    try:
        d1 = read_daq_samples(daq1, rig)
        d2 = read_daq_samples(daq2, rig)
    except Exception as exc:  # noqa: BLE001 -- the read failing IS the finding
        report.checks.append(CheckResult("read_and_channel_order", "fail", f"{type(exc).__name__}: {exc}"))
        return report
    # SAY WHICH HAPPENED. `read_daq_samples` refuses a file whose `analog_chans_in` disagrees with
    # `rig.yaml`, but it skips the comparison entirely when the attribute is absent or unparseable --
    # and the positional `channel_map` then reads whatever column order the file happens to have,
    # i.e. possibly the wrong physical microphone. Reporting "matches the wiring" for a file nothing
    # was compared against is the one claim in this battery that cannot be recovered from later: the
    # mic identity is wrong in every downstream artifact and nothing says so.
    report.checks.append(_guarded("read_and_channel_order", "fail",
                                  _channel_order_result, daq1, daq2, rig))

    # 1b. Length. Two boards cut short by the same amount reconstruct cleanly and pass every other
    #     check, on however many minutes were recorded.
    if qcfg is not None:
        secs = min(d1.shape[1], d2.shape[1]) / fs
        need = float(qcfg["min_recording_s"])
        info_len = {"seconds": round(secs, 1), "min_seconds": need}
        if secs < need:
            report.checks.append(CheckResult(
                "recording_length", "warn",
                f"{secs / 60:.1f} min recorded ({secs:.0f} s), shorter than the expected "
                f"{need:.0f} s — the acquisition may have stopped early", info_len))
        else:
            report.checks.append(CheckResult("recording_length", "pass",
                                             f"{secs / 60:.1f} min recorded", info_len))

    # 2. Board sync: the start offset AND the clock drift, from whatever source rig.yaml's `board_sync`
    #    names. This runs before anything else, so it is where a bad sync must become impossible to
    #    miss -- a flat ai1 lock returns a confident WRONG lag (one broken input returns it
    #    sign-flipped), so `measure_board_sync`'s gates must surface as `fail`, not be softened.
    #    With the ai1 source, `board_sync_for_files` also reads `systemtime` and refuses a pair whose
    #    two sources disagree beyond `max_board_offset_samples` (or whose systemtime is missing): that
    #    refusal is a `fail` here too, because it says the two files may not be one recording.
    try:
        sync = board_sync_for_files(daq1, daq2, rig)
    except Exception as exc:  # noqa: BLE001 -- a refused sync IS the finding
        report.checks.append(CheckResult("board_sync", "fail", f"{type(exc).__name__}: {exc}"))
        return report
    report.checks.append(_guarded("board_sync", "warn", _sync_result, sync, daq1, daq2, rig, gate))
    if qcfg is not None:
        report.checks.append(_guarded("board_continuity", "warn", _board_continuity, d1, d2, rig, qcfg))
        report.checks.append(_guarded("video_frames",
                                      "fail" if timestamps_required(session, qcfg) else "warn",
                                      _video_frames, folder, session, qcfg))

    if meta_errors:
        report.checks.append(CheckResult(
            "metadata", "warn",
            "an experiment sheet was found but could not be used: " + "; ".join(meta_errors)
            + " — chambers are labelled left/right", {"errors": meta_errors}))
    elif sheet_found and not setups:
        report.checks.append(CheckResult(
            "metadata", "warn",
            "the experiment sheet has no setup numbers for both boards of this session — chambers are "
            "labelled left/right", {"errors": ["no setup rows for this session"]}))
    elif not setups:
        # INFO, not warn: a fresh recording on a rig computer usually has no sheet beside it, and a
        # warning on every run would teach people to ignore yellow -- which is the colour a
        # disconnected microphone (`mic_liveness`) can at most reach.
        report.checks.append(CheckResult("metadata", "info",
                                         "no experiment sheet for this session; chambers are labelled "
                                         "left/right"))

    # 3. Reconstruct both chambers, then free the two board arrays before the per-chamber checks.
    offset = int(sync["offset_samples"])
    # A failure is kept as TEXT: an exception object holds its traceback, whose frames hold both board
    # arrays, so `del d1, d2` below would free nothing while the other chamber is checked.
    nines: dict[str, np.ndarray | str] = {}
    for side in ("left", "right"):
        try:
            nines[side] = reconstruct_setup(d1, d2, side, rig, offset, sync["drift_ppm"], t0_samples=0)
        except Exception as exc:  # noqa: BLE001 -- reported per chamber below
            nines[side] = f"{type(exc).__name__}: {exc}"
    del d1, d2

    for side in ("left", "right"):
        setup = setups.get(side)
        cham = ChamberReport(side=side, setup=setup)
        nine = nines.pop(side)
        if isinstance(nine, str):
            cham.checks.append(CheckResult("reconstruct", "fail", nine))
            report.chambers.append(cham)
            continue
        cham.checks.append(CheckResult("reconstruct", "pass", f"9 channels, {nine.shape[1]} samples"))
        cham.checks.append(_guarded("dc_pedestal", "fail", _pedestal_check, nine, side, rig))
        cham.checks.append(_guarded("dead_mic", "fail", _dead_mic_check, nine, side, rig, gate, qcfg))
        cham.checks.append(_guarded("clipping", "fail", _clipping_check, nine, side, rig, gate))
        if not run_finder:
            # EMITTED, not omitted. With no row at all the chamber's worst status is `pass` and the
            # gate reads clean for a chamber nothing ever checked for a disconnected microphone --
            # which `dead_mic` structurally cannot see, because an unplugged mic still carries a
            # normal electrical level.
            cham.checks.append(CheckResult(
                "mic_liveness", "unchecked",
                "SKIPPED: the song checks were turned off, so no mic was tested for song tracking"))
        else:
            cham.checks.append(_guarded("mic_liveness", "warn",
                                        _mic_liveness_check, nine, side, rig, live,
                                        (qcfg or {}).get("liveness_amber_corr")))
            cham.checks.append(_guarded("song_present", "warn",
                                        _song_presence_check, nine, setup, session, fs))
        nine = None  # release this chamber before the next one is checked
        report.chambers.append(cham)
    return report


def _channel_order_result(daq1: Path, daq2: Path, rig: dict) -> CheckResult:
    """The `read_and_channel_order` row: verified, disagreeing, or not checkable from the files."""
    order = {b: channel_order_status(p, rig) for b, p in (("1", daq1), ("2", daq2))}
    if set(order.values()) == {"verified"}:
        return CheckResult("read_and_channel_order", "pass",
                           "both boards read; channel order verified against rig.yaml",
                           {"channel_order": order})
    if "mismatch" in order.values():
        # Unreachable while `read_daq_samples` runs first and raises on the same condition -- kept
        # because "we did not check" and "we checked and it disagrees" are different report lines,
        # and a future reordering of this battery must not turn the second one into the first.
        bad = sorted(b for b, v in order.items() if v == "mismatch")
        return CheckResult(
            "read_and_channel_order", "fail",
            f"board {'/'.join(bad)} records a channel order that DISAGREES with rig.yaml ({order}); "
            "the positional channel map would name the wrong microphone", {"channel_order": order})
    bad = sorted(b for b, v in order.items() if v != "verified")
    return CheckResult(
        "read_and_channel_order", "unchecked",
        f"both boards read, but board {'/'.join(bad)} records NO usable channel order "
        f"({order}) — the wiring was NOT verified and the positional channel map may name the "
        "wrong microphone", {"channel_order": order})


def _fine_ai1_lag(a: np.ndarray, b: np.ndarray, max_lag: int) -> tuple[float, float]:
    """`_ai1_lag`'s integer lag plus a fraction from the correlation at lag-1, lag and lag+1.

    ai1 is a binary pulse train, so the lag at each pulse edge is a whole number of samples and, with
    the boards' clock drift, steps by one sample every 1/|drift|. Over a window the correlation peak is
    a mix of triangular peaks at neighbouring lags, and the fraction is the share of the window after a
    step: a window-long average of that staircase, not sub-sample timing. The equiangular (V-shaped)
    fit is the exact one for a triangular peak, where a parabola reads low.
    """
    lag, sharp = _ai1_lag(a, b, max_lag)
    a = np.asarray(a, dtype=np.float64) - float(np.mean(a))
    b = np.asarray(b, dtype=np.float64) - float(np.mean(b))

    def corr(k: int) -> float:                      # the same convention: sum_n a[n + k] * b[n]
        return (float(np.dot(a[k:], b[:len(b) - k])) if k >= 0
                else float(np.dot(a[:len(a) + k], b[-k:])))
    cm, c0, cp = corr(lag - 1), corr(lag), corr(lag + 1)
    den = 2.0 * (c0 - min(cm, cp))
    frac = (cp - cm) / den if den > 0 else 0.0
    return lag + float(np.clip(frac, -0.5, 0.5)), sharp


def _largest_step(t: np.ndarray, lag: np.ndarray) -> tuple[float, int, float]:
    """The largest single step in the lag: for every split between neighbouring probes (including the
    first and the last pair), fit lag = a + b*t + step*[after the split]. Returns (step, j, b): the step
    lies between probes j and j + 1, and b is the drift (samples per second) of that same fit, which a
    large step does not tilt the way it tilts a plain straight line."""
    best, at, slope = 0.0, 0, 0.0
    for j in range(len(t) - 1):
        x = np.column_stack([np.ones_like(t), t, (np.arange(len(t)) > j).astype(float)])
        coef = np.linalg.lstsq(x, lag, rcond=None)[0]
        if abs(coef[2]) > abs(best):
            best, at, slope = float(coef[2]), j, float(coef[1])
    return best, at, slope


def _board_continuity(d1: np.ndarray, d2: np.ndarray, rig: dict, qcfg: Mapping) -> CheckResult:
    """Do the two boards stay in step through the whole run, or does one drop or gain samples midway?

    `board_sync` measures the lag between the boards from `ai1` in one window at each end and draws a
    straight line between them: a smooth clock drift. A gap on one board (samples dropped or added
    mid-run) passes those two windows and is spread over the run by that line, so after the correction
    the two boards' microphones are misaligned on both sides of it. This measures the same lag in
    windows spread evenly from `board_sync`'s first window to its last (`_fine_ai1_lag`), finds the
    largest single step on top of a straight line (`_largest_step`), and warns above
    `board_gap_warn_samples`.

    What it can and cannot see, measured (`configs/qc.yaml`): a gap of two samples or more anywhere
    except in about the first 10 s and last 15 s of the run (inside board_sync's own end windows), and a
    one-sample gap except in about the first 45 s and last 40 s, when the boards drift by at least
    `board_gap_min_abs_drift_ppm`. Below that drift the staircase steps of the clock drift are too far
    apart to tell from a gap, so the check reports "not tested". ai1 cannot tell which board slipped.
    """
    fs = int(rig["fs_hz"])
    col = list(rig["analog_chans_in"]).index("ai1")
    max_lag = int(rig["max_board_offset_samples"])
    n_win = round(float(qcfg["board_gap_window_s"]) * fs)
    min_probes = int(qcfg["board_gap_min_probes"])
    usable = min(d1.shape[1], d2.shape[1]) - n_win - max_lag     # board_sync's end window starts here
    if usable <= 0:
        return CheckResult("board_continuity", "unchecked", "the recording is too short to probe the boards "
                           "along the run")
    n_probe = max(min_probes, int(usable // (float(qcfg["board_gap_probe_s"]) * fs)) + 1)
    starts = np.unique(np.round(np.linspace(0, usable, n_probe)).astype(int))
    floor = float(rig["board_sync"]["min_ai1_sharpness"])
    t, lags = [], []
    for lo in starts:
        try:
            lag, sharp = _fine_ai1_lag(d1[col, lo:lo + n_win], d2[col, lo:lo + n_win], max_lag)
        except ValueError:                       # e.g. a window where ai1 is flat: no lag to measure
            continue
        if sharp >= floor:                       # a flat peak is a confident wrong lag: never used
            t.append((lo + n_win / 2) / fs)
            lags.append(lag)
    counted = {"n_probes": len(lags), "n_probes_total": len(starts)}
    if len(lags) < min_probes:
        return CheckResult("board_continuity", "unchecked",
                           f"only {len(lags)} of {len(starts)} points along the run locked onto the sync "
                           f"pulse (need {min_probes})", counted)
    tt, ll = np.asarray(t), np.asarray(lags, dtype=float)
    size, j, slope = _largest_step(tt, ll)
    drift_ppm = float(np.polyfit(tt, ll, 1)[0]) / fs * 1e6      # reported: the plain end-to-end drift
    # The floor reads the larger of the plain drift and the drift of the step fit: a large gap tilts
    # the plain line and can cancel a real drift, which must not turn a caught gap into "not tested".
    # Below the floor a step of more than one sample still warns: the drift's own steps are one sample.
    min_drift = float(qcfg["board_gap_min_abs_drift_ppm"])
    if (max(abs(drift_ppm), abs(slope / fs * 1e6)) < min_drift
            and abs(size) <= float(qcfg["board_gap_low_drift_warn_samples"])):
        return CheckResult("board_continuity", "unchecked",
                           f"the boards drift by only {drift_ppm:.2f} ppm (below {min_drift:g}), too little to "
                           "tell a one-sample gap from the drift's own one-sample steps",
                           {**counted, "drift_ppm": round(drift_ppm, 2)})
    limit = float(qcfg["board_gap_warn_samples"])
    info = {**counted, "probe_s": round(float(np.median(np.diff(tt))), 1), "drift_ppm": round(drift_ppm, 2),
            "step_samples": round(size, 2), "limit_samples": limit}
    pts = f"{len(lags)} of {len(starts)} points" if len(lags) < len(starts) else f"{len(lags)} points"
    if abs(size) <= limit and len(lags) < len(starts):
        # Every probe locks on a healthy recording, so one that did not is itself a finding:
        # the sync pulse faded or broke there, and a gap inside those stretches would not be seen.
        return CheckResult("board_continuity", "warn",
                           f"the sync pulse could not be read at {len(starts) - len(lags)} of {len(starts)} points "
                           "along the run, so a slip there would not be seen; elsewhere the boards stay in step "
                           f"(largest step {abs(size):.2f} samples)", {**info, "unlocked": True})
    if abs(size) <= limit:
        return CheckResult("board_continuity", "pass",
                           f"the boards stay in step: {pts} along the run follow a smooth drift "
                           f"(largest step {abs(size):.2f} samples, limit {limit:g})", info)
    at_s = float((tt[j] + tt[j + 1]) / 2)
    span = float(tt[-1] - tt[0]) or 1.0
    f = min(max((at_s - tt[0]) / span, 0.0), 1.0)
    worst_ms = abs(size) * max(f, 1.0 - f) / fs * 1000
    # A step tilts the plain line, so the warn case reports the drift of the fit that allows for it.
    info.update({"step_at_s": round(at_s, 1), "misalignment_ms": round(worst_ms, 2),
                 "drift_ppm": round(slope / fs * 1e6, 2)})
    return CheckResult("board_continuity", "warn",
                       f"the boards slip by about {abs(size):.1f} samples ({abs(size) / fs * 1000:.2f} ms) "
                       f"around {int(at_s // 60)}:{int(at_s % 60):02d} into the run (located to within about a "
                       f"minute; a one-sample slip near either end may be placed a few minutes off). The sync correction spreads this over the run, so each chamber's board-1 "
                       f"and board-2 microphones are misaligned by up to {worst_ms:.2f} ms (most at the slip, "
                       "none at the ends); which board slipped cannot be told", info)


def _sync_result(sync: dict, daq1: Path, daq2: Path, rig: dict, gate: dict) -> CheckResult:
    """The `board_sync` row for a sync that was accepted, with the systemtime cross-check."""
    fs_hz = int(rig["fs_hz"])
    offset = int(sync["offset_samples"])
    detail = (f"boards offset by {offset} samples ({offset / fs_hz * 1000:.0f} ms) from "
              f"{sync['offset_source']}; drift {sync['drift_ppm']:+.2f} ppm")
    info = {"offset_samples": offset, "offset_source": sync["offset_source"],
            "drift_ppm": float(sync["drift_ppm"]),
            "sharpness_start": sync.get("sharpness_start"),
            "sharpness_end": sync.get("sharpness_end")}
    status: Status = "pass"
    # Cross-check against the other source. A disagreement beyond the spread seen on healthy
    # recordings is a systemtime that has gone genuinely bad, rather than the known offset between the
    # two sources -- worth a warn, not a fail, because `ai1` is the source in use, validated against
    # the microphones in the lab's song-segmentation code.
    # A disagreement beyond `max_board_offset_samples`, or a missing systemtime, never reaches here:
    # `board_sync_for_files` refuses it and the caller reports `fail`.
    sys_off = int(read_board_start_offset(daq1, daq2, rig))
    info["systemtime_minus_ai1_samples"] = sys_off - offset
    warn_at = int(gate["systemtime_vs_ai1_warn_samples"])
    if abs(sys_off - offset) > warn_at:
        status = "warn"
        detail += (f"; systemtime disagrees with {sync['offset_source']} by {sys_off - offset:+d} "
                   f"samples (warn above {warn_at})")
    return CheckResult("board_sync", status, detail, info)


def _video_timestamp_files(folder: Path, session: str) -> dict[str, Path]:
    """The camera timestamp files saved beside a recording: `<session>_timestamps.h5` and
    `<session>_2_timestamps.h5`, matched case-insensitively (Windows names files either way)."""
    want = {f"{session}_timestamps.h5".casefold(): "1", f"{session}_2_timestamps.h5".casefold(): "2"}
    found: dict[str, Path] = {}
    for p in folder.iterdir():
        which = want.get(p.name.casefold())
        if which is not None and p.is_file():
            found[which] = p
    return found


def read_timestamps(path: Path) -> np.ndarray:
    """A camera timestamp file's `timeStamps` rows, one per saved frame: column 0 the computer's clock
    (s), column 1 the camera's own clock (ns). Refuses any other shape, or fewer than 3 rows."""
    import h5py
    with h5py.File(path, "r") as f:
        ts = np.asarray(f["timeStamps"][()], dtype=np.float64)
    if ts.ndim != 2 or ts.shape[1] < 2 or ts.shape[0] < 3:
        raise ValueError(f"timeStamps has shape {ts.shape}; expected (frames, 2)")
    return ts


class FrameContentError(ValueError):
    """A timestamp file that opens and has the right shape but whose frame times cannot be counted
    (the rate changed, or the clock ran backwards). Warns even where the files are required: the file
    is there and the recording's frames are timed; only the lost-frame count is missing."""


def _frame_gaps(path: Path, qcfg: Mapping) -> dict:
    """Missing frames in one camera's timestamp file.

    The file holds one row per saved frame: column 0 the computer's clock (s), column 1 the camera's
    own clock (ns). The camera clock is used: its frame intervals are whole multiples of the nominal
    interval to within 0.001, so `round(interval / nominal) - 1` is the number of frames lost there,
    without ambiguity. Gaps in the first `video_startup_s` seconds are listed apart from the rest: the
    cameras lose about a second while starting.
    """
    ts = read_timestamps(path)
    cam = ts[:, 1]
    dt = np.diff(cam)
    if not np.all(np.isfinite(dt)) or np.any(dt <= 0):
        raise FrameContentError("the camera clock repeats or runs backwards")
    nominal = float(np.median(dt))
    ratio = dt / nominal
    off = float(np.max(np.abs(ratio - np.rint(ratio))))
    if off > float(qcfg["video_interval_tolerance"]):
        raise FrameContentError(f"frame intervals are not whole multiples of the usual one (off by up to {off:.2f}): "
                         "the frame rate changed, so lost frames cannot be counted")
    missing = np.rint(ratio).astype(np.int64) - 1
    at_s = (cam[:-1] - cam[0]) / 1e9               # when each gap starts: the last frame before it
    startup = at_s < float(qcfg["video_startup_s"])
    gaps = [{"at_s": round(float(at_s[i]), 2), "missing": int(missing[i]),
             "gap_ms": round(float(dt[i]) / 1e6, 1)} for i in np.flatnonzero(missing > 0)]
    run = [g for g, st in zip(gaps, startup[missing > 0], strict=True) if not st]
    return {"file": path.name, "n_frames": len(cam), "fps": round(1e9 / nominal, 2),
            "span_s": round(float(cam[-1] - cam[0]) / 1e9, 1),
            "startup_gaps": [g for g, st in zip(gaps, startup[missing > 0], strict=True) if st],
            "run_gaps": run,
            "run_missing_by_size": {str(k): int(v) for k, v in
                                    zip(*np.unique([g["missing"] for g in run], return_counts=True),
                                        strict=True)} if run else {}}


def _mmss(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def timestamps_required(session: str, qcfg: Mapping) -> bool:
    """Whether a recording must carry both camera timestamp files (`video_timestamps_required_from`).

    From that date (YYYYMMDD) on, a missing or unreadable file fails instead of being `info` or
    `warn`. A session whose id carries no date is held to the rule while it is set, since it cannot be
    shown to be older."""
    since = qcfg["video_timestamps_required_from"]
    if since is None:
        return False
    since = str(since)
    if not re.fullmatch(r"\d{8}", since):
        # A YAML date (2027-06-01) reads as a date object whose text compares wrongly as a string.
        raise ValueError(f"qc.yaml video_timestamps_required_from is {since!r}; write it as YYYYMMDD")
    day = session_date_or_none(session)
    return day is None or day >= since


def _video_frames(folder: Path, session: str, qcfg: Mapping) -> CheckResult:
    """Did the cameras save every frame? Reads the two camera timestamp files beside the recording.

    Warns when, after the start-up seconds, any single gap loses `video_gap_warn_frames` frames or
    more. Shorter gaps (1-3 frames) are counted and listed but do not warn: losing one frame now and
    then, rarely two and very rarely three, is normal for this rig. Start-up gaps are listed
    and never warn. With no timestamp files at all the check is `info` (not every copy of a recording
    carries them); with only one of the two, or one that cannot be read, it warns. For a recording
    that must carry them (`timestamps_required`) each of those three cases fails instead.
    """
    required = timestamps_required(session, qcfg)
    files = _video_timestamp_files(folder, session)
    if not files:
        if required:
            return CheckResult("video_frames", "fail", "no camera timestamp files next to this "
                               "recording, and recordings from "
                               f"{qcfg['video_timestamps_required_from']} on must have both",
                               {"required": True, "unusable": ["1", "2"]})
        return CheckResult("video_frames", "info", "no camera timestamp files next to this recording; "
                           "video frames not checked")
    limit = int(qcfg["video_gap_warn_frames"])
    cams, problems, big, unusable = {}, [], [], []
    for which in ("1", "2"):
        if which not in files:
            problems.append(f"camera timestamp file {which} is missing")
            unusable.append(which)
            continue
        try:
            g = _frame_gaps(files[which], qcfg)
        except FrameContentError as exc:
            problems.append(f"{files[which].name}: lost frames cannot be counted ({exc})")
            continue
        except Exception as exc:  # noqa: BLE001 -- an unreadable file is the finding
            problems.append(f"{files[which].name} could not be read ({type(exc).__name__}: {exc})")
            unusable.append(which)
            continue
        cams[which] = g
        big += [(which, x) for x in g["run_gaps"] if x["missing"] >= limit]
    parts = []
    for which, g in cams.items():
        small = sum(x["missing"] < limit for x in g["run_gaps"])
        parts.append(f"camera {which} ({g['file']}): {g['n_frames']} frames at {g['fps']:g} per second, "
                     f"{small} small gap(s) of 1-{limit - 1} frames"
                     + (f", {len(g['startup_gaps'])} gap(s) while starting" if g["startup_gaps"] else ""))
    info = {"cameras": cams, "warn_frames": limit, "problems": problems,
            "big_gaps": [{"camera": w, **x} for w, x in big], "required": required,
            "unusable": unusable}
    if unusable and required:
        return CheckResult("video_frames", "fail", "; ".join(problems + parts), info)
    if big:
        worst = sorted(sorted(big, key=lambda wx: -wx[1]["missing"])[:3], key=lambda wx: wx[1]["at_s"])
        said = "; ".join(f"camera {w}: {x['missing']} frames ({x['gap_ms'] / 1000:.2f} s) missing at "
                         f"{_mmss(x['at_s'])}" for w, x in worst)
        more = f" (and {len(big) - 3} smaller ones)" if len(big) > 3 else ""
        return CheckResult("video_frames", "warn",
                           "; ".join([f"video frames lost (time after the camera's first frame): {said}{more}"]
                                     + problems), info)
    if problems:
        return CheckResult("video_frames", "warn", "; ".join(problems + parts), info)
    return CheckResult("video_frames", "pass", "; ".join(parts), info)


def run_qc(root: str | Path, run_finder: bool = True, rig: dict | None = None,
           analysis_cfg: dict | None = None,
           progress: Callable[[int, int, str], None] | None = None,
           qc_cfg: dict | None = None) -> QCReport:
    """Run the QC battery over every DAQ-pair recording under `root` and return the report.

    Set `run_finder=False` to skip BOTH per-chamber song checks -- `song_present`, which runs the
    finder, and `mic_liveness`, which does not (it uses `recording_qc.liveness` only) but shares the flag
    because both need a chamber that actually sang -- and check signal integrity only. Faster, but `mic_liveness` is the check that
    catches a disconnected microphone: such a channel reads a normal electrical level, so
    `dead_mic` passes it.
    `progress`, if given, is called `(done, total, session)` before each recording and once at the end,
    so a UI can show a progress bar. `qc_cfg` overrides `configs/qc.yaml` (tests pass `size_probe_s: 0`).

    Recordings in a no-fly control folder get the morning camera check (`recording_qc.qc.morning`)
    into `morning`, after the fly recordings. Only that path opens a movie.
    """
    root = Path(root)
    rig = rig or load_rig_config()
    gate = (analysis_cfg or load_analysis_config())["ingest_gate"]
    live = _load_liveness()
    qcfg = qc_cfg if qc_cfg is not None else load_qc_config()
    from ..song_finder import load_song_finder_config
    # Read once, before any audio: an unset reservation stops the run here, and every recording is
    # judged against the same set.
    reserved = reserved_computers() if qcfg["hardware_only_reserved"] else frozenset()
    from .camera_measures import camera_settings
    cameras = camera_settings(qcfg)      # every morning camera key read here: a missing one stops the run
    pairs, unpaired, writing, morning_items = _discover_pairs(root, qcfg, reserved)
    if not pairs:
        warnings.warn(f"run_qc: no complete DAQ pairs (*_daq.h5 + *_2_daq.h5) ready to check under {root}",
                      stacklevel=2)
    orphans = [m.label for m in morning_items if not m.session]
    morning_items = [m for m in morning_items if m.session]
    ready = [m for m in morning_items if not m.still_writing]
    total = len(pairs) + len(ready)
    reports = []
    for i, (s, f, d1, d2) in enumerate(pairs):
        if progress is not None:
            progress(i, total, s)
        reports.append(_check_recording(s, f, d1, d2, rig, gate, live, run_finder, qcfg, reserved))
    morning: list[MorningReport] = []
    decoder = None
    if ready:
        from .morning import check_morning, decoder_provenance
        decoder = decoder_provenance()
        for j, item in enumerate(ready):
            def step(what: str, j: int = j, item: MorningItem = item) -> None:
                if progress is not None:
                    progress(len(pairs) + j, total, f"morning check {item.session}: {what}")
            step("starting")
            morning.append(check_morning(item, qcfg, cameras, reserved, step))
    # A root inside a control folder can name a reserved recording's path (one checked, still being
    # written, or an orphan movie), so while any machine or session is held back it is shown as a
    # placeholder.
    shown_root = str(root)
    held_back = bool(reserved) or bool(qcfg["hardware_only_sessions"])
    if held_back and in_control_folder(root, {c.casefold() for c in load_control_folders()}):
        shown_root = "<recording folder>"
    if progress is not None and total:
        progress(total, total, "done")
    return QCReport(
        root=shown_root,
        generated_utc=datetime.now(UTC).isoformat(),
        git_commit=git_commit(),
        git_dirty=git_dirty(),
        rig_config_sha=config_sha(rig),
        n_recordings=len(pairs),
        run_finder=run_finder,
        config_shas={"ingest_gate": config_sha(gate), "liveness": config_sha(live),
                     "qc": config_sha(qcfg), "song_finder": config_sha(load_song_finder_config())},
        app_build=_app_build(),
        unpaired_sessions=unpaired,
        still_writing=writing,
        recordings=reports,
        morning=morning,
        morning_still_writing=[m.label for m in morning_items if m.still_writing],
        morning_not_checked=orphans,
        video_decoder=decoder,
    )
