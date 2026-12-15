"""End-to-end and fault-path tests for the recording-QC flow.

Unlike tests/test_qc.py, most of these write real-format DAQ board files (`recording_qc.qc.synthetic`) and
run `run_qc` over them, so the read path, the board sync, the reconstruction and the report are
exercised the way they run on the rig computers. Faults are injected into one named microphone's
column via `mic_positions`, so each test can assert WHICH microphone is reported, not only that
something was.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from recording_qc.qc import checks as qc
from recording_qc.qc import cli as qc_cli
from recording_qc.qc import explain
from recording_qc.qc.report import render_html, save_reports, write_json_report
from recording_qc.qc.synthetic import SYNTHETIC_SESSION, write_synthetic_pair
from recording_qc.rig import load_rig_config, mic_positions

RIG = load_rig_config()
FS = int(RIG["fs_hz"])
GATE = qc.load_analysis_config()["ingest_gate"]
LIVE = qc._load_liveness()
# The shipped QC settings with the still-being-written probe off: test files are always brand new.
QCFG = {**qc.load_qc_config(), "still_writing_s": 0, "size_probe_s": 0}


def _column(side: str, pos: str) -> tuple[str, int]:
    """(board, 0-based column) of one microphone, from the rig's own map."""
    _, daq, col = next(p for p in mic_positions(side, RIG) if p[0] == pos)
    return str(daq), col - 1


def _silence(side: str, pos: str, start_frac: float = 0.0):
    """A `mutate` that holds one microphone at its pedestal with ~10 uV of noise from `start_frac` on."""
    board, col = _column(side, pos)

    def mutate(b, x, chans):
        if b == board:
            k = int(start_frac * x.shape[0])
            x[k:, col] = 1.87 + 1e-5 * np.random.default_rng(3).standard_normal(x.shape[0] - k)
    return mutate


def _run(folder, **kw):
    return qc.run_qc(folder, run_finder=kw.pop("run_finder", False), qc_cfg=kw.pop("qc_cfg", QCFG), **kw)


def _status(report, name, side=None):
    rec = report.recordings[0]
    pool = rec.checks if side is None else next(ch for ch in rec.chambers if ch.side == side).checks
    return next(c for c in pool if c.name == name)


# ------------------------------------------------------------------------------ end to end, clean
def test_a_clean_synthetic_recording_passes_the_integrity_checks_end_to_end(tmp_path):
    write_synthetic_pair(tmp_path, offset=1100)
    rep = _run(tmp_path)
    assert rep.n_recordings == 1
    assert _status(rep, "read_and_channel_order").status == "pass"
    sync = _status(rep, "board_sync")
    assert sync.status == "pass" and abs(sync.data["offset_samples"] - 1100) <= 2, sync.detail
    for side in ("left", "right"):
        for name in ("reconstruct", "dc_pedestal", "dead_mic", "clipping"):
            assert _status(rep, name, side).status == "pass", (side, name, _status(rep, name, side).detail)
    # 45 s is far below the 30-minute run: the length check must say so.
    assert _status(rep, "recording_length").status == "warn"
    # No sheet beside a fresh recording is the normal case: info, never a warning.
    assert _status(rep, "metadata").status == "info"


def test_recording_length_passes_when_the_run_is_long_enough(tmp_path):
    write_synthetic_pair(tmp_path, seconds=42)
    rep = _run(tmp_path, qc_cfg={**QCFG, "min_recording_s": 41})
    assert _status(rep, "recording_length").status == "pass"


# ------------------------------------------------------------------------- injected faults, end to end
def test_a_silent_microphone_fails_and_is_named(tmp_path):
    write_synthetic_pair(tmp_path, mutate=_silence("left", "MC"))
    rep = _run(tmp_path)
    r = _status(rep, "dead_mic", "left")
    assert r.status == "fail", r.detail
    assert [d["position"] for d in r.data["dead"]] == ["MC"]
    assert _status(rep, "dead_mic", "right").status == "pass"
    assert rep.gate == "fail"
    assert "MC (middle-centre)" in explain.advice(r)


def test_a_microphone_that_dies_partway_is_caught_though_its_whole_file_level_is_normal(tmp_path):
    write_synthetic_pair(tmp_path, mutate=_silence("right", "DL", start_frac=0.7))
    rep = _run(tmp_path)
    r = _status(rep, "dead_mic", "right")
    # Whole-file level stays well above the floor (70% of the run carries signal) ...
    assert r.data["dead"] == [] and r.status == "warn", r.detail
    # ... and the windowed test still names it, with the silent share.
    part = r.data["partly_silent"]
    assert [p["position"] for p in part] == ["DL"] and 0.25 <= part[0]["silent_frac"] <= 0.35


def test_a_microphone_silent_for_most_of_the_run_fails(tmp_path):
    write_synthetic_pair(tmp_path, mutate=_silence("right", "UR", start_frac=0.3))
    r = _status(_run(tmp_path), "dead_mic", "right")
    assert r.status == "fail" and [d["position"] for d in r.data["dead"]] == ["UR"], r.detail


def test_a_board_whose_sync_channel_is_noise_fails_board_sync_and_the_gate(tmp_path):
    def junk_ai1(b, x, chans):
        if b == "2":
            x[:, chans.index("ai1")] = np.random.default_rng(5).standard_normal(x.shape[0])
    write_synthetic_pair(tmp_path, mutate=junk_ai1)
    rep = _run(tmp_path)
    assert _status(rep, "board_sync").status == "fail"
    assert rep.recordings[0].chambers == [], "no chamber may be checked on boards that are not aligned"
    assert rep.gate == "fail"


def test_a_resting_voltage_near_zero_warns_and_names_the_microphone(tmp_path):
    board, col = _column("left", "UL")

    def unplugged(b, x, chans):
        if b == board:
            x[:, col] = 0.01 * np.random.default_rng(2).standard_normal(x.shape[0])
    write_synthetic_pair(tmp_path, mutate=unplugged)
    r = _status(_run(tmp_path), "dc_pedestal", "left")
    assert r.status == "warn" and [o["position"] for o in r.data["off"]] == ["UL"], r.detail


# ------------------------------------------------------------------------------------ fault paths
def _stub_recording(monkeypatch, nine=None):
    """Stub the file reads so `_check_recording` runs on an in-memory chamber."""
    nine = nine if nine is not None else 1.87 + 0.02 * np.random.default_rng(0).standard_normal((9, 50_000))
    class _Board:                      # only `.shape` is read; no 1.8 GB array per call
        shape = (11, 20_000_000)
    monkeypatch.setattr(qc, "read_daq_samples", lambda p, rig: _Board())
    monkeypatch.setattr(qc, "channel_order_status", lambda p, rig: "verified")
    monkeypatch.setattr(qc, "reconstruct_setup", lambda *a, **k: nine)
    monkeypatch.setattr(qc, "board_sync_for_files", lambda *a, **k: {
        "offset_samples": 0, "drift_ppm": 0.0, "offset_source": "ai1"})
    monkeypatch.setattr(qc, "read_board_start_offset", lambda *a, **k: 0)
    monkeypatch.setattr(qc, "recording_setups", lambda folder: {"s": {"left": 1, "right": 2}})
    monkeypatch.setattr(qc, "_folder_male_genotype", lambda folder: "G1")


def _rec(tmp_path, run_finder=False, session=SYNTHETIC_SESSION):
    # A non-reserved machine in the id: the full report. See the hardware-only tests for the others.
    return qc._check_recording(session, tmp_path, tmp_path / "s_daq.h5", tmp_path / "s_2_daq.h5", RIG, GATE,
                               LIVE, run_finder, QCFG)


def _boom(*a, **k):
    raise OSError("simulated: file locked")


@pytest.mark.parametrize("target,check,expected,side", [
    ("read_daq_samples", "read_and_channel_order", "fail", None),
    ("board_sync_for_files", "board_sync", "fail", None),
    ("reconstruct_setup", "reconstruct", "fail", "left"),
    ("_pedestal_check", "dc_pedestal", "fail", "left"),
    ("_dead_mic_check", "dead_mic", "fail", "left"),
    ("_clipping_check", "clipping", "fail", "left"),
    ("channel_order_status", "read_and_channel_order", "fail", None),
])
def test_every_failing_step_is_reported_as_a_failure_never_as_a_pass(monkeypatch, tmp_path, target, check,
                                                                    expected, side):
    _stub_recording(monkeypatch)
    monkeypatch.setattr(qc, target, _boom)
    rec = _rec(tmp_path)
    pool = rec.checks if side is None else next(ch for ch in rec.chambers if ch.side == side).checks
    r = next(c for c in pool if c.name == check)
    assert r.status == expected and "simulated" in r.detail, (r.status, r.detail)
    assert rec.worst == "fail"
    if target in ("read_daq_samples", "board_sync_for_files"):
        assert rec.chambers == []
    if target in ("_pedestal_check", "_dead_mic_check", "_clipping_check"):
        names = [c.name for c in pool]
        assert {"dc_pedestal", "dead_mic", "clipping"} <= set(names), "one failing check stopped the rest"


@pytest.mark.parametrize("target,check", [("_mic_liveness_check", "mic_liveness"),
                                          ("_song_presence_check", "song_present")])
def test_a_song_check_that_cannot_run_warns(monkeypatch, tmp_path, target, check):
    _stub_recording(monkeypatch)
    monkeypatch.setattr(qc, target, _boom)
    rec = _rec(tmp_path, run_finder=True)
    r = next(c for ch in rec.chambers for c in ch.checks if c.name == check)
    assert r.status == "warn" and "simulated" in r.detail


def test_a_channel_order_that_disagrees_fails(monkeypatch, tmp_path):
    _stub_recording(monkeypatch)
    monkeypatch.setattr(qc, "channel_order_status", lambda p, rig: "mismatch")
    r = next(c for c in _rec(tmp_path).checks if c.name == "read_and_channel_order")
    assert r.status == "fail" and "DISAGREES" in r.detail


def test_with_the_song_checks_off_neither_song_check_runs(monkeypatch, tmp_path):
    _stub_recording(monkeypatch)
    monkeypatch.setattr(qc, "_mic_liveness_check", _boom)
    monkeypatch.setattr(qc, "_song_presence_check", _boom)
    rec = _rec(tmp_path, run_finder=False)
    names = [c.name for ch in rec.chambers for c in ch.checks]
    assert "song_present" not in names
    assert all(c.status == "unchecked" for ch in rec.chambers for c in ch.checks if c.name == "mic_liveness")


def test_a_broken_experiment_sheet_warns_with_its_error_not_as_no_sheet(monkeypatch, tmp_path):
    _stub_recording(monkeypatch)

    def bad_sheet(folder):
        raise ValueError("DAQ1 and DAQ2 tags have the same parity")
    monkeypatch.setattr(qc, "recording_setups", bad_sheet)
    r = next(c for c in _rec(tmp_path).checks if c.name == "metadata")
    assert r.status == "warn" and "same parity" in r.detail


def test_a_sheet_with_no_rows_for_this_session_warns(monkeypatch, tmp_path):
    _stub_recording(monkeypatch)
    monkeypatch.setattr(qc, "recording_setups", lambda folder: {"another_session": {"left": 1}})
    r = next(c for c in _rec(tmp_path).checks if c.name == "metadata")
    assert r.status == "warn" and "no setup numbers" in r.detail


def test_a_missing_experiment_sheet_is_info(monkeypatch, tmp_path):
    _stub_recording(monkeypatch)
    def no_sheet(folder):
        raise FileNotFoundError("no experiment-list .xlsx found")
    monkeypatch.setattr(qc, "_folder_male_genotype", no_sheet)
    monkeypatch.setattr(qc, "recording_setups", no_sheet)
    r = next(c for c in _rec(tmp_path).checks if c.name == "metadata")
    assert r.status == "info"


def test_a_missing_silence_window_setting_is_refused_not_read_as_every_mic_dead():
    x = 1.87 + 0.03 * np.random.default_rng(0).standard_normal((9, 20_000))
    with pytest.raises(KeyError):
        qc._dead_mic_check(x, "left", RIG, GATE, {"dead_fail_frac": 0.5})
    with pytest.raises(ValueError, match=">= 2 samples"):
        qc._dead_mic_check(x, "left", RIG, GATE, {"dead_window_s": 0, "dead_fail_frac": 0.5})


def test_a_failed_chamber_rebuild_does_not_keep_the_board_arrays_alive(monkeypatch, tmp_path):
    _stub_recording(monkeypatch)
    monkeypatch.setattr(qc, "reconstruct_setup", _boom)
    rec = _rec(tmp_path)
    assert all(isinstance(ch.checks[0].detail, str) and ch.checks[0].status == "fail" for ch in rec.chambers)


def test_a_board_file_that_vanishes_during_the_scan_is_held_back_not_a_crash(tmp_path):
    present, gone = tmp_path / "a_daq.h5", tmp_path / "gone_daq.h5"
    _touch(present)
    old = time.time() - 3600
    os.utime(present, (old, old))
    busy = qc._still_writing([present, gone], {"still_writing_s": 120, "size_probe_s": 0})
    assert busy == {gone}


def test_a_modified_time_far_in_the_future_does_not_hold_a_file_back_forever(tmp_path):
    """A share whose clock runs an hour ahead must not hide its recordings for that hour; a file that
    is really being written is caught by the size probe instead. Near the present it still counts."""
    f = tmp_path / "a_daq.h5"
    _touch(f)
    for ahead, busy in ((3600, set()), (30, {f})):
        t = time.time() + ahead
        os.utime(f, (t, t))
        assert qc._still_writing([f], {"still_writing_s": 120, "size_probe_s": 0}) == busy, ahead


# ------------------------------------------------------------------------------------ the gate
def _report(recordings=(), **kw):
    return qc.QCReport(root="r", generated_utc="2027-01-10T10:00:00+00:00", git_commit="c", git_dirty=False,
                       rig_config_sha="s", n_recordings=len(recordings), recordings=list(recordings), **kw)


def _clean_recording(pair_status="pass"):
    rec = qc.RecordingReport("computer_2_x-20260101_1", None, "f",
                             checks=[qc.CheckResult("board_sync", pair_status, "d")])
    rec.chambers.append(qc.ChamberReport("left", None, [qc.CheckResult("dead_mic", "pass", "ok")]))
    return rec


def test_a_session_missing_a_board_file_makes_the_gate_warn_and_is_named_everywhere(tmp_path, monkeypatch,
                                                                                  capsys):
    rep = _report([_clean_recording()], unpaired_sessions=["exp/rec2 (only board 1)"])
    assert rep.gate == "warn"
    html = render_html(rep)
    assert "exp/rec2" in html and "look fine" not in html
    assert "Only one of the two board files is here" in html, "the to-do list gives no next step"
    monkeypatch.setattr(qc_cli, "run_qc", lambda *a, **k: rep)
    monkeypatch.setattr(sys, "argv", ["recording-qc", str(tmp_path), "--out", str(tmp_path / "o")])
    assert qc_cli.main() == 0
    assert "exp/rec2" in capsys.readouterr().out


def test_a_recording_still_being_written_is_not_certified():
    rep = _report([_clean_recording()], still_writing=["exp/rec3"])
    assert rep.gate == "unchecked"
    assert "exp/rec3" in render_html(rep)


def test_a_pair_level_failure_fails_the_gate_even_with_clean_chambers():
    assert _report([_clean_recording("fail")]).gate == "fail"


def test_only_unpaired_sessions_still_gives_a_verdict_not_an_empty_fail():
    assert _report([], unpaired_sessions=["a (only board 2)"]).gate == "warn"
    assert _report([]).gate == "fail"


# ----------------------------------------------------------------------------- pair discovery
def _touch(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"stub")


def test_board_file_names_are_read_case_insensitively():
    """Windows globbing ignores case; matching only lower case would split one recording in two."""
    assert qc._board_of("X_2_DAQ.H5") == ("X", "2")
    assert qc._board_of("X_DAQ.H5") == ("X", "1")
    assert qc._board_of("x_daq.h5") == ("x", "1")
    assert qc._board_of("notes.txt") is None


def test_upper_case_board_file_names_still_pair(tmp_path):
    _touch(tmp_path / "X_DAQ.H5")
    _touch(tmp_path / "X_2_DAQ.H5")
    pairs, unpaired, _, _ = qc._discover_pairs(tmp_path)
    if not pairs and not unpaired:
        pytest.skip("this file system hides upper-case names from the scan")
    assert [p[0] for p in pairs] == ["X"] and unpaired == []


def test_a_lone_board_2_file_is_named(tmp_path):
    _touch(tmp_path / "a" / "r_2_daq.h5")
    with pytest.warns(UserWarning, match="only one board file"):
        _, unpaired, _, _ = qc._discover_pairs(tmp_path)
    assert unpaired == ["a/r (only board 2)"]


def test_control_folders_go_to_the_morning_list_below_the_root_and_as_the_root_itself(tmp_path):
    ctrl = min(qc.load_control_folders())
    for d in (tmp_path / ctrl.upper(), tmp_path / "flies"):
        _touch(d / "r_daq.h5")
        _touch(d / "r_2_daq.h5")
    pairs, _, _, morning = qc._discover_pairs(tmp_path)
    assert [p[1].name for p in pairs] == ["flies"]
    assert [(m.session, m.folder.name) for m in morning] == [("r", ctrl.upper())]
    pairs_inside, _, _, morning_inside = qc._discover_pairs(tmp_path / ctrl.upper())
    assert pairs_inside == [], "a control folder chosen as the root was checked as a fly recording"
    assert [m.session for m in morning_inside] == ["r"]


def test_a_board_file_modified_just_now_is_held_back_as_still_writing(tmp_path):
    _touch(tmp_path / "r_daq.h5")
    _touch(tmp_path / "r_2_daq.h5")
    pairs, _, writing, _ = qc._discover_pairs(tmp_path, {"still_writing_s": 120, "size_probe_s": 0})
    assert pairs == [] and writing == [f"{tmp_path.name}/r"]
    old = time.time() - 3600
    for f in tmp_path.iterdir():
        os.utime(f, (old, old))
    pairs, _, writing, _ = qc._discover_pairs(tmp_path, {"still_writing_s": 120, "size_probe_s": 0})
    assert len(pairs) == 1 and writing == []


def test_a_board_file_that_grows_during_the_probe_is_held_back(tmp_path, monkeypatch):
    for name in ("r_daq.h5", "r_2_daq.h5"):
        _touch(tmp_path / name)
    old = time.time() - 3600
    for f in tmp_path.iterdir():
        os.utime(f, (old, old))
    monkeypatch.setattr(qc.time, "sleep",
                        lambda s: (tmp_path / "r_2_daq.h5").open("ab").write(b"more"))
    pairs, _, writing, _ = qc._discover_pairs(tmp_path, {"still_writing_s": 120, "size_probe_s": 1})
    assert pairs == [] and writing == [f"{tmp_path.name}/r"]


# ------------------------------------------------------------------------- thresholds from config
def test_the_dead_mic_floor_comes_from_the_config_and_binds_where_it_says():
    floor = float(GATE["dead_mic_abs_floor"])
    rng = np.random.default_rng(1)
    x = 1.87 + 0.03 * rng.standard_normal((9, 40_000))
    x[2] = 1.87 + 0.9 * floor * rng.standard_normal(40_000)
    x[5] = 1.87 + 1.1 * floor * rng.standard_normal(40_000)
    r = qc._dead_mic_check(x, "left", RIG, GATE, QCFG)
    positions = [p[0] for p in mic_positions("left", RIG)]
    assert [d["position"] for d in r.data["dead"]] == [positions[2]], r.detail


def test_a_nan_in_the_json_report_is_refused(tmp_path):
    rec = _clean_recording()
    rec.checks.append(qc.CheckResult("x", "pass", "d", {"v": float("nan")}))
    with pytest.raises(ValueError):
        write_json_report(_report([rec]), tmp_path / "r.json")


# ------------------------------------------------------------------------------- report and app
def test_saved_reports_never_overwrite_an_earlier_run(tmp_path):
    a = save_reports(_report([_clean_recording()]), tmp_path)
    b_rep = _report([_clean_recording()])
    b_rep.generated_utc = "2027-01-10T10:05:00+00:00"
    b = save_reports(b_rep, tmp_path)
    assert a != b and (a / "report.html").exists() and (b / "report.json").exists()
    assert json.loads((b / "report.json").read_text())["gate"] == "pass"


def test_the_headline_answers_the_users_question_for_each_gate():
    assert explain.headline(_report([_clean_recording()])) == "The recording looks fine."
    assert "unusable" in explain.headline(_report([_clean_recording("fail")]))
    assert "needs a look — see the yellow CHECK" in explain.headline(_report([_clean_recording("warn")]))
    assert "No recordings" in explain.headline(_report([]))
    unchecked = _clean_recording("unchecked")
    h = explain.headline(_report([unchecked], unpaired_sessions=["a (only board 1)"]))
    assert "fine" not in h and "not fully tested" in h, h
    assert "All 0" not in explain.headline(_report([], still_writing=["x"]))
    assert "No complete recording" in explain.headline(_report([], unpaired_sessions=["a (only board 1)"]))


def test_every_non_passing_status_of_every_check_gets_advice():
    for name in explain.TITLE:
        for status in ("warn", "fail", "unchecked"):
            text = explain.advice(qc.CheckResult(name, status, "d"))
            if name == "metadata" and status != "warn":
                continue
            assert text and len(text) > 20, (name, status)


@pytest.mark.parametrize("name", list(explain.TITLE))
def test_a_check_that_crashed_gets_advice_that_states_no_finding(name):
    """A crash measured nothing: 'a microphone carries no signal' after a MemoryError is false."""
    r = qc._guarded(name, "fail", _boom)
    text = explain.advice(r)
    assert "could not run" in text and "nothing was measured" in text
    assert all(s["state"] == "unknown" for s in explain.mic_states(qc.ChamberReport("left", 1, [r])).values())


def test_untested_microphones_are_never_drawn_as_working():
    """The song-tracking test is the only one that sees a disconnected mic; without it no mic is green."""
    cham = qc.ChamberReport("right", 2, [
        qc.CheckResult("dead_mic", "pass", "ok", {"dead": [], "partly_silent": [], "quiet": [], "nonfinite": []}),
        qc.CheckResult("mic_liveness", "unchecked", "not enough song to test mic liveness: only 3.68 s")])
    st = explain.mic_states(cham)
    assert len(st) == 9 and all(v["state"] == "unknown" for v in st.values())


def test_the_mic_map_colour_follows_the_status_of_the_finding():
    """A warn-level finding is amber (CHECK), never red (PROBLEM), so the map agrees with the badge."""
    cham = qc.ChamberReport("left", 1, [
        qc.CheckResult("dc_pedestal", "warn", "d", {"off": [{"position": "UL", "mean_v": 0.01}]}),
        qc.CheckResult("mic_liveness", "warn", "d", {"corr_by_pos": {"DR": 0.05}, "dead_max": 0.2,
                                                     "flagged": [{"position": "DR", "song_corr": 0.05}]})])
    st = explain.mic_states(cham)
    assert st["UL"]["state"] == "weak" and st["DR"]["state"] == "weak"


def test_unchecked_liveness_advice_never_claims_the_recording_is_fine():
    for detail in ("not enough song to test mic liveness: only 2 s", "cannot test mic liveness: x"):
        text = explain.advice(qc.CheckResult("mic_liveness", "unchecked", detail))
        assert "Nothing is wrong" not in text and "would not be caught" in text


def test_the_mic_map_marks_each_finding_on_its_microphone():
    cham = qc.ChamberReport("left", 1, [
        qc.CheckResult("dead_mic", "fail", "d", {"dead": [{"position": "UL", "silent_frac": 1.0}],
                                                  "partly_silent": [{"position": "MC", "silent_frac": 0.3}]}),
        qc.CheckResult("mic_liveness", "warn", "d", {"corr_by_pos": {"DR": 0.05, "DC": 0.4, "ML": None},
                                                     "dead_max": 0.2, "amber": 0.5})])
    st = explain.mic_states(cham)
    assert st["UL"]["state"] == "bad" and st["MC"]["state"] == "weak"
    # The liveness check here warns, so its finding is amber, matching the CHECK badge. DC is above the
    # problem line, so it is green whatever its score: the map's colour follows the check's result.
    assert st["DR"]["state"] == "weak" and st["DC"]["state"] == "ok" and st["ML"]["state"] == "unknown"


def test_the_song_tracking_chart_draws_a_microphone_that_could_not_be_scored():
    from recording_qc.qc.viz import mic_corr_figure
    fig = mic_corr_figure({"UL": 0.9, "ML": None}, 0.2, 0.5)
    assert fig is not None


@pytest.mark.parametrize("typed,clean", [('"C:\\Rec\\day 1"', "C:\\Rec\\day 1"), ("  /a/b  ", "/a/b"),
                                         ("'/x'", "/x"), ("", "")])
def test_a_pasted_windows_path_is_cleaned(typed, clean):
    from recording_qc.qc.app import clean_path
    assert clean_path(typed) == clean


def test_the_cli_passes_the_no_finder_flag_and_writes_the_json(tmp_path, monkeypatch):
    seen = {}

    def fake(root, run_finder=True, **k):
        seen["run_finder"] = run_finder
        return _report([_clean_recording()])
    monkeypatch.setattr(qc_cli, "run_qc", fake)
    monkeypatch.setattr(sys, "argv", ["recording-qc", str(tmp_path), "--out", str(tmp_path / "o"),
                                      "--no-finder"])
    qc_cli.main()
    assert seen["run_finder"] is False
    assert json.loads((tmp_path / "o" / "report.json").read_text())["gate"] == "pass"


# ------------------------------------------------------------------------- the packaged self-test
def _entry():
    import importlib.util
    p = Path(__file__).resolve().parents[1] / "packaging" / "qc_app" / "qc_app_entry.py"
    spec = importlib.util.spec_from_file_location("qc_app_entry_under_test", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_selftest_passes_on_its_own_synthetic_recording_from_source(capsys):
    assert _entry().selftest(None) == 0
    assert "selftest OK" in capsys.readouterr().out


def test_the_selftest_fails_when_the_folder_holds_a_failing_recording(tmp_path, capsys):
    def junk_ai1(b, x, chans):
        if b == "2":
            x[:, chans.index("ai1")] = np.random.default_rng(5).standard_normal(x.shape[0])
    write_synthetic_pair(tmp_path, mutate=junk_ai1)
    old = time.time() - 3600
    for f in tmp_path.iterdir():
        os.utime(f, (old, old))
    assert _entry().selftest(str(tmp_path)) == 1
    assert "found a problem" in capsys.readouterr().out, "it failed for another reason than the failing recording"


def test_the_app_never_saves_its_report_into_the_raw_data_folder():
    from recording_qc.io import get_project_root
    from recording_qc.qc.app import _is_raw_data
    assert _is_raw_data(str(get_project_root() / "data" / "raw" / "data"))
    assert not _is_raw_data(str(get_project_root() / "results"))


def test_the_cli_default_output_never_overwrites_an_earlier_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rep = _report([_clean_recording()])
    monkeypatch.setattr(qc_cli, "run_qc", lambda *a, **k: rep)
    monkeypatch.setattr(sys, "argv", ["recording-qc", str(tmp_path)])
    qc_cli.main()
    rep.generated_utc = "2027-01-10T11:00:00+00:00"
    qc_cli.main()
    assert len(list(tmp_path.glob("qc_report_*/report.json"))) == 2


def test_the_selftest_fails_on_an_empty_folder(tmp_path):
    assert _entry().selftest(str(tmp_path)) == 1


# ------------------------------------------------------------------ boards stay in step mid-run
def _shift_board2_sync(at_frac: float, k: int):
    """Board 2's sync pulse jumps by `k` samples at `at_frac` of the run: a gap one board took."""
    def mutate(board, x, chans):
        if board != "2":
            return
        c = chans.index("ai1")
        i = int(len(x) * at_frac)
        x[i + k:, c] = x[i:len(x) - k, c].copy()
    return mutate


def test_the_continuity_check_runs_in_qc_on_every_probe(tmp_path):
    """The synthetic pair has no clock drift, so the check runs and reports "not tested" (the drift floor)."""
    write_synthetic_pair(tmp_path, offset=1100)
    c = _status(_run(tmp_path), "board_continuity")
    assert c.status == "unchecked" and "drift" in c.detail, c.detail
    assert c.data["n_probes"] == c.data["n_probes_total"] >= QCFG["board_gap_min_probes"]


@pytest.mark.parametrize("k", [5])
def test_a_gap_on_one_board_mid_run_is_caught_and_located(tmp_path, k):
    write_synthetic_pair(tmp_path, seconds=60, offset=1100, mutate=_shift_board2_sync(0.5, k))
    rep = _run(tmp_path)
    c = _status(rep, "board_continuity")
    assert c.status == "warn", c.detail
    assert abs(abs(c.data["step_samples"]) - k) <= 1, c.data
    assert 10 <= c.data["step_at_s"] <= 40, c.data              # between the probes around the jump at 30 s
    assert "dropped or added samples" in explain.advice(c)
    # The board-start sync still passes: the end windows alone cannot see this, which is why the check exists.
    assert _status(rep, "board_sync").status in ("pass", "warn")


def test_the_overview_shows_both_board_checks_in_one_column(tmp_path):
    write_synthetic_pair(tmp_path, offset=1100)
    rep = _run(tmp_path)
    html = render_html(rep)
    assert '<th scope="col">Boards</th>' in html and "Boards in s" not in html
    worst = max((_status(rep, n) for n in ("board_sync", "board_continuity")), key=lambda c: qc._ORDER[c.status])
    row = html.split('<tr data-status=')[1]
    assert f">{report_label(worst.status)}<" in row.split("</td>")[2]          # Files, Length, then Boards


def report_label(status):
    from recording_qc.qc.report import _LABEL
    return _LABEL[status]


def test_the_not_tested_detail_says_how_much_loud_song_there_was():
    assert (qc._plain_scorable("only 1.51 s of song (need 5.0)")
            == "only 1.5 s of loud pulse song (the test needs 5 s)")
    assert qc._plain_scorable("only 2.30 s of quiet (need 5.0) — no floor to compare against").startswith(
        "only 2.3 s of time without song")
    assert qc._plain_scorable("something else") == "something else"


def test_the_same_not_tested_advice_is_one_to_do_item_with_each_chamber_and_its_numbers():
    from recording_qc.qc.report import _todo
    def cham(side, s):
        return qc.ChamberReport(side, None, [qc.CheckResult(
            "mic_liveness", "unchecked", f"not enough song to test the microphones: only {s} s of loud "
            "pulse song (the test needs 5 s)", {"reason": f"only {s} s of song (need 5.0)"})])
    rec = qc.RecordingReport("computer_2_localhost-x", None, "f", [], [cham("left", 1.9), cham("right", 3.0)])
    html = _todo(_report([rec]))
    assert html.count("too little loud pulse song") == 1 and "1.9 s" in html and "3.0 s" in html
    assert "Could not be tested this time" in html and "Fix or check" not in html


def test_an_empty_to_do_list_says_so():
    from recording_qc.qc.report import _todo
    assert "Nothing. You can record again." in _todo(_report([_clean_recording()]))


def test_the_not_tested_advice_names_too_little_quiet_when_the_fly_sang_throughout():
    reason = "only 2.30 s of quiet (need 5.0) — no floor to compare against"
    c = qc.CheckResult("mic_liveness", "unchecked", f"not enough song to test mic liveness: {reason}",
                       {"reason": reason})
    a = explain.advice(c)
    assert "too little time without song" in a and "only 2.3 s" in a and "loud" not in a


def _staircase_boards(seconds: float, ppm: float, gap: tuple[float, int] | None = None):
    """Two boards' ai1 with the rig's drift: board 2 starts 1100 samples later and drifts by losing
    (ppm > 0) or repeating (ppm < 0) one sample every 1e6/|ppm|, the one-sample staircase seen on
    real ai1. `gap = (at_s, k)` removes k samples from board 2 there (k < 0 repeats).
    The pattern is the synthetic one (single-sample pulses); real ai1 holds its levels for many samples
    and reads a somewhat larger null than this one. Only the ai1 row is built: the rig
    passed back lists ai1 alone, so a 30 min run stays small."""
    from recording_qc.qc.synthetic import ai1_pattern
    from recording_qc.rig import load_rig_config
    rig = {**load_rig_config(), "analog_chans_in": ["ai1"]}
    fs, col = int(rig["fs_hz"]), 0
    n, offset = int(seconds * fs), 1100
    src = ai1_pattern(n + offset + 20000)
    b2 = src[offset:]
    if ppm:
        idx = np.arange(round(1e6 / abs(ppm)) // 2, len(b2), round(1e6 / abs(ppm)))
        b2 = np.delete(b2, idx) if ppm > 0 else np.insert(b2, idx, b2[idx])
    if gap:
        i, k = int(gap[0] * fs), gap[1]
        b2 = np.delete(b2, np.arange(i, i + k)) if k > 0 else np.insert(b2, i, b2[i:i - k])
    d1, d2 = np.zeros((col + 1, n)), np.zeros((col + 1, n))
    d1[col], d2[col] = src[:n], b2[:n]
    return d1, d2, rig


@pytest.mark.parametrize("ppm", [-3.0, 2.0, 6.0])
def test_a_smooth_staircase_drift_passes(ppm):
    """The null, at drifts typical of the rig's boards."""
    d1, d2, rig = _staircase_boards(300, ppm)
    c = qc._board_continuity(d1, d2, rig, QCFG)
    assert c.status == "pass", c.detail
    assert c.data["drift_ppm"] == pytest.approx(ppm, abs=0.2)


@pytest.mark.parametrize("k", [2, -2, 5, 40, -40, 200])
@pytest.mark.parametrize("at_s", [45.0, 150.0, 255.0])
@pytest.mark.parametrize("ppm", [-3.0, 2.0, 6.0])
def test_a_gap_of_two_samples_or_more_warns_and_is_located(ppm, at_s, k):
    """On a long run a gap barely moves the end-to-end drift, so only probing along the run sees it.
    Away from the ends every gap of 2 samples or more warns, its size recovered to within a sample and
    its place to within about one probe spacing."""
    d1, d2, rig = _staircase_boards(300, ppm, (at_s, k))
    c = qc._board_continuity(d1, d2, rig, QCFG)
    assert c.status == "warn", (ppm, at_s, k, c.detail)
    assert abs(abs(c.data["step_samples"]) - abs(k)) <= 1, c.data
    assert abs(c.data["step_at_s"] - at_s) <= 25, c.data
    # After board_sync's straight-line correction the boards are misaligned by |k| x max(f, 1 - f),
    # f = where the gap falls between the first and last probe centres (10 s and 289.5 s here).
    f = (at_s - 10.0) / (289.5 - 10.0)
    assert c.data["misalignment_ms"] == pytest.approx(abs(k) * max(f, 1 - f) / 10, rel=0.1, abs=0.07), c.data


@pytest.mark.parametrize("ppm", [0.0, 0.1])
def test_a_gap_bigger_than_one_sample_warns_even_without_drift(ppm):
    d1, d2, rig = _staircase_boards(300, ppm, (150.0, 3))
    c = qc._board_continuity(d1, d2, rig, QCFG)
    assert c.status == "warn" and abs(c.data["step_samples"] - 3) <= 0.5, c.detail


def test_the_drift_floor_reads_the_step_fit_so_a_gap_cannot_cancel_the_drift():
    """A one-sample gap against a slow drift tilts the plain line below the floor; the step fit is not
    fooled, so the gap is still caught rather than turned into "not tested"."""
    d1, d2, rig = _staircase_boards(1800, 1.05, (900.0, -1))
    c = qc._board_continuity(d1, d2, rig, QCFG)
    plain = c.data.get("drift_ppm")
    assert c.status == "warn", c.detail
    assert plain == pytest.approx(1.05, abs=0.03)          # the warn case reports the step fit's drift


def test_the_probe_window_is_board_syncs_window():
    import inspect

    from recording_qc.rig import measure_board_sync
    assert QCFG["board_gap_window_s"] == inspect.signature(measure_board_sync).parameters["window_s"].default


@pytest.mark.parametrize("ppm", [0.0, 0.1, 0.5])
def test_boards_that_barely_drift_are_not_tested_for_gaps(ppm):
    """Below the drift floor the drift's own one-sample step reads as a gap, so the check says so."""
    d1, d2, rig = _staircase_boards(300, ppm)
    c = qc._board_continuity(d1, d2, rig, QCFG)
    assert c.status == "unchecked" and "drift" in c.detail, c.detail


# ------------------------------------------------------------------------------ video frames
_FRAME_NS = 9_524_304          # 105 frames per second, the rig cameras' interval


def _write_timestamps(path: Path, seconds: float = 120.0, drop: list[tuple[float, int]] = ()) -> None:
    """A camera timestamp file as the rig saves it: rows (computer clock s, camera clock ns), with
    `k` frames removed at each `(at_s, k)` of `drop`."""
    import h5py
    n = int(seconds * 1e9 / _FRAME_NS)
    keep = np.ones(n, dtype=bool)
    for at_s, k in drop:
        i = int(at_s * 1e9 / _FRAME_NS)
        keep[i:i + k] = False
    cam = 2.2e15 + np.arange(n, dtype=np.float64) * _FRAME_NS
    wall = 1.78e9 + (cam - cam[0]) / 1e9
    with h5py.File(path, "w") as f:
        f["timeStamps"] = np.column_stack([wall, cam])[keep]


def _video(tmp_path, drop1=(), drop2=(), which=("1", "2")):
    for w, drop in (("1", drop1), ("2", drop2)):
        if w in which:
            _write_timestamps(tmp_path / f"rec{'_2' if w == '2' else ''}_timestamps.h5", drop=list(drop))
    return qc._video_frames(tmp_path, "rec", QCFG)


def test_a_camera_that_saves_every_frame_passes(tmp_path):
    c = _video(tmp_path)
    assert c.status == "pass", c.detail
    assert all(g["fps"] == pytest.approx(105, abs=0.1) and not g["run_gaps"] for g in c.data["cameras"].values())


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 60])
@pytest.mark.parametrize("at_s", [30.0, 90.0])
def test_frame_gaps_warn_from_the_configured_size_and_are_located(tmp_path, k, at_s):
    c = _video(tmp_path, drop2=[(at_s, k)])
    gaps = c.data["cameras"]["2"]["run_gaps"]
    assert [g["missing"] for g in gaps] == [k], gaps           # the size is recovered exactly
    assert abs(gaps[0]["at_s"] - at_s) < 0.05, gaps
    if k >= QCFG["video_gap_warn_frames"]:
        assert c.status == "warn" and f"{k} frames" in c.detail, c.detail
        assert "lost a run of frames" in explain.advice(c)
    else:
        assert c.status == "pass", c.detail


def test_start_up_gaps_are_listed_but_never_warn(tmp_path):
    c = _video(tmp_path, drop1=[(0.5, 100), (3.1, 117)])
    assert c.status == "pass", c.detail
    assert [g["missing"] for g in c.data["cameras"]["1"]["startup_gaps"]] == [100, 117]


def test_timestamp_files_are_found_whatever_their_case(tmp_path):
    _write_timestamps(tmp_path / "REC_TIMESTAMPS.h5")
    _write_timestamps(tmp_path / "Rec_2_Timestamps.H5")
    assert qc._video_frames(tmp_path, "rec", QCFG).status == "pass"


def test_a_big_gap_does_not_hide_a_missing_camera_file(tmp_path):
    c = _video(tmp_path, drop1=[(60.0, 10)], which=("1",))
    assert c.status == "warn" and "10 frames" in c.detail and "file 2 is missing" in c.detail, c.detail
    assert "also missing" in explain.advice(c)


def test_no_timestamp_files_is_info_and_one_missing_file_warns(tmp_path):
    assert qc._video_frames(tmp_path, "rec", QCFG).status == "info"
    c = _video(tmp_path, which=("1",))
    assert c.status == "warn" and "file 2 is missing" in c.detail, c.detail


def test_a_camera_clock_that_runs_backwards_is_reported_not_trusted(tmp_path):
    import h5py
    _write_timestamps(tmp_path / "rec_timestamps.h5")
    _write_timestamps(tmp_path / "rec_2_timestamps.h5")
    with h5py.File(tmp_path / "rec_2_timestamps.h5", "r+") as f:
        f["timeStamps"][100, 1] = f["timeStamps"][99, 1] - 1
    c = qc._video_frames(tmp_path, "rec", QCFG)
    assert c.status == "warn" and "cannot be counted" in c.detail and "repeats or runs backwards" in c.detail


def test_the_video_check_runs_in_qc_and_has_an_overview_column(tmp_path):
    write_synthetic_pair(tmp_path, name="rec")
    _write_timestamps(tmp_path / "rec_timestamps.h5")
    _write_timestamps(tmp_path / "rec_2_timestamps.h5", drop=[(60.0, 10)])
    rep = _run(tmp_path)
    c = _status(rep, "video_frames")
    assert c.status == "warn" and "10 frames" in c.detail, c.detail
    html = render_html(rep)
    assert '<th scope="col">Video frames</th>' in html


def test_missing_camera_files_read_no_files_not_ok(tmp_path):
    from recording_qc.qc.report import _cell
    c = qc._video_frames(tmp_path, "rec", QCFG)
    assert c.status == "info" and ">NO FILES<" in _cell(c.status, c.detail, c.name)
    assert ">OK<" in _cell("info", "", "clipping")


def test_a_stretch_where_the_sync_pulse_cannot_be_read_warns():
    d1, d2, rig = _staircase_boards(300, 2.0)
    d2[0, 120 * 10000:200 * 10000] = 0.0                   # the sync pulse lost for 80 s on board 2
    c = qc._board_continuity(d1, d2, rig, QCFG)
    assert c.status == "warn" and c.data.get("unlocked") and c.data["n_probes"] < c.data["n_probes_total"], c.detail
    assert "sync cable" in explain.advice(c)


def test_a_camera_whose_frame_rate_changes_is_reported_not_counted(tmp_path):
    import h5py
    _write_timestamps(tmp_path / "rec_timestamps.h5")
    n = int(120e9 / _FRAME_NS)
    cam = 2.2e15 + np.concatenate([np.arange(n // 2) * _FRAME_NS,
                                   (n // 2) * _FRAME_NS + np.arange(n // 2) * _FRAME_NS * 1.5])
    with h5py.File(tmp_path / "rec_2_timestamps.h5", "w") as f:
        f["timeStamps"] = np.column_stack([1.78e9 + (cam - cam[0]) / 1e9, cam])
    c = qc._video_frames(tmp_path, "rec", QCFG)
    assert c.status == "warn" and "frame rate changed" in c.detail, c.detail
