"""QC for the new recordings: camera timestamp files required from a date, and the hardware-only
report for reserved machines (what the flies did must not change it)."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from recording_qc.qc import checks as qc
from recording_qc.qc import cli as qc_cli
from recording_qc.qc.explain import advice, headline
from recording_qc.qc.report import render_html
from recording_qc.qc.synthetic import SYNTHETIC_SESSION, write_synthetic_pair
from recording_qc.reservation import reserved_computers

QCFG = {**qc.load_qc_config(), "still_writing_s": 0, "size_probe_s": 0}
if not reserved_computers():
    pytest.skip("no machine is reserved, so there is no hardware-only report to test",
                allow_module_level=True)
RESERVED = min(reserved_computers())
FREE = "computer_2"
assert FREE not in reserved_computers(), "the tests need computer_2 to be unreserved"
DAY = "localhost-20270110_100000"


def _timestamps(path: Path, n: int = 600, fps: float = 100.0) -> Path:
    import h5py
    cam = np.arange(n) * (1e9 / fps)
    with h5py.File(path, "w") as f:
        f.create_dataset("timeStamps", data=np.c_[cam / 1e9, cam])
    return path


def _video(folder: Path, session: str, which: tuple[str, ...]) -> qc.CheckResult:
    folder.mkdir(parents=True, exist_ok=True)
    for w in which:
        _timestamps(folder / (f"{session}_timestamps.h5" if w == "1" else f"{session}_2_timestamps.h5"))
    return qc._video_frames(folder, session, QCFG_REQ)


QCFG_REQ = {**QCFG, "video_timestamps_required_from": "20270101"}


# ------------------------------------------------------------------------- timestamps required
@pytest.mark.parametrize("since, session, want", [
    (None, f"{FREE}_{DAY}", False),
    ("20270111", f"{FREE}_{DAY}", False),     # recorded the day before the rule starts
    ("20270110", f"{FREE}_{DAY}", True),      # the first day of the rule
    ("20270101", f"{FREE}_{DAY}", True),
    ("20270101", "no_date_here", True),       # no date: cannot be shown to be older
])
def test_timestamps_required_from_the_date_on(since, session, want):
    assert qc.timestamps_required(session, {"video_timestamps_required_from": since}) is want


def test_both_files_missing_fails_when_required_and_is_info_otherwise(tmp_path):
    s = f"{FREE}_{DAY}"
    assert _video(tmp_path / "a", s, ()).status == "fail"
    assert qc._video_frames(tmp_path / "a", s, QCFG).status == "info"


def test_one_file_missing_fails_when_required_and_warns_otherwise(tmp_path):
    s = f"{FREE}_{DAY}"
    r = _video(tmp_path / "a", s, ("1",))
    assert r.status == "fail" and "file 2 is missing" in r.detail
    assert qc._video_frames(tmp_path / "a", s, QCFG).status == "warn"


def test_an_unreadable_file_fails_when_required_and_warns_otherwise(tmp_path):
    s = f"{FREE}_{DAY}"
    d = tmp_path / "a"
    _video(d, s, ("1",))
    (d / f"{s}_2_timestamps.h5").write_bytes(b"not an h5 file")
    assert qc._video_frames(d, s, QCFG_REQ).status == "fail"
    assert qc._video_frames(d, s, QCFG).status == "warn"


def test_both_files_present_and_clean_pass_when_required(tmp_path):
    assert _video(tmp_path / "a", f"{FREE}_{DAY}", ("1", "2")).status == "pass"


def test_end_to_end_a_required_recording_without_files_fails_the_gate(tmp_path):
    write_synthetic_pair(tmp_path, name=f"{FREE}_{DAY}")
    rep = qc.run_qc(tmp_path, run_finder=False, qc_cfg=QCFG_REQ)
    r = next(c for c in rep.recordings[0].checks if c.name == "video_frames")
    assert r.status == "fail" and rep.gate == "fail"
    rep_old = qc.run_qc(tmp_path, run_finder=False, qc_cfg=QCFG)
    assert next(c for c in rep_old.recordings[0].checks if c.name == "video_frames").status == "info"


def test_a_crashing_video_check_fails_when_required(monkeypatch, tmp_path):
    write_synthetic_pair(tmp_path, name=f"{FREE}_{DAY}")

    def boom(*a, **k):
        raise OSError("simulated")
    monkeypatch.setattr(qc, "_video_frames", boom)
    for cfg, want in ((QCFG_REQ, "fail"), (QCFG, "warn")):
        rep = qc.run_qc(tmp_path, run_finder=False, qc_cfg=cfg)
        assert next(c for c in rep.recordings[0].checks if c.name == "video_frames").status == want


# ---------------------------------------------------------------------- hardware-only report
def test_hardware_only_reason_by_machine_and_list():
    on = {**QCFG, "hardware_only_reserved": True, "hardware_only_sessions": []}
    assert "reserved" in qc.hardware_only_reason(f"{RESERVED}_{DAY}", on)
    assert qc.hardware_only_reason(f"{FREE}_{DAY}", on) == ""
    assert "no machine" in qc.hardware_only_reason(DAY, on)
    listed = {**on, "hardware_only_sessions": [f"{FREE}_{DAY}"]}
    assert "hardware_only_sessions" in qc.hardware_only_reason(f"{FREE}_{DAY}", listed)
    off = {**on, "hardware_only_reserved": False}
    assert qc.hardware_only_reason(f"{RESERVED}_{DAY}", off) == ""
    assert qc.hardware_only_reason(f"{FREE}_{DAY}", {**off, "hardware_only_sessions": [f"{FREE}_{DAY}"]})


def test_the_shipped_config_hides_reserved_machines():
    assert qc.load_qc_config()["hardware_only_reserved"] is True


def _loud_song(board: str, x: np.ndarray, chans: list[str]) -> None:
    """What flies can do to a recording: loud bursts that drive several microphones to the rail."""
    if board != "1":
        return
    rng = np.random.default_rng(3)
    for col in range(4):                                   # four microphone columns of board 1
        for start in rng.integers(0, x.shape[0] - 400, size=12):
            x[start:start + 200, col] = 10.0


def _payload(rep) -> dict:
    d = asdict(rep)
    for k in ("generated_utc", "git_commit", "git_dirty", "app_build", "root"):
        d.pop(k)
    for r in d["recordings"]:
        r.pop("folder")
    return d


def _two_days(tmp_path, monkeypatch, qcfg, run_finder=False):
    monkeypatch.setattr(qc, "_folder_male_genotype", lambda folder: "SECRETGENO")
    name = f"{RESERVED}_{DAY}"
    write_synthetic_pair(tmp_path / "quiet", name=name, seed=0)
    write_synthetic_pair(tmp_path / "song", name=name, seed=0, mutate=_loud_song)
    return (qc.run_qc(tmp_path / "quiet", run_finder=run_finder, qc_cfg=qcfg),
            qc.run_qc(tmp_path / "song", run_finder=run_finder, qc_cfg=qcfg))


def test_two_reserved_days_that_differ_only_in_the_flies_give_the_same_report(tmp_path, monkeypatch):
    quiet, song = _two_days(tmp_path, monkeypatch, {**QCFG, "hardware_only_reserved": True})
    assert _payload(quiet) == _payload(song)
    assert headline(quiet) == headline(song)
    # The control: with the hardware-only report off, the same two days DO differ, so the equality
    # above is the redaction working and not two identical inputs.
    q2, s2 = _two_days(tmp_path / "full", monkeypatch, {**QCFG, "hardware_only_reserved": False})
    assert _payload(q2) != _payload(s2)


def test_the_hardware_only_report_carries_no_song_and_no_genotype(tmp_path, monkeypatch):
    _, song = _two_days(tmp_path, monkeypatch, {**QCFG, "hardware_only_reserved": True})
    rec = song.recordings[0]
    assert rec.genotype is None and "reserved" in rec.hardware_only
    names = {c.name for c in rec.checks} | {c.name for ch in rec.chambers for c in ch.checks}
    assert "song_present" not in names and names <= set(qc.HARDWARE_CHECKS) | {"mic_liveness"}
    for ch in rec.chambers:
        for c in ch.checks:
            if c.name == "mic_liveness":
                assert c.status == "unchecked" and "hardware-only" in c.detail
            if c.name in ("clipping", "dead_mic"):
                values = [v for lst in c.data.values() for x in lst
                          for v in (x.values() if isinstance(x, dict) else [x])]
                assert all(isinstance(v, (str, bool)) for v in values), c.data   # positions only
                assert "not shown" in c.detail and c.status != "info"
    blob = json.dumps(asdict(song)) + render_html(song) + headline(song)
    assert "SECRETGENO" not in blob and "saturate" not in blob and "ac_rms" not in blob
    assert "hardware checks only" in render_html(song) and "hardware checks only" in headline(song)


def test_a_free_machine_keeps_its_full_report(tmp_path, monkeypatch):
    monkeypatch.setattr(qc, "_folder_male_genotype", lambda folder: "SECRETGENO")
    write_synthetic_pair(tmp_path, name=f"{FREE}_{DAY}", mutate=_loud_song)
    rec = qc.run_qc(tmp_path, run_finder=False, qc_cfg=QCFG).recordings[0]
    assert rec.hardware_only == "" and rec.genotype == "SECRETGENO"
    clip = next(c for ch in rec.chambers for c in ch.checks if c.name == "clipping" and c.data["clipped"])
    assert "saturate" in clip.detail


def test_the_synthetic_session_is_on_a_free_machine():
    assert qc.hardware_only_reason(SYNTHETIC_SESSION, QCFG) == ""


def test_the_song_checks_are_not_even_run_for_a_hardware_only_recording(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(qc, "_mic_liveness_check", lambda *a, **k: called.append("liveness"))
    monkeypatch.setattr(qc, "_song_presence_check", lambda *a, **k: called.append("song"))
    write_synthetic_pair(tmp_path, name=f"{RESERVED}_{DAY}")
    qc.run_qc(tmp_path, run_finder=True, qc_cfg={**QCFG, "hardware_only_reserved": True})
    assert called == []


def test_a_song_check_that_reaches_the_report_is_removed():
    rec = qc.RecordingReport(session=f"{RESERVED}_{DAY}", genotype="G", folder="f",
                             checks=[qc.CheckResult("song_present", "info", "12 pulses")],
                             chambers=[qc.ChamberReport("left", 1, [
                                 qc.CheckResult("song_present", "info", "12 pulses"),
                                 qc.CheckResult("dc_pedestal", "pass", "ok")])])
    out = qc._hardware_only(rec, "test")
    assert out.checks == [] and [c.name for c in out.chambers[0].checks] == ["dc_pedestal"]


# ---------------------------------------------------------------- hardware-only edge cases
def test_a_genotype_named_folder_does_not_reach_a_hardware_only_report(tmp_path):
    sub = tmp_path / "SECRETGENO_batch"
    write_synthetic_pair(sub, name=f"{RESERVED}_{DAY}")
    rep = qc.run_qc(tmp_path, run_finder=False, qc_cfg=QCFG)
    assert rep.recordings[0].hardware_only and rep.recordings[0].folder == ""
    blob = json.dumps(asdict(rep)) + render_html(rep)
    assert "SECRETGENO" not in blob.replace(str(tmp_path), "")
    free = qc.run_qc(tmp_path, run_finder=False, qc_cfg={**QCFG, "hardware_only_reserved": False})
    assert "SECRETGENO" in free.recordings[0].folder        # the control: the full report shows it


def test_a_crashed_check_keeps_its_error_in_a_hardware_only_report():
    err = qc.CheckResult("dead_mic", "fail", "the check could not run: OSError: x", {"error": "OSError: x"})
    rec = qc.RecordingReport(session=f"{RESERVED}_{DAY}", genotype=None, folder="f",
                             chambers=[qc.ChamberReport("left", 1, [err])])
    out = qc._hardware_only(rec, "test").chambers[0].checks[0]
    assert out.data == {"error": "OSError: x"} and "could not run" in out.detail


def test_hardware_only_dead_mic_names_positions_and_ignores_the_relative_rule():
    full = qc.CheckResult("dead_mic", "warn", "x", {
        "dead": [], "partly_silent": [{"position": "UL", "ac_rms": 0.01, "silent_frac": 0.2}],
        "quiet": [{"position": "DR", "ac_rms": 0.001, "silent_frac": 0.0}], "nonfinite": [],
        "loudest_ac_rms": 0.5})
    rec = qc.RecordingReport(session="s", genotype=None, folder="f",
                             chambers=[qc.ChamberReport("left", 1, [full])])
    c = qc._hardware_only(rec, "test").chambers[0].checks[0]
    assert c.status == "warn" and c.data == {"dead": [], "partly_silent": [{"position": "UL"}],
                                             "nonfinite": []}
    assert "UL" in c.detail and "DR" not in c.detail and "0.01" not in json.dumps(asdict(c))
    only_quiet = qc.CheckResult("dead_mic", "warn", "x", {**full.data, "partly_silent": []})
    rec.chambers[0].checks = [only_quiet]
    assert qc._hardware_only(rec, "test").chambers[0].checks[0].status == "pass"


def test_a_yaml_date_for_the_timestamp_rule_is_refused_not_misread():
    import datetime
    with pytest.raises(ValueError, match="YYYYMMDD"):
        qc.timestamps_required(f"{FREE}_{DAY}",
                               {"video_timestamps_required_from": datetime.date(2027, 6, 1)})
    assert qc.timestamps_required(f"{FREE}_{DAY}", {"video_timestamps_required_from": 20270601}) is False


def test_a_changed_frame_rate_still_warns_where_files_are_required(tmp_path):
    import h5py
    s = f"{FREE}_{DAY}"
    d = tmp_path / "a"
    _video(d, s, ("1",))
    cam = np.r_[np.arange(300) * 1e7, 3e9 + np.arange(300) * 1.5e7]   # 100 then 66.7 frames per second
    with h5py.File(d / f"{s}_2_timestamps.h5", "w") as f:
        f.create_dataset("timeStamps", data=np.c_[cam / 1e9, cam])
    r = qc._video_frames(d, s, QCFG_REQ)
    assert r.status == "warn" and "cannot be counted" in r.detail


def test_no_machine_in_the_id_is_hardware_only_only_while_something_is_reserved():
    on = {**QCFG, "hardware_only_reserved": True}
    assert qc.hardware_only_reason(DAY, on, frozenset({"computer_1"}))
    assert qc.hardware_only_reason(DAY, on, frozenset()) == ""
    assert qc.hardware_only_reason(f"{RESERVED}_{DAY}", on, frozenset()) == ""


def test_the_reservation_is_read_once_per_run(tmp_path, monkeypatch):
    calls = []
    real = qc.reserved_computers
    monkeypatch.setattr(qc, "reserved_computers", lambda: calls.append(1) or real())
    for i in range(3):
        write_synthetic_pair(tmp_path / f"r{i}", name=f"{FREE}_localhost-2027011{i}_100000")
    qc.run_qc(tmp_path, run_finder=False, qc_cfg=QCFG)
    assert len(calls) == 1


def test_required_and_missing_advice_says_the_recording_cannot_be_used(tmp_path):
    from recording_qc.qc.explain import advice
    r = _video(tmp_path / "a", f"{FREE}_{DAY}", ())
    assert "cannot be used" in advice(r)


def test_the_by_design_liveness_skip_is_not_a_to_do_item():
    from recording_qc.qc.explain import advice
    c = qc.CheckResult("mic_liveness", "unchecked", "not run: hardware-only report (test)")
    assert advice(c) is None


# ---------------------------------------------------------------- more edge cases
def _flatten(col: int, frac: float):
    def mutate(board, x, chans):
        if board == "1":
            x[: int(frac * x.shape[0]), col] = 1.87
    return mutate


def test_a_partly_silent_mic_renders_in_a_hardware_only_report(tmp_path):
    write_synthetic_pair(tmp_path, name=f"{RESERVED}_{DAY}", mutate=_flatten(0, 0.1))
    rep = qc.run_qc(tmp_path, run_finder=False, qc_cfg=QCFG)
    dm = [c for ch in rep.recordings[0].chambers for c in ch.checks if c.name == "dead_mic"]
    assert any(c.data.get("partly_silent") for c in dm), [c.detail for c in dm]
    html = render_html(rep)                         # raised KeyError before the fix
    assert "silent for part of the recording" in html


def test_a_crash_message_quoting_the_folder_path_is_scrubbed(tmp_path, monkeypatch):
    sub = tmp_path / "SECRETGENO_batch"
    write_synthetic_pair(sub, name=f"{RESERVED}_{DAY}")

    def boom(path, rig=None):
        raise OSError(f"Unable to open file (name = '{path}')")
    monkeypatch.setattr(qc, "read_daq_samples", boom)
    rep = qc.run_qc(tmp_path, run_finder=False, qc_cfg=QCFG)
    c = rep.recordings[0].checks[0]
    assert c.status == "fail" and "<recording folder>" in c.detail
    assert "SECRETGENO" not in json.dumps(asdict(rep)).replace(str(tmp_path), "")


def test_a_half_delivered_reserved_session_is_listed_without_its_folder(tmp_path):
    sub = tmp_path / "OTHERGENO"
    _, d2 = write_synthetic_pair(sub, name=f"{RESERVED}_{DAY}")
    d2.unlink()
    _, free2 = write_synthetic_pair(tmp_path / "PLAINDIR", name=f"{FREE}_{DAY}")
    free2.unlink()
    with pytest.warns(UserWarning):
        rep = qc.run_qc(tmp_path, run_finder=False, qc_cfg=QCFG)
    assert f"{RESERVED}_{DAY} (only board 1)" in rep.unpaired_sessions
    assert f"PLAINDIR/{FREE}_{DAY} (only board 1)" in rep.unpaired_sessions   # unreserved: unchanged


def test_no_experiment_sheet_stays_info_in_a_hardware_only_report():
    rec = qc.RecordingReport(session="s", genotype=None, folder="f",
                             checks=[qc.CheckResult("metadata", "info", "no experiment sheet")])
    assert qc._hardware_only(rec, "test").checks[0].status == "info"


def test_a_changed_frame_rate_gets_its_own_advice(tmp_path):
    import h5py

    from recording_qc.qc.explain import advice
    s = f"{FREE}_{DAY}"
    d = tmp_path / "a"
    _video(d, s, ("1",))
    cam = np.r_[np.arange(300) * 1e7, 3e9 + np.arange(300) * 1.5e7]
    with h5py.File(d / f"{s}_2_timestamps.h5", "w") as f:
        f.create_dataset("timeStamps", data=np.c_[cam / 1e9, cam])
    assert "frame rate changed" in advice(qc._video_frames(d, s, QCFG))


def test_the_timestamp_setting_is_read_without_a_default():
    with pytest.raises(KeyError):
        qc.timestamps_required(f"{FREE}_{DAY}", {})


# ---------------------------------------------------------------- further guards
ON = {**QCFG, "hardware_only_reserved": True}


def _payload_all(rep) -> dict:
    """As `_payload`, but keeps each recording's folder (blank in a hardware-only report)."""
    d = asdict(rep)
    for k in ("generated_utc", "git_commit", "git_dirty", "app_build", "root"):
        d.pop(k)
    return d


def _pedestal_off(song: bool):
    def m(board, x, chans):
        if board != "1":
            return
        c = chans.index("ai0")
        x[:, c] += 0.20                                      # 2.07 V: outside [1.7, 2.0]
        if song:
            for s in np.random.default_rng(3).integers(0, x.shape[0] - 400, size=12):
                x[s:s + 200, c] = 10.0
    return m


def test_loud_song_does_not_move_a_hardware_only_pedestal_reading(tmp_path, monkeypatch):
    name = f"{RESERVED}_{DAY}"
    write_synthetic_pair(tmp_path / "q", name=name, mutate=_pedestal_off(False))
    write_synthetic_pair(tmp_path / "s", name=name, mutate=_pedestal_off(True))
    q = qc.run_qc(tmp_path / "q", run_finder=False, qc_cfg=ON)
    s = qc.run_qc(tmp_path / "s", run_finder=False, qc_cfg=ON)
    ped = [c for ch in q.recordings[0].chambers for c in ch.checks if c.name == "dc_pedestal"]
    assert any(c.status == "warn" for c in ped), "fixture did not put a pedestal out of window"
    assert _payload_all(q) == _payload_all(s)


def test_a_qc_config_without_hardware_only_reserved_stops_the_run(tmp_path):
    write_synthetic_pair(tmp_path, name=f"{RESERVED}_{DAY}")
    cfg = {k: v for k, v in QCFG.items() if k != "hardware_only_reserved"}
    with pytest.raises(KeyError, match="hardware_only_reserved"):
        qc.run_qc(tmp_path, run_finder=False, qc_cfg=cfg)
    with pytest.raises(KeyError, match="hardware_only_reserved"):
        qc.hardware_only_reason(f"{RESERVED}_{DAY}", cfg, frozenset({RESERVED}))
    cfg2 = {k: v for k, v in QCFG.items() if k != "hardware_only_sessions"}
    with pytest.raises(KeyError, match="hardware_only_sessions"):
        qc.hardware_only_reason(f"{RESERVED}_{DAY}", cfg2, frozenset({RESERVED}))


def test_an_unset_reservation_stops_the_run_before_any_recording_is_read(tmp_path, monkeypatch):
    write_synthetic_pair(tmp_path, name=f"{RESERVED}_{DAY}")
    read = []
    monkeypatch.setattr(qc, "_check_recording", lambda *a, **k: read.append(a[0]))

    def unset():
        raise RuntimeError("reservation unset")
    monkeypatch.setattr(qc, "reserved_computers", unset)
    with pytest.raises(RuntimeError, match="reservation unset"):
        qc.run_qc(tmp_path, run_finder=False, qc_cfg=ON)
    assert read == []


def test_the_cli_line_says_hardware_checks_only_and_why_and_no_genotype(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(qc, "_folder_male_genotype", lambda folder: "SECRETGENO")
    write_synthetic_pair(tmp_path / "in", name=f"{RESERVED}_{DAY}")
    rep = qc.run_qc(tmp_path / "in", run_finder=True, qc_cfg=ON)
    monkeypatch.setattr(qc_cli, "run_qc", lambda *a, **k: rep)
    monkeypatch.setattr(sys, "argv", ["recording-qc", str(tmp_path / "in"), "--out", str(tmp_path / "o")])
    qc_cli.main()
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if f"{RESERVED}_{DAY}" in ln)
    assert f"[hardware checks only: recorded on {RESERVED}, a reserved machine]" in line
    assert "SECRETGENO" not in out
    on_disk = (tmp_path / "o" / "report.json").read_text() + (tmp_path / "o" / "report.html").read_text()
    assert "SECRETGENO" not in on_disk and "hardware checks only" in on_disk


def test_the_headline_counts_only_the_hardware_only_recordings(tmp_path, monkeypatch):
    for i, m in enumerate((FREE, RESERVED, RESERVED)):
        write_synthetic_pair(tmp_path / f"r{i}", name=f"{m}_localhost-2027011{i}_100000")
    rep = qc.run_qc(tmp_path, run_finder=False, qc_cfg=ON)
    assert sorted(bool(r.hardware_only) for r in rep.recordings) == [False, True, True]
    assert "2 recordings show hardware checks only" in headline(rep)
    rep.recordings = [r for r in rep.recordings if r.hardware_only][:1]
    assert "1 recording shows hardware checks only" in headline(rep)
    rep.recordings = [r for r in qc.run_qc(tmp_path, run_finder=False, qc_cfg=ON).recordings
                      if not r.hardware_only]
    assert "hardware checks only" not in headline(rep)


def test_a_required_file_whose_frames_cannot_be_counted_does_not_get_the_cannot_be_used_advice(tmp_path):
    import h5py
    s = f"{FREE}_{DAY}"
    cam = np.arange(600) * 1e7
    for fn, c in ((f"{s}_timestamps.h5", cam),
                  (f"{s}_2_timestamps.h5", np.r_[np.arange(300) * 1e7, 3e9 + np.arange(300) * 1.5e7])):
        with h5py.File(tmp_path / fn, "w") as f:
            f.create_dataset("timeStamps", data=np.c_[c / 1e9, c])
    r = qc._video_frames(tmp_path, s, {**QCFG, "video_timestamps_required_from": "20270101"})
    assert r.status == "warn" and r.data["unusable"] == [] and r.data["required"] is True
    assert "cannot be used" not in (advice(r) or "")


def test_a_video_problem_quoting_the_folder_path_is_scrubbed_from_the_kept_data(tmp_path, monkeypatch):
    sub = tmp_path / "SECRETGENO_batch"
    name = f"{RESERVED}_{DAY}"
    write_synthetic_pair(sub, name=name)
    for fn in (f"{name}_timestamps.h5", f"{name}_2_timestamps.h5"):
        (sub / fn).write_bytes(b"x")

    def boom(path, qcfg):
        raise OSError(f"Unable to open file (name = '{path}')")
    monkeypatch.setattr(qc, "_frame_gaps", boom)
    rep = qc.run_qc(tmp_path, run_finder=False, qc_cfg=ON)
    v = next(c for c in rep.recordings[0].checks if c.name == "video_frames")
    assert v.status == "warn" and len(v.data["problems"]) == 2
    assert "SECRETGENO" not in json.dumps(asdict(rep)).replace(str(tmp_path), "")


def test_a_reserved_pair_still_being_written_is_listed_without_its_folder(tmp_path):
    write_synthetic_pair(tmp_path / "SECRETGENO", name=f"{RESERVED}_{DAY}")
    write_synthetic_pair(tmp_path / "PLAINDIR", name=f"{FREE}_{DAY}")
    with pytest.warns(UserWarning):
        rep = qc.run_qc(tmp_path, run_finder=False, qc_cfg={**ON, "still_writing_s": 3600})
    assert sorted(rep.still_writing) == sorted([f"{RESERVED}_{DAY}", f"PLAINDIR/{FREE}_{DAY}"])


def test_the_unpaired_warning_does_not_name_a_reserved_sessions_folder(tmp_path):
    _, d2 = write_synthetic_pair(tmp_path / "SECRETGENO", name=f"{RESERVED}_{DAY}")
    d2.unlink()
    with pytest.warns(UserWarning) as w:
        qc.run_qc(tmp_path, run_finder=False, qc_cfg=ON)
    assert not any("SECRETGENO" in str(x.message) for x in w)


def test_each_hardware_only_recording_card_says_why_not_only_the_headline(tmp_path):
    from recording_qc.qc.report import _recording_card
    write_synthetic_pair(tmp_path, name=f"{RESERVED}_{DAY}")
    rec = qc.run_qc(tmp_path, run_finder=False, qc_cfg=ON).recordings[0]
    card = _recording_card(0, rec)
    assert "hardware checks only" in card and rec.hardware_only in card


def test_an_unset_reservation_file_stops_qc_before_any_recording_is_read(tmp_path, monkeypatch):
    """The real reservation reader on a reservation.yaml that says UNSET: QC must refuse, not read the
    file as "nothing reserved" and show a reserved machine's song."""
    from recording_qc import reservation as res
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "reservation.yaml").write_text("reserved_computers: UNSET\n", encoding="utf-8")
    monkeypatch.setattr(qc, "reserved_computers", lambda: res.reserved_computers(cfg))
    read = []
    monkeypatch.setattr(qc, "_check_recording", lambda *a, **k: read.append(a[0]))
    write_synthetic_pair(tmp_path / "rec", name=f"{RESERVED}_{DAY}")
    with pytest.raises(res.ReservationUnset):
        qc.run_qc(tmp_path / "rec", run_finder=False, qc_cfg=ON)
    assert read == []
