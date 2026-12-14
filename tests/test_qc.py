"""Tests for the recording-QC engine (`recording_qc.qc`).

The check functions run on synthetic 9-channel chambers, so these tests need no real `.h5`. The
end-to-end read path (`run_qc` over DAQ files) is in tests/test_qc_flow.py, on synthetic board files.
"""
from __future__ import annotations

import json
import sys
from typing import get_args

import numpy as np
import pytest

from recording_qc.io import load_analysis_config
from recording_qc.qc import app as qc_app
from recording_qc.qc import checks as qc
from recording_qc.qc import cli as qc_cli
from recording_qc.qc import report as qc_report
from recording_qc.qc.checks import (
    ChamberReport,
    CheckResult,
    QCReport,
    RecordingReport,
)
from recording_qc.qc.report import render_html, write_json_report
from recording_qc.rig import load_rig_config

RIG = load_rig_config()
GATE = {"dead_mic_peak_frac": 0.05, "dead_mic_abs_floor": 0.002, "clip_run_min": 3,
        # the measured amplifier rails, from the shipped config so a re-measurement flows through
        **{k: v for k, v in load_analysis_config()["ingest_gate"].items() if k.startswith("rail_")}}
FS = int(RIG["fs_hz"])


def _base_chamber(n: int = 2000, seed: int = 0) -> np.ndarray:
    """A clean 9-channel chamber: ~1.87 V pedestal plus a small AC signal on every mic."""
    rng = np.random.default_rng(seed)
    return 1.87 + 0.03 * rng.standard_normal((9, n))


def test_worst_and_run_helpers():
    assert qc._worst(["pass", "warn", "pass"]) == "warn"
    assert qc._worst(["pass", "fail", "warn"]) == "fail"
    assert qc._worst([]) == "pass"
    assert qc._true_runs(np.array([0, 1, 1, 1, 0, 1, 1], dtype=bool)).tolist() == [3, 2]
    assert qc._true_runs(np.zeros(5, dtype=bool)).tolist() == []


@pytest.mark.parametrize("bad", [np.array([]), np.array([1.87, np.nan, 1.88]),
                                 np.array([1.87, np.inf, 1.88])])
def test_rail_saturation_refuses_a_channel_it_cannot_measure(bad):
    """A NaN median would make every comparison False and report the channel clean."""
    with pytest.raises(ValueError, match="non-empty, finite"):
        qc.rail_saturation(bad, GATE, FS)


def test_clean_chamber_passes_all():
    x = _base_chamber()
    assert qc._dead_mic_check(x, "left", RIG, GATE).status == "pass"
    assert qc._clipping_check(x, "left", RIG, GATE).status == "pass"
    assert qc._pedestal_check(x, "left", RIG).status == "pass"


def test_dead_mic_flags_silent_channel():
    x = _base_chamber()
    x[3] = 1.87 + 1e-5 * np.random.default_rng(1).standard_normal(x.shape[1])   # unplugged mic
    r = qc._dead_mic_check(x, "left", RIG, GATE)
    assert r.status == "fail", "a channel with no signal at all is a dead input, not a warning"
    assert [d["position"] for d in r.data["dead"]] == ["ML"]
    assert len(r.data["dead"]) == 1


def test_a_nan_bearing_chamber_never_reports_all_nine_mics_carry_ac_signal():
    """One NaN sample must not hide a real dead mic, or the channel that carries the NaN.

    If the NaN reached `loudest`, the relative test would compare every channel against a NaN
    threshold, which is always False, and the chamber would report a clean result. ML is caught
    here by the absolute floor, but a mic quiet only relative to its neighbours would not be.
    """
    x = _base_chamber()
    x[3] = 1.87 + 1e-5 * np.random.default_rng(1).standard_normal(x.shape[1])   # a real dead mic
    x[7, 42] = np.nan                                                            # one bad sample

    r = qc._dead_mic_check(x, "left", RIG, GATE)

    assert r.status == "fail"
    assert r.data["nonfinite"] == ["UC"]
    assert [d["position"] for d in r.data["dead"]] == ["ML"]   # still found, not masked by the NaN


def test_a_non_finite_channel_does_not_set_the_loudness_reference():
    """`loudest` must come from the finite channels, or the relative floor is meaningless."""
    x = _base_chamber()
    x[7, 42] = np.nan

    r = qc._dead_mic_check(x, "left", RIG, GATE)

    # Assert the VALUE, not merely finiteness: `loudest = 0.0` is as broken as `loudest = NaN`
    # (both silently disable the relative arm) and a finiteness check cannot tell them apart.
    ac = x[np.arange(9) != 7] - x[np.arange(9) != 7].mean(axis=1, keepdims=True)
    expected = float(np.sqrt(np.mean(ac**2, axis=1)).max())
    assert r.data["loudest_ac_rms"] == pytest.approx(expected, rel=1e-3)
    assert r.data["dead"] == []            # no finite channel is near-silent here


def test_an_all_non_finite_chamber_fails_rather_than_passing():
    x = np.full((9, 2000), np.nan)

    r = qc._dead_mic_check(x, "left", RIG, GATE)

    assert r.status == "fail"
    assert len(r.data["nonfinite"]) == 9


def _rail_hi(ch: np.ndarray) -> float:
    return 2 * float(np.median(ch)) - float(GATE["rail_hi_below_2x_pedestal_v"])


def _rail_plateau(n: int, level: float, seed: int = 1) -> np.ndarray:
    """A saturated stretch as the rig records it: the rail plus its own noise (SD of several mV),
    so no two samples are equal. The old exact-equality test could not see this shape at all."""
    return level + 0.0078 * np.random.default_rng(seed).standard_normal(n)


def test_a_noisy_plateau_at_the_high_rail_is_an_event_and_only_info():
    """The defect: saturation on this rig never repeats a sample value, so a test for EXACT repeats
    found nothing. Brief saturation is normal and reported as info, never as a warn."""
    x = _base_chamber()
    x[5, 100:110] = _rail_plateau(10, _rail_hi(x[5]))
    assert len(set(np.round(x[5, 100:110], 12))) == 10, "fixture must not repeat a value"
    r = qc._clipping_check(x, "left", RIG, GATE)
    assert r.status == "info", r.detail
    (c,) = r.data["clipped"]
    assert c["position"] == "MR" and c["events_hi"] == 1 and c["events_lo"] == 0
    assert c["longest_run"] >= 10 and r.data["stuck"] == []


def test_the_low_rail_is_absolute_and_counted_separately():
    x = _base_chamber()
    x[1, 300:306] = _rail_plateau(6, float(GATE["rail_lo_v"]))
    r = qc._clipping_check(x, "left", RIG, GATE)
    (c,) = r.data["clipped"]
    assert c["position"] == "DC" and (c["events_hi"], c["events_lo"]) == (0, 1), c


def test_two_railed_samples_are_not_an_event():
    """`clip_run_min` is 3: a crest that touches the rail for two samples is not counted."""
    x = _base_chamber()
    x[5, 100:102] = _rail_plateau(2, _rail_hi(x[5]))
    assert qc._clipping_check(x, "left", RIG, GATE).status == "pass"


def test_exactly_clip_run_min_railed_samples_is_an_event():
    x = _base_chamber()
    n = int(GATE["clip_run_min"])
    x[5, 100:100 + n] = _rail_plateau(n, _rail_hi(x[5]))
    (c,) = qc._clipping_check(x, "left", RIG, GATE).data["clipped"]
    assert c["events_hi"] == 1 and c["longest_run"] == n


def test_a_loud_crest_that_stops_short_of_the_rail_is_not_saturation():
    """Anchored to the RAIL, not to the channel's own peak: a smooth loud crest whose top lies 80 mV
    below the rail spends several samples near its own peak and must still pass."""
    x = _base_chamber()
    top = _rail_hi(x[3]) - 0.080
    t = np.arange(-20, 21)
    x[3, 500:541] = 1.87 + (top - 1.87) * np.cos(2 * np.pi * 150 * t / FS)
    assert qc._clipping_check(x, "left", RIG, GATE).status == "pass"


def test_the_high_rail_is_per_channel_from_its_own_resting_level():
    """DR rests 70 mV lower than its neighbours, so its rail is 140 mV lower. Its saturation must be
    found at ITS rail, and UL's crest at the same voltage, far below UL's rail, must not be."""
    x = _base_chamber()
    x[2] -= 0.070                                         # DR rests lower
    level = _rail_hi(x[2])
    x[2, 500:520] = _rail_plateau(20, level)
    x[6, 900:905] = _rail_plateau(5, level, seed=2)       # UL: same volts, well under UL's own rail
    r = qc._clipping_check(x, "left", RIG, GATE)
    assert [c["position"] for c in r.data["clipped"]] == ["DR"], r.data["clipped"]


def test_a_channel_stuck_at_a_rail_warns():
    """The one saturation condition that is a fault, and the only check that can see it: the rail's
    noise keeps it above the dead-mic floor and it is not constant."""
    # 20 s, so one stuck second is 5% of the channel: the median is the resting level only while the
    # channel spends most of its time away from the rails (a real QC run sees 30 min).
    x = _base_chamber(n=20 * FS)
    w = int(float(GATE["rail_window_s"]) * FS)
    x[4, FS:FS + w] = _rail_plateau(w, _rail_hi(x[4]))   # one whole window at the rail
    r = qc._clipping_check(x, "left", RIG, GATE)
    assert r.status == "warn" and [s["position"] for s in r.data["stuck"]] == ["MC"], r.detail
    assert "MC" in r.detail and "STUCK" in r.detail
    assert qc._dead_mic_check(x, "left", RIG, GATE).status == "pass", "a stuck channel is not dead"


def test_a_channel_stuck_high_for_most_of_a_recording_is_left_to_the_pedestal_check():
    """The documented limit: stuck high long enough, the median rises and the channel's own high band
    moves out of reach. The pedestal check is what catches it, from the mean, long before."""
    x = _base_chamber(n=20 * FS)
    x[4, : 12 * FS] = _rail_plateau(12 * FS, _rail_hi(x[4]))
    assert qc._clipping_check(x, "left", RIG, GATE).data["stuck"] == []
    ped = qc._pedestal_check(x, "left", RIG)
    assert ped.status != "pass" and "MC" in ped.detail, ped.detail


def test_brief_saturation_spread_through_a_window_is_not_stuck():
    """Many short events inside one window stay below the stuck fraction."""
    x = _base_chamber(n=3 * FS)
    for k in range(40):                                   # 40 x 5 samples = 2% of a 1 s window
        x[4, FS + 200 * k: FS + 200 * k + 5] = _rail_plateau(5, _rail_hi(x[4]), seed=k)
    r = qc._clipping_check(x, "left", RIG, GATE)
    assert r.status == "info" and r.data["stuck"] == [], r.detail
    assert r.data["clipped"][0]["events_hi"] == 40


def test_the_stuck_window_fraction_is_exact():
    ch = np.full(4 * FS, 1.87)
    ch[::2] += 0.01                                       # not constant
    w = int(float(GATE["rail_window_s"]) * FS)
    ch[FS:FS + w // 2] = 3.70                             # half a window at the rail, exactly
    got = qc.rail_saturation(ch, GATE, FS)
    assert abs(got["max_window_frac"] - 0.5) < 1e-9 and got["stuck"], got


def test_a_constant_channel_is_reported_as_constant_not_as_saturation():
    """A channel with no dynamic range is constant, not clipping, even when it holds a rail value."""
    x = _base_chamber()
    x[4] = _rail_hi(x[3])                                 # MC constant, at a rail level

    r = qc._clipping_check(x, "left", RIG, GATE)

    assert r.status == "warn"
    assert r.data["constant"] == ["MC"]
    assert r.data["clipped"] == [] and r.data["stuck"] == []


def test_a_constant_channel_below_the_rail_is_still_reported():
    x = _base_chamber()
    x[4] = 1.87                          # MC flatlined at the pedestal, mid-range

    r = qc._clipping_check(x, "left", RIG, GATE)

    assert r.data["constant"] == ["MC"]
    assert r.data["clipped"] == []


def test_a_constant_channel_does_not_hide_saturation_in_the_rendered_detail():
    """`report.render_html` shows only `detail`, so both findings must reach that string.

    If one condition ended the check early, the other would survive in the JSON and disappear from
    the page a person actually reads.
    """
    x = _base_chamber()
    x[4] = 1.87                          # MC constant
    x[2, 500:520] = _rail_plateau(20, _rail_hi(x[2]))     # DR saturating

    r = qc._clipping_check(x, "left", RIG, GATE)

    assert r.status == "warn"
    assert r.data["constant"] == ["MC"]
    assert [c["position"] for c in r.data["clipped"]] == ["DR"]
    # Assert the POSITIONS reach the rendered string, not the specific nouns.
    assert "MC" in r.detail and "DR" in r.detail


def test_a_channel_with_one_nan_is_reported_as_non_finite_not_constant():
    """A NaN channel must be named, not silently dropped.

    NaN passes through both `max` and `min`, and comparing it against itself is False, so a NaN
    channel matches neither the constant test nor the rail test. Without a branch of its own it
    drops out of the report entirely and the chamber reads clean.
    """
    x = _base_chamber()
    x[7, 42] = np.nan                    # UC

    r = qc._clipping_check(x, "left", RIG, GATE)

    assert r.data["nonfinite"] == ["UC"]
    assert r.data["constant"] == []


def test_a_quiet_quantised_channel_does_not_flag():
    """A quiet channel on the converter's lattice repeats values constantly; with the rails fixed by
    measurement rather than by the channel's own extreme, that can no longer read as saturation."""
    x = _base_chamber()
    rng = np.random.default_rng(7)
    lsb = 3.289e-04
    x[3] = 1.87 + np.round(0.0008 * rng.standard_normal(x.shape[1]) / lsb) * lsb

    r = qc._clipping_check(x, "left", RIG, GATE)
    assert r.status == "pass", f"quiet quantised channel misreported: {r.detail}"


def test_pedestal_flags_off_channel():
    x = _base_chamber()
    x[7] += 1.5                          # mean ~3.4 V, outside the 1.7-2.0 V window
    r = qc._pedestal_check(x, "left", RIG)
    assert r.status == "warn"
    assert r.data["off"][0]["position"]


def _chamber_with_song(n: int = 200_000, dead: int | None = None, seed: int = 0) -> np.ndarray:
    """A 9-channel chamber where every mic but `dead` carries a common bursty song signal."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 10_000
    song = (np.sin(2 * np.pi * 2 * t) > 0.4).astype(float) * np.sin(2 * np.pi * 300 * t)   # gated 300 Hz
    x = 1.87 + 0.02 * rng.standard_normal((9, n))
    for i in range(9):
        if i != dead:
            x[i] += 0.3 * song
    return x


def test_mic_liveness_flags_non_tracking_mic():
    live = qc._load_liveness()
    x = _chamber_with_song(dead=3)                # one mic carries only noise, no song
    r = qc._mic_liveness_check(x, "left", RIG, live)
    assert r.status == "warn"
    assert len(r.data["flagged"]) == 1
    assert r.data["flagged"][0]["song_corr"] < live["dead_max"]


def test_mic_liveness_passes_when_all_track():
    live = qc._load_liveness()
    r = qc._mic_liveness_check(_chamber_with_song(dead=None), "left", RIG, live)
    assert r.status == "pass"


def test_mic_liveness_is_unchecked_not_passing_when_there_was_no_song_to_test_on():
    """"Could not test" must outrank "tested and fine", or the gate certifies what it never looked at.

    This is the ONLY check that can see a microphone which is unplugged but still carries a normal
    electrical level -- `dead_mic` reads that channel as live by construction -- so a chamber whose
    liveness was never established is not a clean chamber. `info` would rank EQUAL to `pass`, so the
    whole run would gate green.
    """
    live = qc._load_liveness()
    rng = np.random.default_rng(0)
    noise = 1.87 + 0.02 * rng.standard_normal((9, 200_000))   # no shared song
    r = qc._mic_liveness_check(noise, "left", RIG, live)
    assert r.status == "unchecked", "can't test liveness without song -- and that is not a pass"
    assert qc._ORDER[r.status] > qc._ORDER["pass"], "unchecked must outrank pass, not tie it"

    # THE SECOND PATH TO THE SAME VERDICT. `_mic_liveness_check` reaches `unchecked` two ways -- not
    # enough song (above) and a ValueError it cannot score (here) -- and only the first was covered,
    # so reverting the except branch to `info` gated a chamber GREEN on the one check that can see an
    # unplugged-but-electrically-normal microphone.
    # An all-zero chamber reaches the EXCEPT branch ("only 0 channel(s) have a usable floor"),
    # verified by its detail text -- a short or noisy chamber takes the `not ok` path above, so a
    # fixture chosen for brevity would have tested the same branch twice.
    r2 = qc._mic_liveness_check(np.zeros((9, 200_000)), "left", RIG, live)
    assert r2.detail.startswith("cannot test mic liveness"), (
        f"fixture no longer reaches the except branch: {r2.detail[:60]!r}")
    assert r2.status == "unchecked", f"the cannot-score path returned {r2.status!r}"
    assert qc._ORDER[r2.status] > qc._ORDER["pass"]


def test_a_no_finder_run_emits_an_unchecked_row_rather_than_nothing(tmp_path, monkeypatch):
    """THE HEADLINE FAILURE, driven through the code that emits the row rather than a hand-built one.

    With the finder off nothing appended a `mic_liveness` result at all, so the chamber's worst status
    was `pass` and the report read "Ready for DAS inference" for a chamber never tested for a
    disconnected microphone -- which `dead_mic` structurally cannot see, because an unplugged mic
    still carries a normal electrical level.

    Building the row by hand tests the LADDER and not the EMISSION: a missing emit branch would pass
    that. This drives `_check_recording`, with only the file read stubbed.
    """
    rng = np.random.default_rng(0)
    nine = 1.87 + 0.02 * rng.standard_normal((9, 50_000))
    monkeypatch.setattr(qc, "read_daq_samples", lambda p, rig: np.zeros((11, 50_000)))
    monkeypatch.setattr(qc, "channel_order_status", lambda p, rig: "verified")
    monkeypatch.setattr(qc, "reconstruct_setup", lambda *a, **k: nine)
    monkeypatch.setattr(qc, "board_sync_for_files", lambda *a, **k: {
        "offset_samples": 0, "drift_ppm": 0.0, "offset_source": "ai1", "sharpness": 30.0})

    rec = qc._check_recording("s1", tmp_path, tmp_path / "a_daq.h5", tmp_path / "a_2_daq.h5",
                              RIG, qc.load_analysis_config()["ingest_gate"], qc._load_liveness(),
                              run_finder=False)

    names = [c.name for ch in rec.chambers for c in ch.checks]
    assert "mic_liveness" in names, (
        "with the finder off NO liveness row was emitted, so the chamber gated `pass` unchecked")
    liveness = [c for ch in rec.chambers for c in ch.checks if c.name == "mic_liveness"]
    assert all(c.status == "unchecked" for c in liveness), [c.status for c in liveness]
    # Chamber level, not recording level: the pair also warns that a tmp folder has no experiment
    # sheet, and `warn` correctly outranks `unchecked`. What matters is that the chamber carrying only
    # clean checks plus the skip does NOT read as clean.
    assert all(ch.worst == "unchecked" for ch in rec.chambers), [ch.worst for ch in rec.chambers]

    clean = qc.RecordingReport(session="s1", genotype="G1", folder="f",
                               chambers=list(rec.chambers))
    rep = qc.QCReport(root="r", generated_utc="t", git_commit="c", git_dirty=False,
                      rig_config_sha="s", n_recordings=1, run_finder=False, recordings=[clean])
    assert rep.gate == "unchecked", "the run gated clean on a chamber nobody checked"
    html = qc_report.render_html(rep)
    # `X not in html` is satisfied by a render that produced almost NOTHING, so the page is asserted
    # to exist before anything is asserted about its content.
    assert "<html" in html.lower() and len(html) > 1000, f"render collapsed to {len(html)} chars"
    assert "could not be tested" in html, "the unchecked headline fell through to another gate's text"
    assert "look fine" not in html, "a run nobody fully tested reads as clean"
    assert "The song checks were turned off" in html, "the skipped check gives no next step"
    assert 'data-status="unchecked" open' in html, "an unchecked card rendered collapsed"
    assert 'onclick="qcFilter(true)"' in html, (
        "the issues-only control vanished, so unchecked cards cannot be filtered to")


@pytest.mark.parametrize("status", get_args(qc.Status))
def test_every_status_renders_everywhere_it_is_consumed(status):
    """Derived from the Literal, not spelled: a new status must not be addable without the colour,
    background, label, badge and CLI mark that go with it. Each of those is a separate dict and each
    KeyErrors independently."""
    assert status in qc_report._COLOR and status in qc_report._BG and status in qc_report._LABEL
    assert status in qc_cli._MARK
    assert status in qc._ORDER
    assert status in qc_app._ICON and status in qc_app._BANNER
    # DISTINCTNESS, not just presence: `_LABEL["unchecked"] = "PASS"` or `_MARK["unchecked"] = "OK  "`
    # satisfies membership while making the new status invisible on both operator surfaces.
    # `info` is a GOOD outcome and deliberately reads like a pass; every other status needs its own word.
    labels = [qc_report._LABEL[x] for x in get_args(qc.Status) if x != "info"]
    assert len(set(labels)) == len(labels), f"two statuses share a label: {labels}"
    assert qc_report._LABEL["info"] == qc_report._LABEL["pass"]
    if status not in ("pass", "info"):
        assert qc_cli._MARK[status] != qc_cli._MARK["pass"], (
            f"{status!r} prints the same terminal mark as a pass")
    rep = qc.QCReport(root="r", generated_utc="t", git_commit="c", git_dirty=False,
                      rig_config_sha="s", n_recordings=1)
    rec = qc.RecordingReport(session="s1", genotype="G1", folder="f")
    cham = qc.ChamberReport(side="left", setup=1)
    cham.checks.append(qc.CheckResult("x", status, "detail"))
    rec.chambers.append(cham)
    rep.recordings.append(rec)
    assert qc_report.render_html(rep), f"render_html could not complete for status {status!r}"


@pytest.mark.parametrize("gate,code,phrase", [
    ("pass", 0, None),
    ("unchecked", 0, "NOT FULLY TESTED"),
    ("warn", 0, "a look — see the yellow CHECK"),
    ("fail", 1, "unusable"),
])
def test_the_cli_says_something_distinct_for_every_gate(monkeypatch, tmp_path, capsys,
                                                        gate, code, phrase):
    """The `unchecked` fix landed in the HTML and NOT on the machine-readable surface.

    `--no-finder` now always gates `unchecked`, and the CLI exited 0 and printed no advisory at all --
    byte-identical to a clean run, and saying LESS than it says on `warn`. A status a script cannot
    see is not a gate.

    THE EXIT CODES ARE A DECISION, not an oversight: only `fail` is non-zero, so this
    test pins `("unchecked", 0)` on purpose. The advisory is what carries `unchecked` on the terminal,
    and a caller that must not proceed reads `gate` from the JSON report. Do not "fix" the 0 to a 1
    without changing the module docstring and the README, which now both say so.
    """
    rec = qc.RecordingReport(session="s1", genotype="G1", folder="f")
    cham = qc.ChamberReport(side="left", setup=1)
    cham.checks.append(qc.CheckResult("x", gate if gate != "pass" else "pass", "d"))
    rec.chambers.append(cham)
    rep = qc.QCReport(root="r", generated_utc="t", git_commit="c", git_dirty=False,
                      rig_config_sha="s", n_recordings=1, recordings=[rec])
    assert rep.gate == gate, "the fixture no longer produces the gate under test"

    monkeypatch.setattr(qc_cli, "run_qc", lambda *a, **k: rep)
    monkeypatch.setattr(sys, "argv", ["recording-qc", str(tmp_path), "--out", str(tmp_path)])
    assert qc_cli.main() == code, f"gate {gate} must exit {code}"
    out = capsys.readouterr().out
    if phrase:
        assert phrase in out, f"gate {gate} printed no advisory naming it"


@pytest.mark.parametrize("flag", [True, False])
def test_the_run_finder_flag_reaches_the_report(monkeypatch, tmp_path, flag):
    """The field exists so a --no-finder report is not byte-comparable to a full one. Nothing asserted
    the caller's value arrived, so dropping `run_finder=run_finder` left report.json claiming
    `run_finder: true` for a run that skipped the only disconnected-mic check."""
    monkeypatch.setattr(qc, "_discover_pairs", lambda root, qcfg=None, reserved=None: ([], [], [], []))
    with pytest.warns(UserWarning, match="no complete DAQ pairs"):
        rep = qc.run_qc(tmp_path, run_finder=flag)
    assert rep.run_finder is flag


def test_the_status_ladder_keeps_info_level_with_pass():
    """`info` is `song_present`'s GOOD outcome ("N pulse + M sine candidate range(s)"), so promoting
    it alongside `unchecked` would gate every healthy chamber. Pinned because the two look alike."""
    assert qc._ORDER["info"] == qc._ORDER["pass"]
    assert qc._ORDER["unchecked"] > qc._ORDER["pass"]
    assert qc._ORDER["warn"] > qc._ORDER["unchecked"], "a real defect must still outrank a skip"


@pytest.mark.parametrize("status,expected", [
    ("verified", "pass"),
    ("absent", "unchecked"),
    ("unparseable", "unchecked"),
])
def test_qc_does_not_claim_the_wiring_was_verified_when_it_was_not(tmp_path, monkeypatch,
                                                                  status, expected):
    """`read_daq_samples` skips the channel-order comparison when `analog_chans_in` is absent or
    unparseable, and QC reported "channel order matches the wiring" either way.

    That is the one claim in this battery that cannot be recovered from later: the positional
    channel map then names the wrong physical microphone in every downstream artifact, and nothing
    says so. The acquisition protocol has already been edited once and a new writer is planned, so
    an absent attribute is not hypothetical.
    """
    rng = np.random.default_rng(0)
    monkeypatch.setattr(qc, "read_daq_samples", lambda p, rig: np.zeros((11, 50_000)))
    monkeypatch.setattr(qc, "channel_order_status", lambda p, rig: status)
    monkeypatch.setattr(qc, "reconstruct_setup",
                        lambda *a, **k: 1.87 + 0.02 * rng.standard_normal((9, 50_000)))
    monkeypatch.setattr(qc, "board_sync_for_files", lambda *a, **k: {
        "offset_samples": 0, "drift_ppm": 0.0, "offset_source": "ai1", "sharpness": 30.0})

    rec = qc._check_recording("s1", tmp_path, tmp_path / "a_daq.h5", tmp_path / "a_2_daq.h5",
                              RIG, qc.load_analysis_config()["ingest_gate"], qc._load_liveness(),
                              run_finder=False)
    chk = next(c for c in rec.checks if c.name == "read_and_channel_order")
    assert chk.status == expected, f"{status!r} reported as {chk.status!r}: {chk.detail}"
    if expected == "unchecked":
        assert "NOT verified" in chk.detail
        assert qc._ORDER[chk.status] > qc._ORDER["pass"], "an unverified wiring must outrank pass"


def test_discover_pairs_only_complete_and_names_what_it_dropped(tmp_path):
    """A half-delivered session must be NAMED, not silently skipped.

    `n_recordings` counts complete pairs, so a run over thirty recordings where one board file never
    arrived reports twenty-nine with a clean gate and says nothing about the thirtieth. A board-2
    file can arrive long after its partner. A chamber's
    nine microphones are split across BOTH boards, so a half-delivered session cannot be
    reconstructed at all: it is an absent recording, not a degraded one.
    """
    d = tmp_path / "exp"
    d.mkdir()
    for name in ("rec1_daq.h5", "rec1_2_daq.h5", "rec2_daq.h5"):   # rec2 is missing its second board
        (d / name).write_bytes(b"stub")

    with pytest.warns(UserWarning, match="only one board file"):
        pairs, unpaired, _, _ = qc._discover_pairs(tmp_path)
    assert len(pairs) == 1 and pairs[0][0] == "rec1"
    assert len(unpaired) == 1 and "rec2" in unpaired[0], unpaired


def test_a_half_delivered_session_reaches_the_report_not_just_a_warning(tmp_path):
    """stderr is redirected in any scripted run, so the warning alone is not a record. The count has
    to be in the artifact a reader opens."""
    d = tmp_path / "exp"
    d.mkdir()
    (d / "rec2_daq.h5").write_bytes(b"stub")          # one board only
    with pytest.warns(UserWarning):
        rep = qc.run_qc(tmp_path, run_finder=False)
    assert rep.n_recordings == 0
    assert len(rep.unpaired_sessions) == 1 and "rec2" in rep.unpaired_sessions[0]
    loaded = json.loads(write_json_report(rep, tmp_path / "r.json").read_text())
    assert loaded["unpaired_sessions"], "the JSON report does not carry the dropped session"


def test_report_renders_and_json_gate(tmp_path):
    rep = QCReport(
        root="folder", generated_utc="t", git_commit="abc123", git_dirty=False,
        rig_config_sha="sha", n_recordings=1,
        recordings=[RecordingReport(
            "sess1", "G1", "/f",
            checks=[CheckResult("read_and_channel_order", "pass", "ok")],
            chambers=[ChamberReport("left", 1, [CheckResult("dead_mic", "warn", "1 near-silent")])])])
    assert rep.gate == "warn"
    html = render_html(rep)
    assert "CHECK" in html and "sess1" in html and "<!doctype html>" in html
    assert "look fine" not in html, "a warn gate must never read as clean"
    p = write_json_report(rep, tmp_path / "report.json")
    loaded = json.loads(p.read_text())
    assert loaded["gate"] == "warn"
    assert loaded["recordings"][0]["session"] == "sess1"


def test_empty_folder_warns_and_fails_gate(tmp_path):
    with pytest.warns(UserWarning, match="no complete DAQ pairs"):
        report = qc.run_qc(tmp_path, run_finder=False)
    assert report.n_recordings == 0
    assert report.gate == "fail"   # nothing to certify -> not safe to infer
