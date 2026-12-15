"""Tests for the morning camera check: the movie reader, the camera measures, the statuses and the routing.

Every movie here is synthetic: an uncompressed AVI written byte by byte (`synthetic.write_synthetic_avi`)
or an MJPEG movie written by OpenCV. No real recording or video is read.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy import ndimage

from recording_qc.qc import checks as qc
from recording_qc.qc import cli as qc_cli
from recording_qc.qc import explain, morning, video_io
from recording_qc.qc.camera_measures import (
    CameraAccumulator,
    FrameSizeChanged,
    NoFramesDecoded,
    camera_settings,
    noise_from_pairs,
    noise_from_spread,
    percentile_from_hist,
    row_at,
    sample_positions,
    sharpness,
    startup_row,
)
from recording_qc.qc.report import render_html, write_json_report
from recording_qc.qc.synthetic import write_synthetic_avi, write_synthetic_pair

_REPO = Path(__file__).resolve().parents[1]
QCFG = {**qc.load_qc_config(), "still_writing_s": 0, "size_probe_s": 0}
# Limits set for the must-fail cases. Hand-worked below: the sharp test scene's Laplacian measure is
# about 0.026 and its Tenengrad measure about 2.44; the blurred scene's are far below both limits.
SET = {**QCFG, "camera_frames_vs_timestamps_tolerance": 0, "camera_dark_mean_below": 20.0,
       "camera_saturated_share_above": 0.05, "camera_focus_laplacian_below": 0.01,
       "camera_focus_tenengrad_below": 1.0, "camera_repeated_frames_share_above": 0.5}
NEW_KEYS = ("camera_files", "camera_chambers", "camera_read_s", "camera_read_frames_without_timestamps",
            "camera_saturated_grey", "camera_sample_frames", "camera_drift_edge_share",
            "camera_report_decimals", "camera_frames_vs_timestamps_tolerance", "camera_dark_mean_below",
            "camera_saturated_share_above", "camera_focus_laplacian_below", "camera_focus_tenengrad_below",
            "camera_count_whole_movie", "camera_repeated_frames_share_above", "camera_focus_min_mean_grey")
CTRL = min(qc.load_control_folders())
S2 = "computer_2_localhost-20270105_080000"
S1 = "computer_1_localhost-20270105_080000"
_FRAME_NS = 9_524_304          # 105 frames per second


def _scene(h=40, w=162, mu=128.0, amp=50.0):
    """mu + amp * sin(pi/4 * x - pi/8): 8 pixels per period, columns 1..160 hold exactly 20 periods and
    columns 0 and 161 cancel, so the image mean is exactly mu."""
    x = np.arange(w)
    return np.tile(mu + amp * np.sin(np.pi / 4 * x - np.pi / 8), (h, 1))


def _frames(scene, n=24, noise=2.0, seed=1, gain=1.0):
    rng = np.random.default_rng(seed)
    return [np.clip(np.rint(gain * (scene + noise * rng.standard_normal(scene.shape))), 0, 255).astype(np.uint8)
            for _ in range(n)]


def _check(tmp_path, frames, cfg=SET, session=S2, camera="1", ts_rows=None):
    """Write one camera's movie (and optionally a timestamp file of `ts_rows` rows), run its checks."""
    name = f"{session}{'_2' if camera == '2' else ''}"
    write_synthetic_avi(tmp_path / f"{name}.avi", frames)
    ts = None
    if ts_rows is not None:
        ts = tmp_path / f"{name}_timestamps.h5"
        _write_ts(ts, ts_rows)
    rep = morning.check_camera(tmp_path, session, camera, camera_settings(cfg), ts)
    return {c.name: c for c in rep.checks}


def _write_ts(path, rows):
    import h5py
    cam = 2.2e15 + np.arange(rows, dtype=np.float64) * _FRAME_NS
    with h5py.File(path, "w") as f:
        f["timeStamps"] = np.column_stack([1.78e9 + (cam - cam[0]) / 1e9, cam])


def _touch(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"stub")


# ------------------------------------------------------------------------------- writer and reader
def test_the_synthetic_avi_is_byte_exact_and_its_sizes_add_up(tmp_path):
    fr = _frames(_scene(7, 13), n=3)
    a = write_synthetic_avi(tmp_path / "a.avi", fr).read_bytes()
    b = write_synthetic_avi(tmp_path / "b.avi", fr).read_bytes()
    assert a == b
    assert a[:4] == b"RIFF" and a[8:12] == b"AVI " and int.from_bytes(a[4:8], "little") == len(a) - 8
    # 13 px * 3 bytes = 39, padded to 40 per row; 7 rows; 3 frames of 280 bytes each.
    assert a.count(b"00db") == 6 and len(a) > 3 * 280


def test_an_uncompressed_movie_decodes_exactly_and_upright(tmp_path):
    rng = np.random.default_rng(5)
    bgr = rng.integers(0, 256, (4, 37, 51, 3), dtype=np.uint8)      # odd width: padded rows
    bgr[:, :10] = 255                                               # bright top: a flip changes it
    write_synthetic_avi(tmp_path / "c.avi", list(bgr))
    with video_io.open_video(tmp_path / "c.avi") as v:
        got = [g for g, _ in v]
        assert v.header.width == 51 and v.header.height == 37
    want = [video_io.grey_from_bgr(f)[0] for f in bgr]
    assert len(got) == 4 and all(np.array_equal(g, w) for g, w in zip(got, want, strict=True))
    assert not np.array_equal(got[0], want[0][::-1]), "the pattern cannot tell a flipped decode"


def test_the_grey_formula_is_bt601_in_integers_and_exact_for_mono():
    # (299*255 + 500)//1000 = 76; (587*255 + 500)//1000 = 150; (114*255 + 500)//1000 = 29.
    f = np.zeros((1, 3, 3), dtype=np.uint8)
    f[0, 0, 2], f[0, 1, 1], f[0, 2, 0] = 255, 255, 255
    grey, mono = video_io.grey_from_bgr(f)
    assert grey.tolist() == [[76, 150, 29]] and mono is False
    plane = np.arange(256, dtype=np.uint8).reshape(16, 16)
    grey, mono = video_io.grey_from_bgr(np.repeat(plane[:, :, None], 3, axis=2))
    assert np.array_equal(grey, plane) and mono is True


def test_an_mjpeg_movie_round_trips_within_a_grey_level_or_two(tmp_path):
    scene = ndimage.gaussian_filter(_scene(48, 64), 1.0)
    frames = _frames(scene, n=10, noise=0.0)
    vw = cv2.VideoWriter(str(tmp_path / "m.avi"), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    assert vw.isOpened()
    for f in frames:
        vw.write(np.repeat(f[:, :, None], 3, axis=2))
    vw.release()
    with video_io.open_video(tmp_path / "m.avi") as v:
        got = [g for g, _ in v]
        assert v.header.fourcc == "MJPG"
    assert len(got) == 10
    assert abs(float(np.mean(got)) - float(np.mean(frames))) < 2.0


@pytest.mark.parametrize("content", [b"", b"this is not a movie " * 20])
def test_an_empty_or_non_video_avi_is_refused_by_the_reader(tmp_path, content):
    (tmp_path / "x.avi").write_bytes(content)
    with pytest.raises(video_io.VideoReadError, match="cannot be opened as a movie"):
        video_io.open_video(tmp_path / "x.avi")


def test_cv2_is_imported_only_by_the_video_reader():
    users = []
    for py in sorted((_REPO / "src").rglob("*.py")):
        for node in ast.walk(ast.parse(py.read_text())):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            if any(n == "cv2" or n.startswith("cv2.") for n in names):
                users.append(py.relative_to(_REPO).as_posix())
    assert users == ["src/recording_qc/qc/video_io.py"]


def test_the_decoder_provenance_names_opencv_and_ffmpeg():
    d = video_io.decoder_info()
    assert d["opencv"] == cv2.__version__ and "avcodec" in d["ffmpeg"]


# ------------------------------------------------------------------------------------- measures
def test_sharpness_matches_the_hand_worked_sinusoid():
    """mu 128, amp 50, 8 px per period. Laplacian of the sinusoid: (2 - 2 cos(pi/4)) * amp * sin, so its
    variance over whole periods is amp^2 (2 - sqrt 2)^2 / 2 = 428.932, / 128^2 = 0.0261799. Sobel x of
    f(x): 4 * 2 amp sin(pi/4) cos, mean square 32 amp^2 sin^2(pi/4) = 16 amp^2, / 128^2 = 2.44140625.
    With noise variance 4 over 16 frames the Laplacian loses 20 * 4 / 16 / 16384 = 0.00030518 and the
    Tenengrad 24 * 4 / 16 / 16384 = 0.00036621."""
    m = _scene()
    s = sharpness(m, 0.0, 16)
    assert s["laplacian"] == pytest.approx(0.0261799, rel=1e-5)
    assert s["tenengrad"] == pytest.approx(2.44140625, rel=1e-9)
    s = sharpness(m, 4.0, 16)
    assert s["laplacian"] == pytest.approx(0.0261799 - 0.00030518, rel=1e-4)
    assert s["tenengrad"] == pytest.approx(2.44140625 - 0.00036621, rel=1e-6)
    assert sharpness(np.zeros((5, 5)), 1.0, 4)["laplacian"] is None      # black: no division by zero


def test_sample_positions_and_the_start_up_row():
    assert sample_positions(0, 9, 4) == [0, 3, 6, 9]          # 0, 3, 6, 9 exactly
    assert sample_positions(5, 5, 4) == [5]
    assert sample_positions(3, 2, 4) == []
    # rows at 9.524304 ms: the first row at or after 5 s is ceil(5 / 0.009524304) = 525.
    cam = 2.2e15 + np.arange(600, dtype=np.float64) * _FRAME_NS
    assert startup_row(cam, 5.0) == 525
    assert startup_row(cam[:10], 5.0) == 10


def test_flicker_and_drift_are_hand_checkable():
    # Frame means 100, 110 alternating: mean 105, std 5, CV 5/105 = 0.047619. Ramp 0..90 over 10
    # frames with edge share 0.1: one frame each end, drift 90.
    acc = CameraAccumulator([0, 3], 0, 4)
    for k in range(10):
        acc.add(np.full((4, 4), 100 + 10 * (k % 2), dtype=np.uint8), True)
    assert acc.result(0.1, 250)["frame_mean_cv"] == pytest.approx(0.047619, abs=1e-6)
    acc = CameraAccumulator([0, 3], 0, 4)
    for k in range(10):
        acc.add(np.full((4, 4), 10 * k, dtype=np.uint8), True)
    out = acc.result(0.1, 250)
    assert out["drift_grey"] == 90.0 and out["identical_consecutive_share"] == 0.0


def test_zero_frames_raise_before_any_nan_and_a_size_change_raises():
    with pytest.raises(NoFramesDecoded):
        CameraAccumulator([0], 0, 4).result(0.1, 250)
    acc = CameraAccumulator([0], 0, 4)
    acc.add(np.zeros((4, 4), dtype=np.uint8), True)
    with pytest.raises(FrameSizeChanged):
        acc.add(np.zeros((4, 5), dtype=np.uint8), True)


# ------------------------------------------------------------------------------ must-fail cases
def test_a_clean_scene_passes_every_check_with_limits_set(tmp_path):
    c = _check(tmp_path, _frames(_scene()), ts_rows=24)
    assert {n: r.status for n, r in c.items()} == {"camera_file": "pass", "camera_light": "pass",
                                                   "camera_focus": "pass"}, {n: r.detail for n, r in c.items()}


def test_a_blurred_camera_fails_focus_while_brightness_holds(tmp_path):
    sharp = _check(tmp_path / "a", _frames(_scene()))
    blur = _check(tmp_path / "b", _frames(ndimage.gaussian_filter(_scene(), 2.0)))
    assert blur["camera_focus"].status == "fail" and sharp["camera_focus"].status == "pass"
    ms, mb = sharp["camera_light"].data["measures"], blur["camera_light"].data["measures"]
    assert abs(ms["mean_grey"] - mb["mean_grey"]) < 1.0
    assert "focus ring" in explain.advice(blur["camera_focus"])


def test_a_dark_camera_fails_light(tmp_path):
    c = _check(tmp_path, _frames(_scene(mu=10.0, amp=4.0)))
    assert c["camera_light"].status == "fail" and c["camera_light"].data["breached"] == ["dark"]
    assert "lens cap" in explain.advice(c["camera_light"])


def test_a_saturated_camera_fails_light(tmp_path):
    c = _check(tmp_path, _frames(_scene(mu=230.0, amp=50.0)))
    assert c["camera_light"].status == "fail" and c["camera_light"].data["breached"] == ["saturated"]
    assert "clipped white" in explain.advice(c["camera_light"])


def test_an_all_black_camera_fails_light_and_reads_as_a_blank_picture(tmp_path):
    c = _check(tmp_path, [np.zeros((40, 64), dtype=np.uint8)] * 20)
    assert c["camera_light"].status == "fail"
    assert c["camera_file"].status == "fail" and "blank" in c["camera_file"].data["reasons"]
    assert "exact_copies" not in c["camera_file"].data["reasons"]
    assert "lens cap" in explain.advice(c["camera_file"])
    assert c["camera_focus"].status == "unchecked"


def test_a_frozen_camera_fails_the_file_check(tmp_path):
    c = _check(tmp_path, _frames(_scene(), n=1) * 20, ts_rows=20)
    assert c["camera_file"].status == "fail" and "exact_copies" in c["camera_file"].data["reasons"]
    assert "streaming live" in explain.advice(c["camera_file"]) and "lens cap" not in explain.advice(c["camera_file"])


def test_a_gain_change_alone_does_not_move_sharpness(tmp_path):
    a = _check(tmp_path / "a", _frames(_scene(), gain=1.0))["camera_focus"].data["measures"]
    b = _check(tmp_path / "b", _frames(_scene(), gain=0.5))["camera_focus"].data["measures"]
    assert b["laplacian"] == pytest.approx(a["laplacian"], rel=0.05)
    assert b["tenengrad"] == pytest.approx(a["tenengrad"], rel=0.05)


def test_a_noise_change_alone_does_not_move_corrected_sharpness(tmp_path):
    a = _check(tmp_path / "a", _frames(_scene(), noise=1.0))["camera_focus"].data["measures"]
    b = _check(tmp_path / "b", _frames(_scene(), noise=8.0))["camera_focus"].data["measures"]
    assert b["laplacian"] == pytest.approx(a["laplacian"], rel=0.03)
    # The correction is what holds it: the raw value moves by more than the tolerance.
    assert b["laplacian_raw"] > a["laplacian_raw"] * 1.03


def test_a_truncated_movie_fails_against_its_timestamp_rows(tmp_path):
    write_synthetic_avi(tmp_path / f"{S2}.avi", _frames(_scene(), n=12))
    raw = (tmp_path / f"{S2}.avi").read_bytes()
    (tmp_path / f"{S2}.avi").write_bytes(raw[: len(raw) // 2])
    _write_ts(tmp_path / f"{S2}_timestamps.h5", 12)
    rep = morning.check_camera(tmp_path, S2, "1", camera_settings(SET), tmp_path / f"{S2}_timestamps.h5")
    c = rep.checks[0]
    assert c.status == "fail" and "frame_count_mismatch" in c.data["reasons"]
    assert c.data["frames_minus_rows"] < 0
    loose = morning.check_camera(tmp_path, S2, "1", camera_settings(QCFG), tmp_path / f"{S2}_timestamps.h5")
    assert loose.checks[0].status == "unchecked" and loose.checks[0].data["frames_minus_rows"] < 0


def test_a_frame_count_mismatch_beyond_the_tolerance_fails_and_within_it_passes(tmp_path):
    assert _check(tmp_path / "a", _frames(_scene(), n=20), ts_rows=22)["camera_file"].status == "fail"
    ok = {**SET, "camera_frames_vs_timestamps_tolerance": 2}
    assert _check(tmp_path / "b", _frames(_scene(), n=20), cfg=ok, ts_rows=22)["camera_file"].status == "pass"


@pytest.mark.parametrize("content", [b"", b"not a movie at all " * 30])
def test_a_zero_byte_or_non_video_avi_fails_the_file_check(tmp_path, content):
    (tmp_path / f"{S2}.avi").write_bytes(content)
    rep = morning.check_camera(tmp_path, S2, "1", camera_settings(SET), None)
    by = {c.name: c for c in rep.checks}
    assert by["camera_file"].status == "fail" and by["camera_file"].data["reasons"] == ["unreadable"]
    assert by["camera_light"].status == "unchecked" and by["camera_focus"].status == "unchecked"
    assert "could not be read" in explain.advice(by["camera_file"])


class _FakeFile:
    def __init__(self, name):
        self.name = name

    def is_file(self):
        return True


class _FakeFolder:
    def __init__(self, names):
        self._names = names

    def iterdir(self):
        return [_FakeFile(n) for n in self._names]


def test_two_files_matching_one_camera_are_refused_before_any_decode(monkeypatch):
    monkeypatch.setattr(video_io, "open_video", lambda p: pytest.fail("a movie was opened"))
    folder = _FakeFolder([f"{S2}.avi", f"{S2}.AVI", f"{S2}_2.avi"])
    rep = morning.check_camera(folder, S2, "1", camera_settings(SET), None)
    assert rep.checks[0].status == "fail" and rep.checks[0].data["reasons"] == ["two_files"]


def test_camera_files_are_matched_by_exact_name_not_by_containing_2(tmp_path):
    for n in (f"{S2}_2.avi", f"{S2}_2_extra.avi", f"x{S2}.avi"):
        _touch(tmp_path / n)
    found = qc.camera_movie_files(tmp_path, S2, QCFG["camera_files"])
    assert found["1"] == [] and [p.name for p in found["2"]] == [f"{S2}_2.avi"]
    _touch(tmp_path / f"{S2.upper()}.AVI")
    assert [p.name for p in qc.camera_movie_files(tmp_path, S2, QCFG["camera_files"])["1"]] == [f"{S2.upper()}.AVI"]


class _FakeStream:
    def __init__(self, frames, header_frames=7, header_fps=1.0):
        self._frames = frames
        self.header = video_io.VideoHeader("FAKE", 4, 4, header_fps, header_frames)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def __iter__(self):
        for f in self._frames:
            yield f, True

    def count(self):
        return len(self._frames)


def test_a_frame_size_change_fails_the_file_check(tmp_path, monkeypatch):
    frames = [np.zeros((4, 4), np.uint8), np.ones((4, 4), np.uint8), np.zeros((5, 4), np.uint8)]
    monkeypatch.setattr(video_io, "open_video", lambda p: _FakeStream(frames))
    _touch(tmp_path / f"{S2}.avi")
    rep = morning.check_camera(tmp_path, S2, "1", camera_settings(SET), None)
    assert rep.checks[0].status == "fail" and rep.checks[0].data["reasons"] == ["size_changed"]


def test_the_header_frame_count_and_rate_decide_nothing(tmp_path, monkeypatch):
    frames = _frames(_scene(8, 10), n=9)
    outs = []
    for hf, fps in ((9, 30.0), (100000, 0.001)):
        monkeypatch.setattr(video_io, "open_video", lambda p, hf=hf, fps=fps: _FakeStream(frames, hf, fps))
        _touch(tmp_path / f"{S2}.avi")
        rep = morning.check_camera(tmp_path, S2, "1", camera_settings(SET), None)
        outs.append([(c.status, {k: v for k, v in c.data.items() if not k.startswith("header_")})
                     for c in rep.checks])
    assert outs[0] == outs[1]


def test_samples_come_from_the_timestamp_rows_after_start_up(tmp_path):
    c = _check(tmp_path, _frames(_scene(6, 8), n=600, noise=1.0), cfg=QCFG, ts_rows=600)["camera_file"]
    # first row at or after 5 s: 525; the window holds all 600 rows (65 s would be 6825), and the last
    # sample is 598 so that its next frame, 599, is inside the window.
    assert c.data["sampled_positions"][0] == 525 and c.data["sampled_positions"][-1] == 598
    assert c.data["positions_from"] == "planned" and c.data["read_window"].startswith("timestamp rows")


def test_the_check_is_deterministic(tmp_path):
    fr = _frames(_scene())
    a = _check(tmp_path / "a", fr)
    b = _check(tmp_path / "b", fr)
    assert [(c.status, c.detail, c.data) for c in a.values()] == [(c.status, c.detail, c.data) for c in b.values()]


# ---------------------------------------------------------------------------- null limits
def test_with_limits_null_each_camera_check_is_unchecked_never_pass(tmp_path):
    c = _check(tmp_path, _frames(_scene()), cfg=QCFG, ts_rows=24)
    assert {n: r.status for n, r in c.items()} == dict.fromkeys(c, "unchecked")
    assert c["camera_light"].data["measures"]["mean_grey"] == pytest.approx(128, abs=1)
    assert c["camera_focus"].data["measures"]["laplacian"] > 0
    assert c["camera_file"].data["frames_minus_rows"] == 0
    assert all(explain.advice(r) for r in c.values())


def _control_run(tmp_path, cfg=QCFG, session=S2, root=None):
    d = tmp_path / CTRL
    for n in (f"{session}_daq.h5", f"{session}_2_daq.h5"):
        _touch(d / n)
    for cam in ("", "_2"):
        write_synthetic_avi(d / f"{session}{cam}.avi", _frames(_scene(20, 34), n=12))
    with pytest.warns(UserWarning, match="no complete DAQ pairs"):
        return qc.run_qc(root or tmp_path, run_finder=False, qc_cfg=cfg)


def test_with_limits_null_the_morning_gate_is_unchecked(tmp_path):
    rep = _control_run(tmp_path)
    assert rep.morning_gate == "unchecked"
    assert all(c.status == "unchecked" for cam in rep.morning[0].cameras for c in cam.checks)


# --------------------------------------------------------------------------------------- routing
def test_a_control_folder_pair_goes_to_the_morning_section_only(tmp_path):
    rep = _control_run(tmp_path)
    assert rep.recordings == [] and rep.n_recordings == 0 and rep.gate == "fail"   # gate as it always was
    assert [m.session for m in rep.morning] == [S2]
    assert [cam.camera for cam in rep.morning[0].cameras] == ["1", "2"]
    assert rep.video_decoder and rep.video_decoder["opencv"] == cv2.__version__


def test_pointing_at_the_control_folder_itself_goes_to_the_morning_section(tmp_path):
    rep = _control_run(tmp_path, root=tmp_path / CTRL)
    assert rep.recordings == [] and [m.session for m in rep.morning] == [S2]


def test_no_fly_session_ever_reaches_the_movie_reader(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(video_io, "open_video", lambda p: calls.append(p) or pytest.fail("opened"))
    monkeypatch.setattr(video_io.cv2, "VideoCapture", lambda *a, **k: calls.append(a) or pytest.fail("opened"))
    for s in (S2, S1):
        write_synthetic_pair(tmp_path / "flies", name=s)
        for cam in ("", "_2"):
            write_synthetic_avi(tmp_path / "flies" / f"{s}{cam}.avi", _frames(_scene(8, 10), n=3))
    rep = qc.run_qc(tmp_path, run_finder=False, qc_cfg=QCFG)
    assert rep.n_recordings == 2 and calls == [] and rep.morning_gate is None and rep.video_decoder is None


def test_the_morning_path_does_reach_the_movie_reader(tmp_path, monkeypatch):
    calls = []
    real = video_io.open_video
    monkeypatch.setattr(video_io, "open_video", lambda p: calls.append(p) or real(p))
    _control_run(tmp_path)
    assert calls


def test_a_failing_morning_check_leaves_the_session_gate_unchanged(tmp_path, monkeypatch, capsys):
    write_synthetic_pair(tmp_path / "flies", name=S2)
    alone = qc.run_qc(tmp_path, run_finder=False, qc_cfg=QCFG)
    for n in (f"{S2}_daq.h5", f"{S2}_2_daq.h5"):
        _touch(tmp_path / CTRL / n)                         # no movies: camera_file fails
    both = qc.run_qc(tmp_path, run_finder=False, qc_cfg=QCFG)
    assert both.morning_gate == "fail" and alone.morning_gate is None
    assert both.gate == alone.gate and both.n_recordings == alone.n_recordings == 1
    assert both.gate != "fail"
    monkeypatch.setattr(qc_cli, "run_qc", lambda *a, **k: both)
    monkeypatch.setattr(sys, "argv", ["recording-qc", str(tmp_path), "--out", str(tmp_path / "out")])
    assert qc_cli.main() == 1
    out = capsys.readouterr().out
    assert "Morning gate: FAIL" in out and "not next to the recording" in out


def _gate_report(fly: str | None, morning_status: str | None) -> qc.QCReport:
    recs = []
    if fly is not None:
        rec = qc.RecordingReport("computer_2_x-20270101_1", None, "f")
        rec.checks.append(qc.CheckResult("board_sync", fly, "d"))
        recs.append(rec)
    mornings = []
    if morning_status is not None:
        mornings.append(qc.MorningReport("computer_2_m-20270101_1", "f",
                                         checks=[qc.CheckResult("camera_file", morning_status, "d")]))
    return qc.QCReport(root="r", generated_utc="t", git_commit="c", git_dirty=False, rig_config_sha="s",
                       n_recordings=len(recs), recordings=recs, morning=mornings)


@pytest.mark.parametrize("fly,mgate,code", [
    ("pass", None, 0), ("pass", "unchecked", 0), ("warn", "warn", 0), ("pass", "fail", 1),
    ("fail", None, 1), ("fail", "pass", 1), (None, "pass", 0), (None, "unchecked", 0), (None, "fail", 1),
    (None, None, 1)])
def test_the_exit_code_rule(fly, mgate, code):
    r = _gate_report(fly, mgate)
    assert r.morning_only == (fly is None and mgate is not None)
    assert qc_cli.exit_code(r) == code


def test_the_cli_help_states_the_exit_rule(capsys):
    with pytest.raises(SystemExit):
        qc_cli.main(["--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "morning_gate" in out and "is fail" in out


def test_a_reserved_machine_morning_report_shows_numbers_and_no_folder_path(tmp_path, monkeypatch):
    rep = _control_run(tmp_path, session=S1)
    m = rep.morning[0]
    assert m.folder == "" and "reserved" in m.folder_hidden
    focus = next(c for c in m.cameras[0].checks if c.name == "camera_focus")
    assert focus.data["measures"]["laplacian"] is not None
    write_json_report(rep, tmp_path / "r.json")
    text = (tmp_path / "r.json").read_text()
    html = render_html(rep)
    folder = str((tmp_path / CTRL).absolute())
    assert folder not in text and folder not in html
    assert json.loads(text)["morning_gate"] == "unchecked"
    assert "<img" not in html and "data:image" not in html


def test_a_reserved_machine_morning_error_is_scrubbed_of_the_folder_path(tmp_path, monkeypatch):
    def broken(p):
        raise video_io.VideoReadError(f"{Path(p).absolute()} broke")
    monkeypatch.setattr(video_io, "open_video", broken)
    rep = _control_run(tmp_path, session=S1)
    write_json_report(rep, tmp_path / "r.json")
    text = (tmp_path / "r.json").read_text()
    assert str((tmp_path / CTRL).absolute()) not in text and "<recording folder>" in text
    assert rep.morning_gate == "fail"


def test_a_control_movie_still_being_written_is_not_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(video_io, "open_video", lambda p: pytest.fail("opened"))
    for n in (f"{S2}_daq.h5", f"{S2}_2_daq.h5", f"{S2}.avi"):
        _touch(tmp_path / CTRL / n)
    with pytest.warns(UserWarning, match="no complete DAQ pairs"):
        rep = qc.run_qc(tmp_path, run_finder=False, qc_cfg={**QCFG, "still_writing_s": 3600})
    assert rep.morning == [] and len(rep.morning_still_writing) == 1 and rep.morning_gate == "unchecked"
    assert rep.still_writing == []


def test_a_control_movie_still_being_written_holds_back_even_when_the_board_files_are_old(tmp_path, monkeypatch):
    import os
    import time
    monkeypatch.setattr(video_io, "open_video", lambda p: pytest.fail("opened"))
    for n in (f"{S2}_daq.h5", f"{S2}_2_daq.h5"):
        _touch(tmp_path / CTRL / n)
        old = time.time() - 7200
        os.utime(tmp_path / CTRL / n, (old, old))
    _touch(tmp_path / CTRL / f"{S2}_2.avi")
    with pytest.warns(UserWarning, match="no complete DAQ pairs"):
        rep = qc.run_qc(tmp_path, run_finder=False, qc_cfg={**QCFG, "still_writing_s": 3600})
    assert rep.morning == [] and len(rep.morning_still_writing) == 1


def test_the_reader_refuses_a_backend_other_than_ffmpeg(tmp_path, monkeypatch):
    class Cap:
        def __init__(self, *a, **k):
            pass

        def isOpened(self):
            return True

        def getBackendName(self):
            return "AVFOUNDATION"

        def release(self):
            pass
    monkeypatch.setattr(video_io.cv2, "VideoCapture", Cap)
    with pytest.raises(video_io.VideoReadError, match="AVFOUNDATION backend, not FFMPEG"):
        video_io.open_video(tmp_path / "x.avi")


def test_the_reader_raises_when_a_grabbed_frame_cannot_be_retrieved(tmp_path, monkeypatch):
    class Cap:
        def __init__(self, *a, **k):
            pass

        def isOpened(self):
            return True

        def getBackendName(self):
            return "FFMPEG"

        def get(self, prop):
            return 0.0

        def grab(self):
            return True

        def retrieve(self):
            return False, None

        def release(self):
            pass
    monkeypatch.setattr(video_io.cv2, "VideoCapture", Cap)
    with video_io.open_video(tmp_path / "x.avi") as v, pytest.raises(video_io.VideoReadError, match="frame 0"):
        next(iter(v))


def test_the_morning_section_renders_with_its_own_verdict(tmp_path):
    rep = _control_run(tmp_path, cfg=SET)
    html = render_html(rep)
    assert "Morning camera check" in html and "Fly recordings" in html
    assert explain.morning_headline(rep) in html.replace("&quot;", '"')
    assert explain.headline(rep) == explain.NO_FLY_TEXT
    assert "movie decoder OpenCV" in html and "What to do about the cameras" in html


# --------------------------------------------------------------------------------------- config
@pytest.mark.parametrize("key", NEW_KEYS)
def test_every_new_camera_key_is_read_and_a_missing_one_stops_the_run(tmp_path, key):
    cfg = {k: v for k, v in QCFG.items() if k != key}
    with pytest.raises(KeyError, match=key):
        qc.run_qc(tmp_path, run_finder=False, qc_cfg=cfg)


def test_every_new_camera_key_is_in_the_shipped_config_and_graded_limits_ship_null():
    shipped = qc.load_qc_config()
    assert all(k in shipped for k in NEW_KEYS)
    for k in ("camera_frames_vs_timestamps_tolerance", "camera_dark_mean_below",
              "camera_saturated_share_above", "camera_focus_laplacian_below", "camera_focus_tenengrad_below"):
        assert shipped[k] is None, k


@pytest.mark.parametrize("key,bad", [("camera_sample_frames", 1), ("camera_dark_mean_below", -1),
                                     ("camera_files", {"1": "x.avi", "2": "{session}_2.avi"}),
                                     ("camera_frames_vs_timestamps_tolerance", 1.5)])
def test_a_bad_camera_setting_is_refused(key, bad):
    with pytest.raises(ValueError, match=key):
        camera_settings({**QCFG, key: bad})


# --------------------------------------------------------------------------------------- selftest
def test_the_selftest_fails_when_the_movie_cannot_be_decoded(monkeypatch, capsys, tmp_path):
    sys.path.insert(0, str(_REPO / "packaging" / "qc_app"))
    try:
        import qc_app_entry
    finally:
        sys.path.pop(0)
    assert qc_app_entry._selftest_video(str(tmp_path)) is None

    def broken(p):
        raise video_io.VideoReadError("no FFmpeg")
    monkeypatch.setattr(video_io, "open_video", broken)
    assert "could not be decoded" in qc_app_entry._selftest_video(str(tmp_path))
    assert qc_app_entry.selftest(None) == 1


# ================================================================================ fix batch tests
def _fake_open(frames_and_mono, header_frames=0, fail_after=None):
    """A stand-in for `video_io.open_video` that yields given (grey, mono) frames, optionally raising
    VideoReadError after `fail_after` frames."""
    class Stream:
        def __init__(self, path):
            self.header = video_io.VideoHeader("FAKE", 4, 4, 30.0, header_frames)
            self.i = 0

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def __iter__(self):
            while self.i < len(frames_and_mono):
                if fail_after is not None and self.i == fail_after:
                    raise video_io.VideoReadError(f"frame {self.i} could not be decoded")
                self.i += 1
                yield frames_and_mono[self.i - 1]

        def count(self, progress=None, every=1000):
            rest = len(frames_and_mono) - self.i
            self.i = len(frames_and_mono)
            return rest
    return Stream


def _cfg(**kw):
    return camera_settings({**SET, **kw})


def _run_camera(tmp_path, frames, monkeypatch=None, cfg=None, ts_rows=None, fail_after=None, mono=True):
    cfg = cfg or camera_settings(SET)
    _touch(tmp_path / f"{S2}.avi")
    ts = None
    if ts_rows is not None:
        ts = tmp_path / f"{S2}_timestamps.h5"
        _write_ts(ts, ts_rows)
    monkeypatch.setattr(video_io, "open_video", _fake_open([(f, mono) for f in frames], fail_after=fail_after))
    return {c.name: c for c in morning.check_camera(tmp_path, S2, "1", cfg, ts).checks}


# --- D1: morning-only runs
def test_a_morning_only_run_with_untested_cameras_reads_grey_and_exits_0(tmp_path, monkeypatch, capsys):
    rep = _control_run(tmp_path)
    assert rep.morning_only and rep.gate == "fail" and rep.morning_gate == "unchecked"
    html = render_html(rep)
    assert "NO FLY RECORDINGS" in html and explain.NO_FLY_TEXT in html and "PROBLEM" not in html
    monkeypatch.setattr(qc_cli, "run_qc", lambda *a, **k: rep)
    assert qc_cli.main([str(tmp_path), "--out", str(tmp_path / "o")]) == 0
    out = capsys.readouterr().out
    assert "Fly recordings: none" in out and "Gate: FAIL" not in out
    assert json.loads((tmp_path / "o" / "report.json").read_text())["gate"] == "fail"


def test_a_morning_only_run_with_a_camera_problem_exits_1(tmp_path, monkeypatch):
    for n in (f"{S2}_daq.h5", f"{S2}_2_daq.h5"):
        _touch(tmp_path / CTRL / n)                         # no movies: camera_file fails
    with pytest.warns(UserWarning, match="no complete DAQ pairs"):
        rep = qc.run_qc(tmp_path, run_finder=False, qc_cfg=QCFG)
    assert rep.morning_only and rep.morning_gate == "fail"
    monkeypatch.setattr(qc_cli, "run_qc", lambda *a, **k: rep)
    assert qc_cli.main([str(tmp_path), "--out", str(tmp_path / "o")]) == 1


@pytest.mark.filterwarnings("ignore:1 session\\(s\\) have only one board file")
def test_a_run_with_a_lone_fly_board_file_is_not_morning_only(tmp_path, monkeypatch):
    _touch(tmp_path / "flies" / f"{S2}_daq.h5")
    rep = _control_run(tmp_path)
    assert rep.unpaired_sessions and not rep.morning_only and rep.gate == "warn"
    monkeypatch.setattr(qc_cli, "run_qc", lambda *a, **k: rep)
    assert qc_cli.main([str(tmp_path), "--out", str(tmp_path / "o")]) == 0
    assert "NO FLY RECORDINGS" not in render_html(rep)


def test_the_selftest_on_a_folder_still_needs_fly_recordings(tmp_path):
    sys.path.insert(0, str(_REPO / "packaging" / "qc_app"))
    try:
        import qc_app_entry
    finally:
        sys.path.pop(0)
    for n in (f"{S2}_daq.h5", f"{S2}_2_daq.h5"):
        _touch(tmp_path / CTRL / n)
    with pytest.warns(UserWarning):
        assert qc_app_entry.selftest(str(tmp_path)) == 1


# --- D2: sensor noise from neighbouring frames
def test_noise_from_a_pair_is_hand_checkable():
    # B = A + d with d a +2/-2 checkerboard: mean(d) 0, so no rescale; d**2 / 2 = 2 everywhere.
    a = np.full((6, 6), 100, dtype=np.uint8)
    d = np.where(np.indices((6, 6)).sum(axis=0) % 2 == 0, 2, -2)
    b = (a.astype(int) + d).astype(np.uint8)
    var = noise_from_pairs([(a, b)])
    assert np.allclose(var, 2.0)


def test_corrected_sharpness_holds_under_gain_jitter_and_slow_drift(tmp_path):
    rng = np.random.default_rng(4)
    base = _frames(_scene(), n=40, noise=3.0, seed=2)
    # The same scene and noise, each frame times 1 + 2-5% jitter, plus a 10% drift over the movie.
    jit = 1 + rng.uniform(0.02, 0.05, 40) * rng.choice([-1, 1], 40) + np.linspace(0, 0.1, 40)
    moved = [np.clip(np.rint(f.astype(float) * g), 0, 255).astype(np.uint8) for f, g in zip(base, jit, strict=True)]
    a = _check(tmp_path / "a", base)["camera_focus"].data["measures"]
    b = _check(tmp_path / "b", moved)["camera_focus"].data["measures"]
    assert b["laplacian"] == pytest.approx(a["laplacian"], rel=0.05)
    assert b["noise_median_std_spread"] == pytest.approx(a["noise_median_std_spread"], rel=0.10)


def test_a_sample_without_a_next_frame_is_said_and_not_used_for_noise(monkeypatch, tmp_path):
    frames = _frames(_scene(8, 10), n=3)
    acc = CameraAccumulator([0, 2], 0, 4)
    for f in frames:
        acc.add(f, True)
    out = acc.result(0.1, 250)
    assert out["sampled_positions"] == [0, 2] and out["samples_without_next_frame"] == 1 and out["noise_pairs"] == 1


# --- D4: read only the first part of the movie
def test_reading_stops_at_the_window_and_compares_rows_inside_it(tmp_path):
    # rows every 9.524304 ms; start-up 1 s, read 2 s: the first row at or after 3 s is ceil(3/0.009524304)
    # = 315, so 315 frames are read of a 400-frame movie and 315 rows are compared: difference 0.
    cfg = {**SET, "video_startup_s": 1.0, "camera_read_s": 2.0, "camera_count_whole_movie": False}
    c = _check(tmp_path, _frames(_scene(6, 8), n=400, noise=1.0), cfg=cfg, ts_rows=2000)["camera_file"]
    assert c.data["decoded_frames_in_window"] == 315 and c.data["timestamp_rows_in_window"] == 315
    assert c.data["frames_in_movie"] is None and c.data["frame_count_compared_on"] == "read window"
    assert "covers the window" in c.detail
    assert c.data["frames_minus_rows"] == 0 and c.status == "pass"


def test_without_timestamps_the_movie_is_opened_once_and_read_up_to_the_frame_cap(tmp_path, monkeypatch):
    opened = []
    real = video_io.open_video
    monkeypatch.setattr(video_io, "open_video", lambda p: opened.append(p) or real(p))
    cfg = {**SET, "camera_read_frames_without_timestamps": 50}
    c = _check(tmp_path, _frames(_scene(6, 8), n=80), cfg=cfg)["camera_file"]
    assert len(opened) == 1 and c.data["decoded_frames_in_window"] == 50 and c.data["startup_included"] is True
    assert c.data["sampled_positions"][-1] <= 48 and len(c.data["sampled_positions"]) <= 16


# --- bugs 1, 2: reserved folder never in the report
def test_an_unreadable_timestamp_file_on_machine_1_leaks_no_path(tmp_path):
    d = tmp_path / "genotype_xyz" / CTRL
    for n in (f"{S1}_daq.h5", f"{S1}_2_daq.h5"):
        _touch(d / n)
    write_synthetic_avi(d / f"{S1}.avi", _frames(_scene(20, 34), n=12))
    (d / f"{S1}_timestamps.h5").write_bytes(b"not an hdf5 file at all")
    with pytest.warns(UserWarning, match="no complete DAQ pairs"):
        rep = qc.run_qc(tmp_path, run_finder=False, qc_cfg=QCFG)
    write_json_report(rep, tmp_path / "r.json")
    for text in ((tmp_path / "r.json").read_text(), render_html(rep)):
        assert "genotype_xyz" not in text and str(d) not in text


def test_a_root_inside_a_machine_1_control_folder_is_not_shown(tmp_path):
    rep = _control_run(tmp_path, session=S1, root=tmp_path / CTRL)
    assert rep.root == "<recording folder>"
    write_json_report(rep, tmp_path / "r.json")
    folder = str(tmp_path / CTRL)
    assert folder not in (tmp_path / "r.json").read_text() and folder not in render_html(rep)
    # Any machine reserved: a root inside a control folder is hidden whichever machine the recording is from.
    other = _control_run(tmp_path / "b", session=S2, root=tmp_path / "b" / CTRL)
    assert other.root == "<recording folder>"
    free = _control_run(tmp_path / "c", session=S1, root=tmp_path / "c" / CTRL,
                        cfg={**QCFG, "hardware_only_reserved": False})
    assert free.root == str(tmp_path / "c" / CTRL)


def test_scrubbing_walks_nested_strings():
    folder = Path("/x/genotype_abc/empty_rec")
    c = qc.CheckResult("video_frames", "warn", f"bad {folder}",
                       {"cameras": {"1": {"note": f"at {folder}/f.h5"}}, "list": [f"{folder}", 3]})
    out = qc._scrub_check(c, folder)
    assert "genotype_abc" not in json.dumps(out.data) + out.detail and out.data["list"][1] == 3


# --- bugs 3, 4: blank and frozen
def test_identical_frames_with_content_are_frozen_and_flat_ones_blank(tmp_path, monkeypatch):
    still = _frames(_scene(8, 10), n=1)[0]
    c = _run_camera(tmp_path / "a", [still] * 10, monkeypatch)["camera_file"]
    assert "exact_copies" in c.data["reasons"] and "blank" not in c.data["reasons"]
    flat = np.full((8, 10), 90, dtype=np.uint8)
    c = _run_camera(tmp_path / "b", [flat] * 10, monkeypatch)["camera_file"]
    assert "blank" in c.data["reasons"] and "exact_copies" not in c.data["reasons"]


def test_a_frozen_movie_shorter_than_its_timestamp_rows_fails(tmp_path):
    still = _frames(_scene(6, 8), n=1)[0]
    c = _check(tmp_path, [still] * 300, cfg=QCFG, ts_rows=1200)["camera_file"]
    assert c.status == "fail" and "exact_copies" in c.data["reasons"]
    assert c.data["positions_from"] == "fallback" and "spread over the 300 decoded frames" in c.data["read_window"]


def test_one_decoded_frame_is_not_called_frozen(tmp_path, monkeypatch):
    c = _run_camera(tmp_path, [_frames(_scene(8, 10), n=1)[0]], monkeypatch)["camera_file"]
    assert c.status == "unchecked" and c.data["samples_identical"] is None


# --- bug 5: saturation below 255
def test_clipping_decoded_below_255_is_caught(tmp_path, monkeypatch):
    f = np.full((10, 10), 120, dtype=np.uint8)
    f[:1] = 252                                     # 10% of the pixels at 252, none at 255
    frames = [f.copy() for _ in range(6)]
    for k, g in enumerate(frames):
        g[5, k] = 121                               # not frozen
    c = _run_camera(tmp_path, frames, monkeypatch)["camera_light"]
    assert c.status == "fail" and c.data["breached"] == ["saturated"]
    assert c.data["measures"]["share_at_255"] == 0.0


# --- bug 6 and boundaries: judged unrounded, strictly beyond the limit
def _dark_frames():
    # 60 pixels at 20 and 40 at 19 in a 10 x 10 frame: mean 19.6 exactly; one pixel varies per frame.
    out = []
    for k in range(6):
        f = np.full((10, 10), 20, dtype=np.uint8)
        f[6:] = 19
        f[0, k], f[6, k] = 19, 20                   # swap one pair: the mean stays 19.6
        out.append(f)
    return out


def test_limits_are_judged_on_unrounded_values(tmp_path, monkeypatch):
    cfg = _cfg(camera_report_decimals=0, camera_dark_mean_below=19.8)
    c = _run_camera(tmp_path, _dark_frames(), monkeypatch, cfg=cfg)["camera_light"]
    assert c.data["measures"]["darkest_sampled_frame_mean"] == 20.0     # rounded in the data
    assert c.status == "fail"                                          # 19.6 < 19.8 unrounded


@pytest.mark.parametrize("limit,status", [(19.6, "pass"), (float(np.nextafter(19.6, 100)), "fail")])
def test_the_dark_limit_boundary(tmp_path, monkeypatch, limit, status):
    c = _run_camera(tmp_path, _dark_frames(), monkeypatch, cfg=_cfg(camera_dark_mean_below=limit))["camera_light"]
    assert c.status == status


@pytest.mark.parametrize("limit,status", [(0.1, "pass"), (float(np.nextafter(0.1, 0)), "fail")])
def test_the_saturation_limit_boundary(tmp_path, monkeypatch, limit, status):
    f = np.full((10, 10), 120, dtype=np.uint8)
    f[:1] = 250                                     # exactly 10% at the saturated grey
    frames = [f.copy() for _ in range(6)]
    for k, g in enumerate(frames):
        g[5, k] = 121
    c = _run_camera(tmp_path, frames, monkeypatch, cfg=_cfg(camera_saturated_share_above=limit))["camera_light"]
    assert c.status == status


@pytest.mark.parametrize("which", ["laplacian", "tenengrad"])
def test_the_focus_limit_boundaries(tmp_path, monkeypatch, which):
    frames = _frames(_scene(), n=12)
    m = _run_camera(tmp_path, frames, monkeypatch)["camera_focus"].data["measures"]
    other = "tenengrad" if which == "laplacian" else "laplacian"
    acc = CameraAccumulator(None, 0, 16)
    for f in frames:
        acc.add(f, True)
    exact = acc.result(0.1, 250)[which]
    assert m[which] == pytest.approx(exact)
    at = _cfg(**{f"camera_focus_{which}_below": exact, f"camera_focus_{other}_below": 0.0})
    above = _cfg(**{f"camera_focus_{which}_below": float(np.nextafter(exact, 10)),
                    f"camera_focus_{other}_below": 0.0})
    assert _run_camera(tmp_path, frames, monkeypatch, cfg=at)["camera_focus"].status == "pass"
    assert _run_camera(tmp_path, frames, monkeypatch, cfg=above)["camera_focus"].status == "fail"


def test_a_breach_fails_when_the_other_limit_of_the_check_is_null(tmp_path, monkeypatch):
    cfg = _cfg(camera_dark_mean_below=50.0, camera_saturated_share_above=None)
    c = _run_camera(tmp_path, _dark_frames(), monkeypatch, cfg=cfg)["camera_light"]
    assert c.status == "fail" and c.data["not_judged"] == ["saturated"]


# --- bug 7: start-up never claimed excluded when it was not
def test_a_timestamp_file_shorter_than_start_up_says_start_up_is_included(tmp_path):
    c = _check(tmp_path, _frames(_scene(6, 8), n=100), cfg=QCFG, ts_rows=100)["camera_file"]
    assert c.data["startup_included"] is True and "start-up frames are included" in c.data["read_window"]


def test_a_movie_that_ends_inside_start_up_has_no_flicker(tmp_path):
    c = _check(tmp_path, _frames(_scene(6, 8), n=200), cfg=QCFG, ts_rows=1000)["camera_light"]
    m = c.data["measures"]
    assert m["frame_mean_cv"] is None and m["drift_grey"] is None and "start-up" in m["flicker_note"]


def test_flicker_skips_the_start_up_frames():
    acc = CameraAccumulator([3, 6], 3, 4)
    for k in range(10):
        acc.add(np.full((4, 4), 0 if k < 3 else 100, dtype=np.uint8), True)
    out = acc.result(0.1, 250)
    assert out["frame_mean_cv"] == 0.0 and out["drift_grey"] == 0.0 and out["frames_for_flicker"] == 7


def test_the_start_up_row_is_the_first_row_at_or_after_the_time():
    cam = np.arange(1000, dtype=np.float64) * 10_000_000         # 10 ms rows: 5.0 s is row 500 exactly
    assert row_at(cam, 5.0) == 500


def test_a_timestamp_file_with_a_non_finite_clock_falls_back_to_the_frame_cap(tmp_path):
    import h5py
    ts = tmp_path / f"{S2}_timestamps.h5"
    cam = 2.2e15 + np.arange(30, dtype=np.float64) * _FRAME_NS
    cam[4] = np.nan
    with h5py.File(ts, "w") as f:
        f["timeStamps"] = np.column_stack([cam / 1e9, cam])
    write_synthetic_avi(tmp_path / f"{S2}.avi", _frames(_scene(6, 8), n=30))
    c = morning.check_camera(tmp_path, S2, "1", camera_settings(SET), ts).checks[0]
    assert c.data["frames_minus_rows"] is None and "timestamp file unusable (ValueError)" in c.data["read_window"]


# --- bug 8: partial measures kept
def test_a_read_that_fails_partway_keeps_its_measures_and_fails(tmp_path, monkeypatch):
    c = _run_camera(tmp_path, _frames(_scene(8, 10), n=10), monkeypatch, fail_after=5)
    f = c["camera_file"]
    assert f.status == "fail" and "read_failed" in f.data["reasons"] and f.data["decoded_frames_in_window"] == 5
    assert f.data["measures"]["mean_grey"] > 0
    assert c["camera_light"].status == "unchecked" and c["camera_light"].data["measures"]["mean_grey"] > 0


# --- bug 9: camera ids
def test_renamed_camera_keys_are_refused():
    with pytest.raises(ValueError, match="exactly the cameras"):
        camera_settings({**QCFG, "camera_files": {"left": "{session}.avi", "right": "{session}_2.avi"},
                         "camera_chambers": {"left": "l", "right": "r"}})


# --- bug 10: probe and orphan movies
def test_a_control_timestamp_file_still_being_written_holds_the_recording_back(tmp_path, monkeypatch):
    import os
    import time
    monkeypatch.setattr(video_io, "open_video", lambda p: pytest.fail("opened"))
    old = time.time() - 7200
    for n in (f"{S2}_daq.h5", f"{S2}_2_daq.h5", f"{S2}.avi", f"{S2}_2.avi"):
        _touch(tmp_path / CTRL / n)
        os.utime(tmp_path / CTRL / n, (old, old))
    _touch(tmp_path / CTRL / f"{S2}_timestamps.h5")
    with pytest.warns(UserWarning, match="no complete DAQ pairs"):
        rep = qc.run_qc(tmp_path, run_finder=False, qc_cfg={**QCFG, "still_writing_s": 3600})
    assert rep.morning == [] and len(rep.morning_still_writing) == 1


def test_a_control_movie_with_no_board_file_is_listed_not_dropped(tmp_path, capsys, monkeypatch):
    rep = _control_run(tmp_path)
    write_synthetic_avi(tmp_path / CTRL / "computer_2_localhost-20270105_090000_2.avi", _frames(_scene(8, 10), n=3))
    with pytest.warns(UserWarning, match="no complete DAQ pairs"):
        rep = qc.run_qc(tmp_path, run_finder=False, qc_cfg=QCFG)
    assert rep.morning_not_checked == [(f"{CTRL}/computer_2_localhost-20270105_090000_2.avi "
                                       "(no board file of this session beside it)")]
    assert rep.morning_gate == "warn" and "not checked" in render_html(rep)


def test_an_orphan_machine_1_movie_is_listed_without_its_folder(tmp_path):
    write_synthetic_avi(tmp_path / "g_secret" / CTRL / f"{S1}_2.avi", _frames(_scene(8, 10), n=3))
    with pytest.warns(UserWarning):
        rep = qc.run_qc(tmp_path, run_finder=False, qc_cfg=QCFG)
    assert rep.morning_not_checked == [f"{S1}_2.avi (no board file of this session beside it)"]


# --- bug 11: bounds
@pytest.mark.parametrize("key,bad", [
    ("camera_saturated_share_above", 1.5), ("camera_saturated_share_above", -0.1),
    ("camera_dark_mean_below", 256), ("camera_saturated_grey", 256), ("camera_saturated_grey", -1),
    ("camera_saturated_grey", 250.5), ("camera_read_s", 0), ("camera_read_s", -3),
    ("camera_read_frames_without_timestamps", 1), ("camera_drift_edge_share", 0.6), ("camera_report_decimals", 13)])
def test_out_of_range_camera_settings_are_refused(key, bad):
    with pytest.raises(ValueError, match=key):
        camera_settings({**QCFG, key: bad})


# --- measures: one rule each
def test_the_darkest_and_most_saturated_frames_are_taken_not_the_average(tmp_path, monkeypatch):
    normal = [np.full((10, 10), 120 + k, dtype=np.uint8) for k in range(5)]
    dark = np.full((10, 10), 10, dtype=np.uint8)
    clipped = np.full((10, 10), 120, dtype=np.uint8)
    clipped[:5] = 255
    m = _run_camera(tmp_path, [*normal, dark, clipped], monkeypatch,
                    cfg=_cfg(camera_dark_mean_below=50.0, camera_saturated_share_above=0.3))["camera_light"]
    meas = m.data["measures"]
    assert meas["darkest_sampled_frame_mean"] == 10.0 and meas["most_saturated_sampled_frame_share"] == 0.5
    assert meas["mean_grey"] > 50 and m.data["breached"] == ["dark", "saturated"]


def test_identical_consecutive_frames_are_counted():
    a, b = np.zeros((4, 4), np.uint8), np.ones((4, 4), np.uint8)
    acc = CameraAccumulator(None, 0, 4)
    for f in (a, a, b):
        acc.add(f, True)
    out = acc.result(0.1, 250)
    assert out["identical_consecutive"] == 1 and out["identical_consecutive_share"] == 0.5


def test_mono_is_false_for_a_colour_frame_and_checks_all_three_planes(tmp_path, monkeypatch):
    f = np.zeros((2, 2, 3), dtype=np.uint8)
    f[:, :, 2] = 9                                  # B == G, R differs
    assert video_io.grey_from_bgr(f)[1] is False
    c = _run_camera(tmp_path, _frames(_scene(8, 10), n=4), monkeypatch, mono=False)["camera_file"]
    assert c.data["mono"] is False


def test_quadrants_percentiles_and_the_255_bin():
    f = np.zeros((4, 4), dtype=np.uint8)
    f[:2, :2], f[:2, 2:], f[2:, :2], f[2:, 2:] = 10, 20, 30, 254
    f[3, 3] = 255
    g = f.copy()
    g[0, 0] = 11
    acc = CameraAccumulator([0, 1], 0, 4)
    acc.add(f, True)
    acc.add(g, True)
    out = acc.result(0.1, 250)
    q = out["quadrant_mean_grey"]
    assert (q["upper_left"], q["upper_right"], q["lower_left"]) == (10.125, 20.0, 30.0)
    assert q["lower_right"] == pytest.approx((254 * 3 + 255) / 4)
    assert out["share_at_255"] == 2 / 32 and out["share_at_or_above_saturated_grey"] == 8 / 32
    # Half the pixels at 10, half at 20: the 50th percentile is the lower level (cumulative reaches 50%).
    hist = np.zeros(256, dtype=np.int64)
    hist[10], hist[20] = 5, 5
    assert percentile_from_hist(hist, 50) == 10 and percentile_from_hist(hist, 51) == 20


# --- crash paths and reader
def test_a_camera_check_that_crashes_fails_and_does_not_pass(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(morning, "check_camera", boom)
    rep = _control_run(tmp_path)
    assert all(cam.checks[0].status == "fail" and "could not run" in explain.advice(cam.checks[0])
               for cam in rep.morning[0].cameras)
    assert rep.morning_gate == "fail"


def test_the_retrieve_flag_is_honoured_even_when_a_frame_comes_back(tmp_path, monkeypatch):
    class Cap:
        def __init__(self, *a, **k):
            pass

        def isOpened(self):
            return True

        def getBackendName(self):
            return "FFMPEG"

        def get(self, prop):
            return 0.0

        def grab(self):
            return True

        def retrieve(self):
            return False, np.zeros((2, 2, 3), np.uint8)

        def release(self):
            pass
    monkeypatch.setattr(video_io.cv2, "VideoCapture", Cap)
    with video_io.open_video(tmp_path / "x.avi") as v, pytest.raises(video_io.VideoReadError):
        next(iter(v))


# --- routing details
def test_a_control_folder_two_levels_above_the_session_counts(tmp_path):
    for n in (f"{S2}_daq.h5", f"{S2}_2_daq.h5"):
        _touch(tmp_path / CTRL / "day1" / "pc2" / n)
    _, _, _, items = qc._discover_pairs(tmp_path)
    assert [m.session for m in items] == [S2]


def test_a_relative_root_finds_the_control_folder(tmp_path, monkeypatch):
    for n in (f"{S2}_daq.h5", f"{S2}_2_daq.h5"):
        _touch(tmp_path / "data" / CTRL / n)
    monkeypatch.chdir(tmp_path / "data" / CTRL)
    pairs, _, _, items = qc._discover_pairs(Path("."))
    assert pairs == [] and [m.session for m in items] == [S2]


def test_the_selftest_needs_every_pixel_not_only_the_mean(tmp_path, monkeypatch):
    sys.path.insert(0, str(_REPO / "packaging" / "qc_app"))
    try:
        import qc_app_entry
    finally:
        sys.path.pop(0)
    real = video_io.open_video

    class Swapped:
        def __init__(self, p):
            self._s = real(p)
            self.header = self._s.header

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self._s.close()

        def __iter__(self):
            for g, mono in self._s:
                g = g.copy()
                g[0, 0], g[-1, -1] = g[-1, -1], g[0, 0]     # same mean, other pixels
                yield g, mono
    monkeypatch.setattr(video_io, "open_video", Swapped)
    assert "other pixels" in qc_app_entry._selftest_video(str(tmp_path))


# --- real codec fixture
_H264 = _REPO / "tests" / "fixtures" / "h264_x264_tag.avi"


def _entry():
    """The packaged app's entry module, which holds the fixture's pinned sha256 (one place only)."""
    sys.path.insert(0, str(_REPO / "packaging" / "qc_app"))
    try:
        import qc_app_entry
    finally:
        sys.path.pop(0)
    return qc_app_entry


_H264_SHA256 = _entry().H264_SHA256


def test_the_h264_fixture_decodes_in_colour_with_the_right_count():
    import hashlib
    raw = _H264.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == _H264_SHA256 and b"x264" in raw
    sys.path.insert(0, str(_REPO / "scripts"))
    try:
        import make_h264_fixture
    finally:
        sys.path.pop(0)
    want = [video_io.grey_from_bgr(f[:, :, ::-1].copy())[0] for f in make_h264_fixture.frames()]
    with video_io.open_video(_H264) as v:
        got = list(v)
    assert len(got) == 12 and not any(mono for _, mono in got)
    assert abs(float(np.mean([g for g, _ in got])) - float(np.mean(want))) < 2.0


# ================================================================================ fix batch 2 tests
# --- E1: the whole movie is counted
def test_the_whole_movie_is_counted_and_compared_with_all_rows(tmp_path):
    # Window: start-up 1 s + read 2 s = 315 frames measured; the other 85 of the 400-frame movie are only
    # counted. 400 frames against 2000 rows: minus 1600, beyond a tolerance of 0.
    cfg = {**SET, "video_startup_s": 1.0, "camera_read_s": 2.0}
    c = _check(tmp_path, _frames(_scene(6, 8), n=400, noise=1.0), cfg=cfg, ts_rows=2000)["camera_file"]
    assert c.data["decoded_frames_in_window"] == 315 and c.data["frames_in_movie"] == 400
    assert c.data["timestamp_rows"] == 2000 and c.data["frames_minus_rows"] == -1600
    assert c.data["frame_count_compared_on"] == "whole movie" and "frame_count_mismatch" in c.data["reasons"]


def test_a_complete_movie_passes_the_whole_movie_count(tmp_path):
    cfg = {**SET, "video_startup_s": 1.0, "camera_read_s": 2.0}
    c = _check(tmp_path, _frames(_scene(6, 8), n=700, noise=1.0), cfg=cfg, ts_rows=700)["camera_file"]
    assert c.data["frames_in_movie"] == 700 and c.data["frames_minus_rows"] == 0 and c.status == "pass"


def test_the_rest_of_the_movie_is_only_grabbed_not_measured(tmp_path, monkeypatch):
    counted = []
    real = video_io.VideoStream.count
    monkeypatch.setattr(video_io.VideoStream, "count", lambda self, *a: counted.append(1) or real(self, *a))
    cfg = {**SET, "video_startup_s": 1.0, "camera_read_s": 2.0}
    c = _check(tmp_path, _frames(_scene(6, 8), n=400, noise=1.0), cfg=cfg, ts_rows=2000)
    assert counted == [1] and c["camera_light"].data["measures"]["frames_for_flicker"] == 315 - 105


def test_nothing_is_counted_without_timestamps_or_with_the_switch_off(tmp_path, monkeypatch):
    monkeypatch.setattr(video_io.VideoStream, "count", lambda self, *a: pytest.fail("counted"))
    assert _check(tmp_path / "a", _frames(_scene(6, 8), n=40))["camera_file"].data["frames_in_movie"] is None
    off = {**SET, "camera_count_whole_movie": False}
    assert _check(tmp_path / "b", _frames(_scene(6, 8), n=40), cfg=off, ts_rows=40)[
        "camera_file"].data["frames_in_movie"] is None


def test_the_count_switch_must_be_true_or_false():
    with pytest.raises(TypeError, match="camera_count_whole_movie"):
        camera_settings({**QCFG, "camera_count_whole_movie": "yes"})


# --- E2: both noise estimates, the spread one used for the correction
def test_both_noise_estimates_are_written_and_the_spread_one_corrects_sharpness(tmp_path, monkeypatch):
    # Each sampled frame has an exact copy as its next frame (as an H.264 P-frame can): the pair estimate
    # reads 0, the spread of the samples holds the noise.
    noisy = _frames(_scene(), n=16, noise=3.0)
    seq = [f for f in noisy for _ in range(2)]
    acc = CameraAccumulator(list(range(0, 32, 2)), 0, 16)
    for f in seq:
        acc.add(f, True)
    m = acc.result(0.1, 250)
    assert m["noise_var_pairs"] == 0.0 and m["noise_var_spread"] > 5
    k, mu = 16, m["mean_grey"]
    want = m["laplacian_raw"] - 20 * m["noise_var_spread"] / k / mu**2
    assert m["laplacian"] == pytest.approx(want, abs=1e-6)


def test_the_spread_estimate_holds_under_gain_jitter_and_flicker():
    rng = np.random.default_rng(9)
    base = _frames(_scene(), n=16, noise=3.0, seed=5)
    g = 1 + 0.05 * np.sin(np.arange(16) * 2.1) + rng.uniform(-0.03, 0.03, 16)
    moved = [np.clip(np.rint(f.astype(float) * x), 0, 255).astype(np.uint8) for f, x in zip(base, g, strict=True)]
    a, b = noise_from_spread(base), noise_from_spread(moved)
    assert float(b[1:-1, 1:-1].mean()) == pytest.approx(float(a[1:-1, 1:-1].mean()), rel=0.10)
    plain = np.stack([f.astype(float) for f in moved]).var(axis=0, ddof=1)
    assert float(plain.mean()) > 2 * float(a.mean())        # without the scaling the gain would count as noise


# --- E3: repeated frames
def _repeats(changes):
    """101 frames whose content changes only at the given transitions (of 100)."""
    uniques = _frames(_scene(8, 10), n=len(changes) + 1, noise=4.0, seed=3)
    out, u = [uniques[0]], 0
    for t in range(1, 101):
        u += t in changes
        out.append(uniques[u])
    return out


@pytest.mark.parametrize("limit,changes,status", [
    (0.5, {12, 25, 37, 50, 62, 75, 87}, "fail"),     # 93 of 100 transitions repeat: 0.93 > 0.5
    (0.5, set(range(1, 101)), "pass"),               # no repeat
    (None, {12, 25, 37, 50, 62, 75, 87}, "unchecked")])
def test_repeated_frames_against_their_limit(tmp_path, monkeypatch, limit, changes, status):
    cfg = _cfg(camera_repeated_frames_share_above=limit, camera_frames_vs_timestamps_tolerance=0)
    c = _run_camera(tmp_path, _repeats(changes), monkeypatch, cfg=cfg, ts_rows=101)["camera_file"]
    assert c.data["identical_consecutive_share"] == pytest.approx(1 - len(changes) / 100)
    assert c.status == status, c.detail
    if status == "fail":
        assert c.data["reasons"] == ["repeated_frames"] and "streaming live" in explain.advice(c)


# --- bugs 1, 2: blank without bit-identical frames, no sharpness on a covered camera
def _covered(n=10, level=3):
    rng = np.random.default_rng(1)
    out = []
    for _ in range(n):
        f = np.full((20, 20), level, dtype=np.uint8)
        f.flat[rng.choice(400, 2, replace=False)] = level + 1     # 0.5% of pixels one level up
        out.append(f)
    return out


def test_a_covered_camera_with_tiny_noise_is_blank_and_not_measured_for_focus(tmp_path, monkeypatch):
    c = _run_camera(tmp_path, _covered(), monkeypatch)
    assert "blank" in c["camera_file"].data["reasons"] and c["camera_file"].data["samples_identical"] is False
    assert c["camera_focus"].status == "unchecked" and "flat" in c["camera_focus"].detail


def test_a_picture_with_content_in_its_top_one_and_a_half_percent_is_not_blank(tmp_path, monkeypatch):
    frames = []
    for k in range(8):
        f = np.full((20, 20), 50, dtype=np.uint8)
        f.flat[:6] = 200                             # 6 of 400 pixels = 1.5%: p1 = p50 = 50, p99 = 200
        f[10, k] = 51
        frames.append(f)
    c = _run_camera(tmp_path, frames, monkeypatch)["camera_file"]
    assert "blank" not in c.data["reasons"] and c.data["flat_picture"] is False


@pytest.mark.parametrize("mu,measured", [(3.0, False), (60.0, True)])
def test_sharpness_is_not_measured_below_the_mean_grey_floor(tmp_path, monkeypatch, mu, measured):
    frames = _frames(_scene(mu=mu, amp=min(2.0, mu)), n=12, noise=1.0)
    c = _run_camera(tmp_path, frames, monkeypatch, cfg=_cfg(camera_focus_min_mean_grey=5))["camera_focus"]
    assert (c.status != "unchecked") is measured, c.detail
    if not measured:
        assert "darker than mean grey 5" in c.detail


# --- bug 3: root hidden whatever the reserved item is
def test_the_root_is_hidden_when_the_only_reserved_item_is_still_being_written(tmp_path):
    for n in (f"{S1}_daq.h5", f"{S1}_2_daq.h5"):
        _touch(tmp_path / CTRL / n)
    with pytest.warns(UserWarning):
        rep = qc.run_qc(tmp_path / CTRL, run_finder=False, qc_cfg={**QCFG, "still_writing_s": 3600})
    assert rep.morning_still_writing and rep.root == "<recording folder>"


def test_the_root_is_hidden_when_the_only_reserved_item_is_an_orphan_movie(tmp_path):
    write_synthetic_avi(tmp_path / CTRL / f"{S1}_2.avi", _frames(_scene(8, 10), n=3))
    with pytest.warns(UserWarning):
        rep = qc.run_qc(tmp_path / CTRL, run_finder=False, qc_cfg=QCFG)
    assert rep.morning_not_checked and rep.root == "<recording folder>"
    write_json_report(rep, tmp_path / "r.json")
    assert str(tmp_path / CTRL) not in (tmp_path / "r.json").read_text()


# --- bug 4: the app's morning-only page
class _FakeSt:
    """Records every streamlit call the results page makes."""

    def __init__(self, state):
        self.calls = []
        self.session_state = state

    def __getattr__(self, name):
        def call(*a, **k):
            self.calls.append((name, a, k))
            return self
        return call

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _State(dict):
    def __getattr__(self, k):
        return self[k]


def test_the_app_morning_only_page_shows_the_save_notice_and_the_download(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from recording_qc.qc import app
    rep = _control_run(tmp_path)
    fake = _FakeSt(_State(saved_to="/somewhere/qc_report_x"))
    monkeypatch.setattr(app, "st", fake)
    app._render_results(rep)
    names = [c[0] for c in fake.calls]
    assert "download_button" in names and ("success", (("Report saved next to the recordings: "
                                                         "/somewhere/qc_report_x"),), {}) in fake.calls
    assert ("info", (explain.NO_FLY_TEXT,), {}) in fake.calls and "error" not in names
    fake = _FakeSt(_State(save_error="OSError: no space"))
    monkeypatch.setattr(app, "st", fake)
    app._render_results(rep)
    assert any(c[0] == "warning" and "no space" in c[1][0] for c in fake.calls)


# --- bug 5: start-up in the fallback sample is said
def test_a_fallback_sample_with_start_up_frames_says_so(tmp_path):
    c = _check(tmp_path, _frames(_scene(6, 8), n=300), cfg=QCFG, ts_rows=1200)["camera_file"]
    assert c.data["positions_from"] == "fallback" and c.data["startup_included"] is True
    assert "start-up frames included" in c.data["read_window"]


# --- bug 6: morning_only in the JSON
def test_the_json_says_whether_the_run_was_morning_only(tmp_path):
    rep = _control_run(tmp_path)
    write_json_report(rep, tmp_path / "r.json")
    assert json.loads((tmp_path / "r.json").read_text())["morning_only"] is True


def test_a_fly_pair_still_being_written_means_not_morning_only(tmp_path):
    write_synthetic_pair(tmp_path / "flies", name=S2)
    for n in (f"{S2}_daq.h5", f"{S2}_2_daq.h5"):
        _touch(tmp_path / CTRL / n)
    with pytest.warns(UserWarning):
        rep = qc.run_qc(tmp_path, run_finder=False, qc_cfg={**QCFG, "still_writing_s": 3600})
    assert rep.still_writing and rep.recordings == [] and not rep.morning_only


# --- the start-up boundary with exactly one post-start-up row
@pytest.mark.parametrize("read_s,included,first", [(0.005, True, 0), (0.015, True, 0), (0.025, False, 525)])
def test_one_post_start_up_row_in_the_window_includes_start_up(tmp_path, read_s, included, first):
    # Rows every 9.524304 ms: start-up ends at row 525 (5.00026 s). read 0.005 s: the window ends at the
    # first row at or after 5.005 s, row 526 (5.00978 s), one row after start-up. read 0.015 s: row 527
    # (5.01930 s), two rows, but only one sample (525) has its next frame inside. read 0.025 s: row 528
    # (5.02883 s), three rows: samples 525 and 526, start-up excluded.
    cfg = {**QCFG, "camera_read_s": read_s, "camera_count_whole_movie": False}
    c = _check(tmp_path, _frames(_scene(4, 6), n=600, noise=1.0), cfg=cfg, ts_rows=600)["camera_file"]
    assert c.data["startup_included"] is included and c.data["sampled_positions"][0] == first


# --- bug 8: the selftest decodes the rig's codec
def test_the_selftest_decodes_the_h264_movie_and_fails_on_a_wrong_one(monkeypatch):
    sys.path.insert(0, str(_REPO / "packaging" / "qc_app"))
    try:
        import qc_app_entry
    finally:
        sys.path.pop(0)
    assert qc_app_entry._selftest_h264() is None
    monkeypatch.setattr(qc_app_entry, "H264_MEAN", 150.0)
    assert "mean grey" in qc_app_entry._selftest_h264()
    monkeypatch.setattr(qc_app_entry, "H264_SHA256", "0" * 64)
    assert "not the expected file" in qc_app_entry._selftest_h264()


def test_the_spread_estimate_is_hand_checkable():
    # Two frames [10, 12] and [12, 10]: equal means (11), so no scaling; each pixel's sample variance
    # (ddof 1) is (12 - 10)**2 / 2 = 2.
    a = np.array([[10, 12]], dtype=np.uint8)
    b = np.array([[12, 10]], dtype=np.uint8)
    assert np.allclose(noise_from_spread([a, b]), 2.0)


def test_a_bright_flat_picture_is_not_measured_for_focus(tmp_path, monkeypatch):
    c = _run_camera(tmp_path, _covered(level=100), monkeypatch)["camera_focus"]
    assert c.status == "unchecked" and "flat" in c.detail


def test_the_window_text_says_start_up_is_included_with_too_few_post_start_up_rows(tmp_path):
    cfg = {**QCFG, "camera_read_s": 0.015, "camera_count_whole_movie": False}
    c = _check(tmp_path, _frames(_scene(4, 6), n=600, noise=1.0), cfg=cfg, ts_rows=600)["camera_file"]
    assert "fewer than three frames after" in c.data["read_window"]


def test_the_selftest_runs_the_h264_check_and_needs_colour(monkeypatch):
    sys.path.insert(0, str(_REPO / "packaging" / "qc_app"))
    try:
        import qc_app_entry
    finally:
        sys.path.pop(0)
    real = video_io.open_video

    class Grey:
        def __init__(self, p):
            self._s = real(p)
            self.header = self._s.header

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self._s.close()

        def __iter__(self):
            for g, _ in self._s:
                yield g, True
    monkeypatch.setattr(video_io, "open_video", Grey)
    assert "without colour" in qc_app_entry._selftest_h264()
    monkeypatch.setattr(video_io, "open_video", real)
    monkeypatch.setattr(qc_app_entry, "H264_SHA256", "0" * 64)
    assert qc_app_entry.selftest(None) == 1


# ================================================================================ fix batch 3 tests
def test_the_whole_movie_count_reports_progress(tmp_path, monkeypatch):
    # 2500 frames, a window of 10 (no start-up, read 10 rows of 1 s each... set by the timestamp rows):
    # the count grabs 2490 more, so progress is called at 1000 and 2000 grabbed.
    steps = []
    cfg = _cfg(video_startup_s=0.0, camera_read_s=0.09)
    frames = [np.full((4, 4), k % 200, dtype=np.uint8) for k in range(2500)]
    _touch(tmp_path / f"{S2}.avi")
    _write_ts(tmp_path / f"{S2}_timestamps.h5", 2500)
    real_open = _fake_open([(f, True) for f in frames])

    class Counting(real_open):
        def count(self, progress=None, every=1000):
            n = 0
            while self.i < len(frames):
                self.i += 1
                n += 1
                if progress is not None and n % every == 0:
                    progress(n)
            return n
    monkeypatch.setattr(video_io, "open_video", Counting)
    rep = morning.check_camera(tmp_path, S2, "1", cfg, tmp_path / f"{S2}_timestamps.h5", steps.append)
    assert rep.checks[0].data["frames_in_movie"] == 2500
    counting = [s for s in steps if "counting:" in s]
    assert counting == [f"{S2}.avi, counting: {10 + 1000} frames", f"{S2}.avi, counting: {10 + 2000} frames"]


def test_the_reader_count_calls_its_progress_every_n_grabs(tmp_path, monkeypatch):
    class Cap:
        left = 2500

        def __init__(self, *a, **k):
            pass

        def isOpened(self):
            return True

        def getBackendName(self):
            return "FFMPEG"

        def get(self, prop):
            return 0.0

        def grab(self):
            Cap.left -= 1
            return Cap.left >= 0

        def release(self):
            pass
    monkeypatch.setattr(video_io.cv2, "VideoCapture", Cap)
    seen = []
    with video_io.open_video(tmp_path / "x.avi") as v:
        assert v.count(seen.append) == 2500
    assert seen == [1000, 2000]


@pytest.mark.parametrize("frames_fn", ["covered", "dim"])
def test_focus_values_are_null_when_focus_is_not_measured(tmp_path, monkeypatch, frames_fn):
    frames = _covered(level=100) if frames_fn == "covered" else _frames(_scene(mu=3.0, amp=2.0), n=12, noise=1.0)
    c = _run_camera(tmp_path, frames, monkeypatch)["camera_focus"]
    m = c.data["measures"]
    assert c.status == "unchecked"
    assert all(m[k] is None for k in ("laplacian", "tenengrad", "laplacian_raw", "tenengrad_raw",
                                      "laplacian_noise_share", "tenengrad_noise_share"))


def test_a_white_blank_gets_light_advice_and_a_dark_blank_lens_cap_advice(tmp_path, monkeypatch):
    white = _run_camera(tmp_path / "w", _covered(level=252), monkeypatch)["camera_file"]
    dark = _run_camera(tmp_path / "d", _covered(level=3), monkeypatch)["camera_file"]
    assert "blank" in white.data["reasons"] and "blank" in dark.data["reasons"]
    assert "exposure" in explain.advice(white) and "lens cap" not in explain.advice(white)
    assert "lens cap" in explain.advice(dark) and "exposure" not in explain.advice(dark)
    # At exactly the saturated grey (250) the picture counts as white.
    edge = _run_camera(tmp_path / "e", _covered(level=250), monkeypatch)["camera_file"]
    assert "exposure" in explain.advice(edge)


def test_the_camera_file_title_and_unchecked_advice_say_what_is_judged():
    assert "exact copies" in explain.TITLE["camera_file"] and "frozen" not in explain.TITLE["camera_file"]
    text = explain.advice(qc.CheckResult("camera_file", "unchecked", "d"))
    assert "camera_repeated_frames_share_above" in text and "camera_frames_vs_timestamps_tolerance" in text


def test_the_fixture_sha256_has_one_source():
    import hashlib
    assert hashlib.sha256(_H264.read_bytes()).hexdigest() == _entry().H264_SHA256


def test_a_set_repeat_limit_with_a_null_frame_count_tolerance_reads_unchecked(tmp_path, monkeypatch):
    cfg = _cfg(camera_repeated_frames_share_above=0.5, camera_frames_vs_timestamps_tolerance=None)
    c = _run_camera(tmp_path, _repeats(set(range(1, 101))), monkeypatch, cfg=cfg, ts_rows=101)["camera_file"]
    assert c.status == "unchecked" and c.data["reasons"] == []


@pytest.mark.parametrize("floor,measured", [(60.0, True), (float(np.nextafter(60.0, 100)), False)])
def test_the_focus_floor_boundary(tmp_path, monkeypatch, floor, measured):
    # Two flat-free frames with mean grey exactly 60: half the pixels at 50, half at 70, swapped per frame.
    a = np.full((10, 10), 50, dtype=np.uint8)
    a[:, ::2] = 70
    b = np.full((10, 10), 70, dtype=np.uint8)
    b[:, ::2] = 50
    c = _run_camera(tmp_path, [a, b, a, b], monkeypatch, cfg=_cfg(camera_focus_min_mean_grey=floor))["camera_focus"]
    assert c.detail.startswith("sharpness:") is measured, c.detail


@pytest.mark.parametrize("limit,status", [(0.93, "pass"), (float(np.nextafter(0.93, 0)), "fail")])
def test_the_repeated_frames_boundary(tmp_path, monkeypatch, limit, status):
    cfg = _cfg(camera_repeated_frames_share_above=limit, camera_frames_vs_timestamps_tolerance=0)
    c = _run_camera(tmp_path, _repeats({12, 25, 37, 50, 62, 75, 87}), monkeypatch, cfg=cfg, ts_rows=101)["camera_file"]
    assert c.status == status, c.detail


def test_a_fallback_sample_starting_exactly_at_the_first_post_start_up_frame_excludes_start_up(monkeypatch):
    # A fallback sample whose lowest position equals the first post-start-up frame used no start-up frame.
    m = {"positions_source": "fallback", "sampled_positions": [525, 600]}
    plan = {"first": 525, "startup_included": False, "plan": "p"}
    out = morning._startup_note(plan, m, 700)
    assert out["startup_included"] is False
    m["sampled_positions"] = [524, 600]
    assert morning._startup_note(dict(plan), m, 700)["startup_included"] is True


def test_the_h264_selftest_fails_just_beyond_its_mean_tolerance(monkeypatch):
    entry = _entry()
    assert entry._selftest_h264() is None
    from recording_qc.qc import video_io as vio
    with vio.open_video(_H264) as v:
        mean = float(np.mean([g for g, _ in v]))
    monkeypatch.setattr(entry, "H264_MEAN", mean + entry.H264_MEAN_TOLERANCE)        # exactly at: passes
    assert entry._selftest_h264() is None
    monkeypatch.setattr(entry, "H264_MEAN", mean + entry.H264_MEAN_TOLERANCE + 0.01)
    assert "mean grey" in entry._selftest_h264()
