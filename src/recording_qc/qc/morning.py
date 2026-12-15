"""The morning camera check: the cameras of a no-fly control recording, before the day's fly sessions.

A recording in a declared no-fly control folder (`metadata_supplement.yaml: control_folders`) gets this
check instead of the fly checks. It runs the camera timestamp check (`video_frames`) over the whole run
and, for each camera in `qc.yaml: camera_files`, three checks on the first part of its movie:

- `camera_file`: the movie is there (exactly one file with the camera's name), opens, decodes at least
  one frame and keeps one frame size. It fails on a blank picture (one grey level from the 1st to the
  99th percentile of the sampled frames, whether or not the frames are bit-identical), on exact copies
  (every sampled frame an exact copy of the first, or every decoded frame of the one before), and, with
  `camera_repeated_frames_share_above` set, on a share of decoded frames that exactly repeat the one
  before above it (repeated frames). The frame count is compared with the timestamp rows within
  `camera_frames_vs_timestamps_tolerance`: over the whole movie when `camera_count_whole_movie` is on
  (the rest of the movie after the window is counted with `grab` only), otherwise only over the read
  window, which shows whether the movie covers the window. A null limit reports the value, unchecked.
- `camera_light`: the darkest sampled frame's mean grey against `camera_dark_mean_below` (a covered or
  unlit camera) and the largest share of a sampled frame at or above `camera_saturated_grey` against
  `camera_saturated_share_above` (clipped white).
- `camera_focus`: the noise-corrected sharpness of the mean image against `camera_focus_laplacian_below`
  and `camera_focus_tenengrad_below`; not measured on a flat picture or one darker than
  `camera_focus_min_mean_grey`, where the division by the squared mean grey means nothing.

Limits are compared with unrounded values; values are rounded only when written into the data. A limit
of null is not set: the check reads `unchecked` with every measured value, never `pass`.

The read window: with a usable timestamp file, the frames up to `video_startup_s + camera_read_s`
seconds after the camera's first frame (camera clock), and the sample positions are spread over the
frames after start-up, each with the frame after it. Without one, the first
`camera_read_frames_without_timestamps` frames, read once, start-up included, because the movie
header's frame rate is never used. The detail and the data say which.

A reserved machine's morning report keeps its statuses and numbers (its chambers are empty), but not the
recording folder path; every string in its data is scrubbed of that path.

This module imports no video code at import time. `recording_qc.qc.video_io` (and with it cv2) is
imported inside `decoder_provenance`, `check_camera` and `_measure`, which only the morning path calls.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from .camera_measures import (
    CameraAccumulator,
    CameraSettings,
    FrameSizeChanged,
    NoFramesDecoded,
    rounded,
    row_at,
    sample_positions,
)
from .checks import (
    CameraReport,
    CheckResult,
    MorningItem,
    MorningReport,
    Status,
    _guarded,
    _scrub_check,
    _video_frames,
    _video_timestamp_files,
    camera_movie_files,
    hardware_only_reason,
    read_timestamps,
    timestamps_required,
)

CAMERA_CHECKS = ("camera_file", "camera_light", "camera_focus")
_LIGHT_KEYS = ("mean_grey", "p1", "p50", "p99", "share_at_0", "share_at_255", "saturated_grey",
               "share_at_or_above_saturated_grey", "quadrant_mean_grey", "darkest_sampled_frame_mean",
               "most_saturated_sampled_frame_share", "frame_mean_cv", "drift_grey", "frames_for_flicker",
               "flicker_note", "frames_sampled")
_FOCUS_KEYS = ("laplacian", "tenengrad", "laplacian_raw", "tenengrad_raw", "laplacian_noise_share",
               "tenengrad_noise_share", "noise_var_spread", "noise_median_std_spread", "noise_var_pairs",
               "noise_median_std_pairs", "noise_pairs", "samples_without_next_frame", "frames_sampled",
               "mean_grey")


def decoder_provenance() -> dict:
    """The OpenCV version and its FFmpeg libraries, as recorded in the report."""
    from . import video_io
    return video_io.decoder_info()


def _judge(tests: list[tuple[str, float | None, float | None, str]]) -> tuple[Status, list[str], list[str]]:
    """(status, breached, not judged) for (name, value, limit, "below" or "above") tests: `fail` when
    any value is strictly beyond its limit, else `unchecked` when any limit is null or value missing,
    else `pass`."""
    breached, untested = [], []
    for name, value, limit, side in tests:
        if limit is None or value is None:
            untested.append(name)
        elif (side == "below" and value < limit) or (side == "above" and value > limit):
            breached.append(name)
    status: Status = "fail" if breached else "unchecked" if untested else "pass"
    return status, breached, untested


def _plan(ts_path: Path | None, settings: CameraSettings) -> dict:
    """How much of the movie to read and where to sample, from the camera timestamp file if it reads."""
    no_ts = {"rows": None, "rows_all": None, "first": 0, "stop": settings.read_frames_without_timestamps,
             "planned": None, "startup_included": True}
    if ts_path is None:
        return {**no_ts, "plan": (f"no timestamp file: the first {settings.read_frames_without_timestamps} "
                                  "frames are read, start-up included")}
    try:
        cam = read_timestamps(ts_path)[:, 1]
        if not np.all(np.isfinite(cam)):
            raise ValueError("the camera clock has non-finite values")
    except Exception as exc:  # noqa: BLE001 -- an unusable file is reported, and the movie is still read
        return {**no_ts, "plan": (f"timestamp file unusable ({type(exc).__name__}): the first "
                                  f"{settings.read_frames_without_timestamps} frames are read, start-up "
                                  "included")}
    first = row_at(cam, settings.startup_s)
    end = row_at(cam, settings.startup_s + settings.read_s)
    # Each sample needs its next frame inside the window, and at least two samples are needed, so the window
    # must hold at least three frames after start-up; otherwise start-up frames are used too.
    included = first > end - 3
    if included:
        first = 0
    planned = sample_positions(first, end - 2, settings.sample_frames)
    what = (f"timestamp rows: frames up to {settings.startup_s + settings.read_s:g} s after the camera's "
            f"first frame ({end} rows), sampled after the first {settings.startup_s:g} s")
    if included:
        what = (f"timestamp rows: the window holds fewer than three frames after the {settings.startup_s:g} s "
                f"start-up ({end} rows), so start-up frames are included")
    return {"rows": end, "rows_all": len(cam), "first": first, "stop": end, "planned": planned,
            "startup_included": included, "plan": what}


def _measure(path: Path, ts_path: Path | None, settings: CameraSettings,
             step: Callable[[str], None] | None = None) -> dict:
    """Read the movie's window in file order, once, and return its header, plan and measures. With
    `camera_count_whole_movie` on and a usable timestamp file, the rest of the movie is then counted with
    `grab` only (`frames_in_movie`). A read that fails partway returns the measures of the frames already
    read, with the error, and nothing is counted after it."""
    from . import video_io

    plan = _plan(ts_path, settings)
    acc = CameraAccumulator(plan["planned"], plan["first"], settings.sample_frames)
    error, total = None, None
    with video_io.open_video(path) as v:
        header = v.header
        try:
            for grey, mono in v:
                acc.add(grey, mono)
                if step is not None and acc.n % 1000 == 0:
                    step(f"{path.name}, {acc.n} of up to {plan['stop']} frames")
                if acc.n >= plan["stop"]:
                    break
        except video_io.VideoReadError as exc:
            if acc.n == 0:
                raise
            error = exc
        if error is None and settings.count_whole_movie and plan["rows_all"] is not None:
            if step is not None:
                step(f"{path.name}, counting the rest of the movie")
            def counted(k: int) -> None:
                if step is not None:
                    step(f"{path.name}, counting: {acc.n + k} frames")
            total = acc.n + (v.count(counted) if acc.n >= plan["stop"] else 0)
    measures = acc.result(settings.drift_edge_share, settings.saturated_grey)
    plan = _startup_note(plan, measures, acc.n)
    return {"header": header, **plan, "measures": measures, "error": error, "frames_in_movie": total}


def _startup_note(plan: dict, measures: dict, decoded: int) -> dict:
    """The plan, with the fallback sample said in its text and `startup_included` set when that sample
    holds a frame before the first post-start-up frame."""
    if measures["positions_source"] == "fallback":
        plan["plan"] += ("; fewer than two planned frames were decoded, so the sample is spread over the "
                         f"{decoded} decoded frames instead")
        if any(p < plan["first"] for p in measures["sampled_positions"]):
            plan["startup_included"] = True
            plan["plan"] += ", start-up frames included"
    return plan


def _file_check(camera: str, name: str, m: dict, settings: CameraSettings) -> CheckResult:
    meas, rows, h = m["measures"], m["rows"], m["header"]
    n = meas["frames_decoded"]
    tol, rep_limit = settings.frames_tolerance, settings.repeated_share_above
    total, rows_all = m["frames_in_movie"], m["rows_all"]
    whole = total is not None
    if whole:
        diff = total - rows_all
        compared = f"the whole movie: {total} frames, {rows_all} timestamp rows (frames minus rows: {diff:+d})"
    elif rows is not None:
        diff = n - rows
        compared = (f"the read window only (the whole movie is not counted): {n} frames, {rows} timestamp "
                    f"rows (frames minus rows: {diff:+d}); this shows only whether the movie covers the window")
    else:
        diff, compared = None, ""
    flat = meas["p1"] == meas["p99"]
    copies = bool(meas["samples_identical"]) or meas["all_consecutive_identical"]
    rep_share = meas["identical_consecutive_share"]
    r = rounded(meas, settings.decimals)
    data = {"camera": camera, "file": name, "decoded_frames_in_window": n, "timestamp_rows_in_window": rows,
            "frames_in_movie": total, "timestamp_rows": rows_all,
            "frame_count_compared_on": "whole movie" if whole else "read window" if rows is not None else None,
            "frames_minus_rows": diff, "tolerance_frames": tol, "read_window": m["plan"],
            "frames_read_at_most": m["stop"], "startup_included": m["startup_included"],
            "positions_from": meas["positions_source"], "sampled_positions": meas["sampled_positions"],
            "frames_sampled": meas["frames_sampled"], "fourcc": h.fourcc, "width": meas["width"],
            "height": meas["height"], "mono": meas["mono"],
            "identical_consecutive_share": r["identical_consecutive_share"],
            "repeated_frames_share_above": rep_limit,
            "all_consecutive_identical": meas["all_consecutive_identical"],
            "samples_identical": meas["samples_identical"], "flat_picture": flat,
            "flat_level": meas["p1"] if flat else None, "saturated_grey": settings.saturated_grey,
            # information only, never used for a decision
            "header_fps": round(float(h.header_fps), settings.decimals) if np.isfinite(h.header_fps) else None,
            "header_frames": h.header_frames}
    reasons, parts = [], [(f"{n} frames decoded in the read window ({m['plan']}), "
                           f"{meas['width']} x {meas['height']} pixels")]
    untested = []
    if m["error"] is not None:
        msg = f"{type(m['error']).__name__}: {m['error']}"
        reasons.append("read_failed")
        data["problems"] = [msg]
        data["measures"] = r
        parts.append(f"the read failed after {n} frames ({msg})")
    if flat:
        reasons.append("blank")
        parts.append(f"the picture is blank: one grey level ({meas['p1']}) from the 1st to the 99th percentile "
                     "of the sampled frames")
    elif copies:
        reasons.append("exact_copies")
        parts.append("every sampled frame is an exact copy of the first" if meas["samples_identical"]
                     else "every decoded frame is an exact copy of the one before")
    if rep_share is not None:
        parts.append(f"{100 * rep_share:.1f}% of decoded frames exactly repeat the one before")
        if rep_limit is None:
            untested.append("repeated frames (camera_repeated_frames_share_above is not set)")
        elif rep_share > rep_limit:
            reasons.append("repeated_frames")
            parts.append(f"more than the limit {100 * rep_limit:g}%")
    else:
        untested.append("repeated frames (fewer than two frames decoded)")
    if diff is None:
        parts.append("no usable timestamp file to compare the frame count with")
        untested.append("frame count (no usable timestamp file)")
    else:
        parts.append(f"frame count compared on {compared}")
        if tol is None:
            untested.append("frame count (camera_frames_vs_timestamps_tolerance is not set)")
        elif abs(diff) > tol:
            reasons.append("frame_count_mismatch")
            parts.append(f"more than the {tol} frames allowed")
    if n < 2:
        untested.append("exact copies (fewer than two frames decoded)")
    data["reasons"] = reasons
    data["not_judged"] = untested
    if reasons:
        return CheckResult("camera_file", "fail", "; ".join(parts), data)
    if untested:
        parts.append("not judged: " + ", ".join(untested))
        return CheckResult("camera_file", "unchecked", "; ".join(parts), data)
    return CheckResult("camera_file", "pass", "; ".join(parts), data)


def _light_check(camera: str, meas: dict, settings: CameraSettings, partial: bool) -> CheckResult:
    r = rounded(meas, settings.decimals)
    data: dict = {"camera": camera, "measures": {k: r[k] for k in _LIGHT_KEYS},
                  "limits": {"dark_mean_below": settings.dark_mean_below,
                             "saturated_share_above": settings.saturated_share_above,
                             "saturated_grey": settings.saturated_grey}}
    text = (f"mean grey {r['mean_grey']:g} (darkest sampled frame {r['darkest_sampled_frame_mean']:g}), "
            f"{100 * meas['share_at_or_above_saturated_grey']:.2f}% of pixels at or above grey "
            f"{settings.saturated_grey}, {100 * meas['share_at_0']:.2f}% at 0")
    if meas["flicker_note"]:
        text += f"; flicker and drift not measured: {meas['flicker_note']}"
    if partial:
        data.update({"breached": [], "not_judged": ["dark", "saturated"]})
        return CheckResult("camera_light", "unchecked",
                           f"not judged: the movie could not be read to the end of the window; {text}", data)
    status, breached, untested = _judge([
        ("dark", meas["darkest_sampled_frame_mean"], settings.dark_mean_below, "below"),
        ("saturated", meas["most_saturated_sampled_frame_share"], settings.saturated_share_above, "above")])
    data.update({"breached": breached, "not_judged": untested})
    if "dark" in breached:
        text += f"; darker than the limit {settings.dark_mean_below:g}"
    if "saturated" in breached:
        text += (f"; a sampled frame has more of its pixels at or above grey {settings.saturated_grey} than "
                 f"the limit {settings.saturated_share_above:g}")
    if untested:
        text += "; not judged: " + ", ".join(f"{t} limit not set" for t in untested)
    return CheckResult("camera_light", status, text, data)


def _focus_check(camera: str, meas: dict, settings: CameraSettings, partial: bool) -> CheckResult:
    r = rounded(meas, settings.decimals)
    data: dict = {"camera": camera, "measures": {k: r[k] for k in _FOCUS_KEYS},
                  "limits": {"laplacian_below": settings.focus_laplacian_below,
                             "tenengrad_below": settings.focus_tenengrad_below}}
    data["limits"]["min_mean_grey"] = settings.focus_min_mean_grey
    flat = meas["p1"] == meas["p99"]
    dim = meas["mean_grey"] < settings.focus_min_mean_grey
    if meas["laplacian"] is None or partial or flat or dim:
        why = ("the movie could not be read to the end of the window" if partial
               else "the picture is flat (one grey level), so there is nothing to focus on" if flat
               else f"the picture is darker than mean grey {settings.focus_min_mean_grey:g}" if dim
               else "fewer than two frames were sampled, so the noise cannot be measured"
               if meas["laplacian_raw"] is not None
               else "the picture is black or too small to measure")
        if flat or dim:
            # Divided by a mean grey near 0, or with nothing to focus on, these values mean nothing: they
            # are written as null so no limit is ever calibrated from them.
            data["measures"].update(dict.fromkeys(("laplacian", "tenengrad", "laplacian_raw", "tenengrad_raw",
                                                   "laplacian_noise_share", "tenengrad_noise_share")))
        data.update({"breached": [], "not_judged": ["laplacian", "tenengrad"]})
        return CheckResult("camera_focus", "unchecked", f"not measured: {why}", data)
    status, breached, untested = _judge([
        ("laplacian", meas["laplacian"], settings.focus_laplacian_below, "below"),
        ("tenengrad", meas["tenengrad"], settings.focus_tenengrad_below, "below")])
    data.update({"breached": breached, "not_judged": untested})
    pairs = (f"{r['noise_median_std_pairs']:g}" if r["noise_median_std_pairs"] is not None else "not measured")
    text = (f"sharpness: laplacian {r['laplacian']:g}, tenengrad {r['tenengrad']:g} (noise from the spread of "
            f"the samples removed); noise SD from the spread of the samples {r['noise_median_std_spread']:g}, "
            f"from neighbouring frames {pairs} grey levels")
    if meas["samples_without_next_frame"]:
        text += (f"; {meas['samples_without_next_frame']} sampled frame(s) had no next frame for the "
                 "neighbouring-frame estimate")
    if breached:
        text += "; below the limit: " + ", ".join(breached)
    if untested:
        text += "; not judged: " + ", ".join(f"{t} limit not set" for t in untested)
    return CheckResult("camera_focus", status, text, data)


def _not_measured(camera: str, why: str) -> list[CheckResult]:
    return [CheckResult(name, "unchecked", f"not measured: {why}", {"camera": camera})
            for name in ("camera_light", "camera_focus")]


def check_camera(folder: Path, session: str, camera: str, settings: CameraSettings, ts_path: Path | None,
                 step: Callable[[str], None] | None = None) -> CameraReport:
    """The three checks of one camera's movie (see the module docstring)."""
    name = settings.file_name(camera, session)
    report = CameraReport(camera=camera, chamber=settings.chambers[camera], file=None)
    matches = camera_movie_files(folder, session, {camera: settings.files[camera]})[camera]
    if not matches:
        report.checks = [CheckResult("camera_file", "fail", f"no movie named {name} next to this recording",
                                     {"camera": camera, "file": name, "reasons": ["missing"]}),
                         *_not_measured(camera, "no movie")]
        return report
    if len(matches) > 1:
        names = [p.name for p in matches]
        report.checks = [CheckResult("camera_file", "fail",
                                     f"{len(matches)} files match the name {name}: {', '.join(names)}",
                                     {"camera": camera, "file": name, "files": names,
                                      "reasons": ["two_files"]}),
                         *_not_measured(camera, "more than one movie matches this camera")]
        return report
    path = matches[0]
    report.file = path.name
    from .video_io import VideoReadError
    try:
        m = _measure(path, ts_path, settings, step)
    except (VideoReadError, FrameSizeChanged, NoFramesDecoded) as exc:
        reason = ("size_changed" if isinstance(exc, FrameSizeChanged)
                  else "no_frames" if isinstance(exc, NoFramesDecoded) else "unreadable")
        msg = f"{type(exc).__name__}: {exc}"
        report.checks = [CheckResult("camera_file", "fail", f"the movie could not be used: {msg}",
                                     {"camera": camera, "file": path.name, "reasons": [reason],
                                      "problems": [msg]}),
                         *_not_measured(camera, "the movie could not be read")]
        return report
    meas, partial = m["measures"], m["error"] is not None
    report.checks = [_file_check(camera, path.name, m, settings), _light_check(camera, meas, settings, partial),
                     _focus_check(camera, meas, settings, partial)]
    return report


def check_morning(item: MorningItem, qcfg: dict, settings: CameraSettings,
                  reserved: frozenset[str] | None, step: Callable[[str], None] | None = None) -> MorningReport:
    """The morning camera check of one control-folder recording. `step(text)`, if given, is called as
    the movies are read, for a progress display."""
    folder, session = item.folder, item.session
    hidden = hardware_only_reason(session, qcfg, reserved)
    report = MorningReport(session=session, folder="" if hidden else str(folder), folder_hidden=hidden)
    report.checks.append(_guarded("video_frames", "fail" if timestamps_required(session, qcfg) else "warn",
                                  _video_frames, folder, session, qcfg))
    ts = _video_timestamp_files(folder, session)
    for camera in sorted(settings.files):
        if step is not None:
            step(f"camera {camera}")
        try:
            cam = check_camera(folder, session, camera, settings, ts.get(camera), step)
        except Exception as exc:  # noqa: BLE001 -- one camera's crash must not end the run
            msg = f"{type(exc).__name__}: {exc}"
            cam = CameraReport(camera, settings.chambers[camera], None, [
                CheckResult(n, "fail" if n == "camera_file" else "unchecked",
                            f"the check could not run: {msg}", {"camera": camera, "error": msg})
                for n in CAMERA_CHECKS])
        report.cameras.append(cam)
    if hidden:
        report.checks = [_scrub_check(c, folder) for c in report.checks]
        for cam in report.cameras:
            cam.checks = [_scrub_check(c, folder) for c in cam.checks]
    return report
