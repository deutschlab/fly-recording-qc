"""Plain-language reading of a QC report: check titles, what to do next, and a verdict per microphone.

The checks speak in measurements (`dead_mic`, "ac_rms 0.00001"). The people who run QC on the rig
computers need to know which microphone, on which chamber, and what to do before the next recording.
This module turns a `QCReport` into that, and is the one place the app and the HTML report both read,
so the two never word the same finding differently. The measured numbers stay in the report beside it.

Nothing here names a physical cause the audio cannot tell apart (an unplugged mic, a loose connector
and a broken capsule look the same); the advice says what to CHECK.
"""

from __future__ import annotations

import re

from recording_qc.qc.checks import (
    CameraReport,
    ChamberReport,
    CheckResult,
    QCReport,
    RecordingReport,
)

TITLE = {
    "read_and_channel_order": "Files read, wiring order",
    "recording_length": "Recording length",
    "board_sync": "The two recording boards start together",
    "board_continuity": "The two recording boards stay together through the recording",
    "video_frames": "Video frames recorded without big gaps",
    "metadata": "Experiment sheet",
    "reconstruct": "Chamber rebuilt from both boards",
    "dc_pedestal": "Microphone resting voltage",
    "dead_mic": "Every microphone carries signal",
    "clipping": "Loudness limit (clipping)",
    "mic_liveness": "Microphones follow the song",
    "song_present": "Song found",
    "camera_file": "Camera movie read, frames not exact copies",
    "camera_light": "Camera picture brightness",
    "camera_focus": "Camera picture sharpness",
}

_ROW = {"U": "upper", "M": "middle", "D": "lower"}
_COL = {"L": "left", "C": "centre", "R": "right"}


def mic_name(pos: str) -> str:
    """'MC' -> 'MC (middle-centre)', the grid position as the rig panel names it."""
    if len(pos) == 2 and pos[0] in _ROW and pos[1] in _COL:
        return f"{pos} ({_ROW[pos[0]]}-{_COL[pos[1]]})"
    return pos


def _mics(positions: list[str]) -> str:
    names = [mic_name(p) for p in positions]
    head = "Microphone " if len(names) == 1 else "Microphones "
    return head + (names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1])


def _say(positions: list[str], singular: str, plural: str) -> str:
    """'Microphone MC (middle-centre) carries no signal.' / 'Microphones UL and MC carry no signal.'"""
    return f"{_mics(positions)} {singular if len(positions) == 1 else plural}"


def _them(positions: list) -> str:
    return "it" if len(positions) == 1 else "them"


def chamber_label(rec: RecordingReport, cham: ChamberReport) -> str:
    """'computer 3 · left chamber (setup 5)', with the setup only when a sheet supplied it."""
    m = re.search(r"computer_(\d+)", rec.session)
    comp = f"computer {m.group(1)} · " if m else ""
    setup = f" (setup {cham.setup})" if cham.setup is not None else ""
    return f"{comp}{cham.side} chamber{setup}"


def camera_label(cam: CameraReport) -> str:
    """'camera 1 · left chamber (odd-numbered setup)'."""
    return f"camera {cam.camera} · {cam.chamber}"


_CAMERA_FILE_ADVICE = {
    "missing": ("This camera's movie is not next to the recording. Check that the camera recorded and that "
                "the movie was copied with the other files."),
    "two_files": ("Two files have this camera's movie name (they differ only in upper or lower case). Keep "
                  "the right one and run QC again."),
    "unreadable": ("This camera's movie could not be read (details just below). Copy it from the rig computer "
                   "again; if it happens again, check the camera cable and the recording software."),
    "no_frames": ("This camera's movie holds no frames. Check that the camera was streaming and the "
                  "camera cable, then record again."),
    "size_changed": ("The frame size changed partway through this camera's movie. Check the camera settings "
                     "in the recording software."),
    "exact_copies": ("Every sampled frame from this camera is an exact copy (details just below), though it "
                     "shows an image. Check the camera cable and that the camera is streaming live."),
    "repeated_frames": ("Many frames from this camera exactly repeat the frame before (details just below). "
                        "Check that the camera is streaming live and the camera cable."),
    "blank": ("This camera's picture is one flat grey level (details just below). Check the lens cap, that "
              "the chamber light is on, and the camera cable."),
    "read_failed": ("This camera's movie stopped decoding partway through the part QC reads (details just "
                    "below); the numbers come from the frames before that. Copy the movie again; if it "
                    "happens again, tell whoever maintains the rig."),
    "frame_count_mismatch": ("In the part QC reads, the movie holds a different number of frames than the "
                             "camera's timestamp file (details just below): the movie may be cut short, or "
                             "frames were not saved. Copy both files again; if it repeats, tell whoever "
                             "maintains the rig."),
}


_BLANK_WHITE_ADVICE = ("This camera's picture is one flat level at or near full white (details just below). "
                       "Check the light level, the lens aperture and the camera exposure.")


def _camera_advice(check: CheckResult) -> str | None:
    s, d, n = check.status, check.data or {}, check.name
    if n == "camera_file":
        if s == "fail":
            white = (isinstance(d.get("flat_level"), int) and isinstance(d.get("saturated_grey"), int)
                     and d["flat_level"] >= d["saturated_grey"])
            texts = [_BLANK_WHITE_ADVICE if r == "blank" and white else _CAMERA_FILE_ADVICE[r]
                     for r in d.get("reasons", []) if r in _CAMERA_FILE_ADVICE]
            return " ".join(texts) or ("This camera's movie could not be checked (details just below). Copy "
                                       "it again and run QC again.")
        return ("The movie was read, but not every part of this check was judged (details just below): "
                "the frame count is compared with the timestamp file only once "
                "camera_frames_vs_timestamps_tolerance is set and the file is there, repeated frames are "
                "judged only once camera_repeated_frames_share_above is set, and exact copies need at least "
                "two decoded frames.")
    if s == "unchecked":
        what = "Brightness" if n == "camera_light" else "Sharpness"
        if check.detail.startswith(("not measured", "not judged: the movie")):
            return (f"{what} could not be measured (details just below). Fix the movie problem shown for "
                    "this camera first.")
        return (f"{what} was measured but not judged, because its limit is not set yet. The numbers are in "
                "the details; this is not a pass.")
    if n == "camera_light":
        parts = []
        if "dark" in d.get("breached", []):
            parts.append("The camera picture is too dark (details just below). Check the lens cap, that the "
                         "chamber light is on, and the lens aperture.")
        if "saturated" in d.get("breached", []):
            parts.append("Part of the camera picture is clipped white (details just below). Check the light "
                         "level, the lens aperture and the camera exposure.")
        return " ".join(parts) or "Check the chamber light and the lens before the first fly session."
    return ("The camera picture is less sharp than the limit (details just below). Check the focus ring "
            "and that the lens and the chamber lid are clean.")


def advice(check: CheckResult) -> str | None:
    """What to do about one check result, in plain words; None when there is nothing to do."""
    s, d, n = check.status, check.data or {}, check.name
    if s in ("pass", "info") and n != "metadata":
        return None
    if "error" in d:
        # The check itself crashed: nothing was measured, so no finding may be stated.
        return ("This check could not run (details just below), so nothing was measured. Run QC "
                "again; if it happens again, send the message to whoever maintains the QC tool.")
    if n in ("camera_file", "camera_light", "camera_focus"):
        return _camera_advice(check)
    if n == "read_and_channel_order":
        if s == "fail":
            return ("These files could not be read, or their channel order does not match the rig's "
                    "wiring. Copy them from the rig computer again; if it happens again, the recording "
                    "cannot be used.")
        return ("The files do not record their channel order, so the microphone positions could not be "
                "confirmed. Tell whoever maintains the rig.")
    if n == "recording_length":
        sec = d.get("seconds")
        mins = f"{sec / 60:.1f} min" if isinstance(sec, (int, float)) else "shorter than expected"
        return (f"This recording is only {mins} long. If it was meant to run the full session, the "
                "acquisition stopped early: check the rig before the next recording.")
    if n == "board_sync":
        if s == "fail":
            return ("The two DAQ boards could not be lined up in time, so this recording cannot be used. "
                    "Tell whoever maintains the rig before the next session.")
        return ("The boards were lined up, but their clock stamps disagree. The recording is usable; "
                "mention it to whoever maintains the rig if it keeps happening.")
    if n == "board_continuity":
        if s == "unchecked":
            if "drift_ppm" in d:
                return ("The two boards' clocks agree so closely that a one-sample slip cannot be told from "
                        "their normal drift, so a slip that small would not be caught this time.")
            return ("The boards could not be followed along the whole recording (details just below), "
                    "so a gap partway through would not be caught this time.")
        if d.get("unlocked"):
            return ("The sync pulse that lines up the two boards could not be read at some points of this "
                    "recording (details just below). Check the sync cable; if it keeps happening, tell "
                    "whoever maintains the rig.")
        at = d.get("step_at_s")
        when = f" about {int(at // 60)} min {int(at % 60)} s into the recording" if isinstance(at, (int, float)) else ""
        return (f"One of the two recording boards seems to have dropped or added samples{when}, so the boards "
                "slip out of step there. Tell whoever maintains the rig; if it keeps happening, the "
                "acquisition is losing data.")
    if n == "video_frames":
        if s == "info":
            return None
        if d.get("required") and d.get("unusable"):
            return ("A camera timestamp file is missing or cannot be read (details just below), and "
                    "recordings from this date on need both: without them the video frames cannot be "
                    "timed, so this recording cannot be used as is. Copy both files from the rig "
                    "computer and run QC again.")
        if d.get("big_gaps"):
            also = (" A camera timestamp file is also missing or could not be used; check that both "
                    "were copied." if d.get("problems") else "")
            return ("A camera lost a run of frames partway through the recording (details just "
                    "below), so the video has a hole there. Tell whoever maintains the rig." + also)
        if d.get("problems") and not d.get("unusable"):
            return ("A camera's frame rate changed during the recording (details just below), so lost "
                    "frames could not be counted. Tell whoever maintains the rig.")
        return ("A camera timestamp file is missing or could not be read (details just below), so video frames were "
                "not fully checked. Check that both files were copied with the recording.")
    if n == "metadata":
        if s == "warn":
            return ("An experiment sheet is next to the recordings but could not be used, so the chambers "
                    "have no setup numbers. Fix the sheet (one sheet per folder, with its Setup and "
                    "Fly1 genotype columns) and run QC again.")
        return None
    if n == "reconstruct":
        return ("This chamber could not be rebuilt from the two board files, usually because one file is "
                "cut short. Copy the files again; if it persists, this chamber cannot be used.")
    if n == "dc_pedestal":
        bad = [o["position"] for o in d.get("off", [])] + list(d.get("nonfinite", []))
        if not bad:
            return "Check the microphone cables before the next recording."
        return (f"{_say(bad, 'sits', 'sit')} at the wrong resting voltage: likely miswired or not "
                f"recording. Check {'its cable' if len(bad) == 1 else 'their cables'} before the next "
                "recording.")
    if n == "dead_mic":
        parts = []
        named: list[str] = []
        for key, sing, plur in (("dead", "carries no signal.", "carry no signal."),
                                ("partly_silent", "went silent for part of the recording.",
                                 "went silent for part of the recording."),
                                ("quiet", "is far quieter than the others.", "are far quieter than the others.")):
            pos = [x["position"] for x in d.get(key, [])]
            if pos:
                parts.append(_say(pos, sing, plur))
                named += pos
        if d.get("nonfinite"):
            parts.append(_say(list(d["nonfinite"]), "contains unreadable values; copy the files again.",
                              "contain unreadable values; copy the files again."))
        if not parts:
            return "A microphone carries no signal. Check the cables before the next recording."
        return " ".join(parts) + (f" Check {_them(named)} and the cable{'s' if len(named) != 1 else ''} "
                                  "before the next recording." if named else "")
    if n == "clipping":
        stuck = [x["position"] for x in d.get("stuck", []) if not x.get("near_zero_v")]
        zero = [x["position"] for x in d.get("stuck", []) if x.get("near_zero_v")]
        other = list(d.get("constant", [])) + list(d.get("nonfinite", [])) + list(d.get("empty", []))
        parts = []
        if stuck:
            parts.append(_say(stuck, "is stuck at the amplifier's limit.", "are stuck at the amplifier's limit."))
        if zero:
            parts.append(_say(zero, "sits at 0 V, as if not recording.", "sit at 0 V, as if not recording."))
        if other:
            parts.append(_say(other, "carries no usable signal.", "carry no usable signal."))
        return (" ".join(parts) or "A channel is stuck.") + \
            " Check the amplifier and cables before the next recording."
    if n == "mic_liveness":
        if s == "unchecked":
            if "hardware-only" in check.detail:
                return None           # by design, said once in the headline and on the recording
            if "SKIPPED" in check.detail:
                return ("The song checks were turned off, so no microphone was tested for whether it "
                        "follows the song. Run again with them on.")
            if check.detail.startswith("not enough song"):
                reason = str(d["reason"]) if "reason" in d else ""
                q = re.match(r"only ([0-9.]+) s of quiet \(need ([0-9.]+)\)", reason)
                if q:
                    return ("The recording has too little time without song to compare against "
                            f"(only {float(q.group(1)):.1f} s; the test needs {float(q.group(2)):g} s), so a "
                            "disconnected microphone would not be caught this time.")
                return ("The fly sang too little loud pulse song in total to test whether each "
                        "microphone follows it, so a disconnected microphone would not be caught this "
                        "time. If this keeps happening, check that the pair is courting.")
            return ("The microphones could not be tested for whether they follow the song (details "
                    "just below), so a disconnected microphone would not be caught this time.")
        flagged = d.get("flagged", [])
        if flagged:
            scores = (f"{flagged[0]['song_corr']:.2f}" if len(flagged) == 1
                      else ", ".join(f"{f['position']} {f['song_corr']:.2f}" for f in flagged))
            pos = [f["position"] for f in flagged]
            line = f"; a working microphone scores above {d['dead_max']:g}" if "dead_max" in d else ""
            return (f"{_say(pos, 'does not follow', 'do not follow')} the fly's song (score {scores}{line}). "
                    f"Check {_them(pos)} before the next recording.")
        return ("Some microphones could not be scored. Look at the microphone map; if it repeats, "
                "check those microphones.")
    if n == "song_present":
        return ("No song was found in this chamber. Was the pair courting? If it was, the audio may be "
                "empty: check the microphones.")
    return None


def mic_states(cham: ChamberReport) -> dict[str, dict]:
    """A verdict per microphone position, merged from every chamber check.

    `state` follows the STATUS of the finding, so the map never disagrees with the badge beside it:
    `bad` (red) for a finding that fails, `weak` (amber) for one that warns, `unknown` (grey) for a
    microphone nobody could test, `ok` (green) only for one every check looked at and passed. A
    microphone is never drawn green when the song-tracking test did not run, because that test is the
    only one that can see a disconnected microphone. `corr` is the song-tracking score when it ran.
    """
    out: dict[str, dict] = {}

    def mark(pos: str, state: str, note: str) -> None:
        cur = out.setdefault(pos, {"state": "ok", "notes": [], "corr": None})
        rank = {"ok": 0, "unknown": 1, "weak": 2, "bad": 3}
        if rank[state] > rank[cur["state"]]:
            cur["state"] = state
        cur["notes"].append(note)

    def level(check) -> str:
        return "bad" if check.status == "fail" else "weak"

    from recording_qc.qc.viz import _LAYOUT
    every = [p for row in _LAYOUT for p in row]
    song_tested = False
    for c in cham.checks:
        d = c.data or {}
        if "error" in d:
            for p in every:
                mark(p, "unknown", f"{TITLE.get(c.name, c.name).lower()} could not run")
            continue
        if c.name == "dead_mic":
            for x in d.get("dead", []):
                mark(x["position"], "bad", "no signal")
            for x in d.get("partly_silent", []):
                # A hardware-only report keeps the position and drops the measured share.
                mark(x["position"], "weak", f"silent {100 * x['silent_frac']:.0f}% of the time"
                     if "silent_frac" in x else "silent for part of the recording")
            for x in d.get("quiet", []):
                mark(x["position"], "weak", "much quieter than the others")
            for p in d.get("nonfinite", []):
                mark(p, "weak", "unreadable values")
        elif c.name == "dc_pedestal":
            for x in d.get("off", []):
                mark(x["position"], level(c), f"resting voltage {x['mean_v']} V")
        elif c.name == "clipping":
            for x in d.get("stuck", []):
                mark(x["position"], level(c), "at 0 V" if x.get("near_zero_v") else "stuck at the limit")
            for p in list(d.get("constant", [])) + list(d.get("empty", [])) + list(d.get("nonfinite", [])):
                mark(p, level(c), "no usable signal")
        elif c.name == "mic_liveness":
            # The colour follows the check's result only: a microphone above the problem line is green,
            # whatever its score, so the map never shows "check" in a chamber whose badge says OK.
            dead_max = d.get("dead_max")
            for p, corr in (d.get("corr_by_pos") or {}).items():
                song_tested = True
                out.setdefault(p, {"state": "ok", "notes": [], "corr": None})["corr"] = corr
                if corr is None:
                    mark(p, "unknown", "could not be scored")
                elif dead_max is not None and corr < dead_max:
                    mark(p, level(c), "does not follow the song")
    if not song_tested:
        for p in every:
            mark(p, "unknown", "not tested for following the song")
    return out


def _n(k: int, one: str, many: str | None = None) -> str:
    return f"{k} {one if k == 1 else (many or one + 's')}"


def headline(report: QCReport) -> str:
    """One plain sentence answering 'were these recordings OK?', in the poster's colour words, and,
    when some recordings show hardware checks only, a second sentence saying so."""
    hw = sum(1 for r in report.recordings if r.hardware_only)
    if not hw:
        return _headline(report)
    # Their microphones are `unchecked` by design (no song check runs), so say why before the purple
    # "not fully tested" wording is read as a fault.
    return (f"{_headline(report)} {_n(hw, 'recording shows', 'recordings show')} hardware checks only "
            "(each says why), so their microphones are not tested for song here.")


NO_FLY_TEXT = "No fly recordings in this folder, which is normal for a morning check."


def morning_headline(report: QCReport) -> str | None:
    """One plain sentence for the morning camera check, or None when the run held no control recording."""
    gate = report.morning_gate
    if gate is None:
        return None
    n = len(report.morning)
    by = {s: sum(1 for m in report.morning if m.worst == s) for s in ("fail", "warn", "unchecked")}
    extra = []
    if report.morning_still_writing:
        extra.append(f"{_n(len(report.morning_still_writing), 'recording')} still being written, run again later")
    if report.morning_not_checked:
        extra.append(f"{_n(len(report.morning_not_checked), 'movie')} with no board file beside it, not checked")
    tail = f" ({'; '.join(extra)})" if extra else ""
    if by["fail"]:
        return (f"{by['fail']} of {_n(n, 'morning recording')} {'has' if by['fail'] == 1 else 'have'} a camera "
                f"problem — see the red PROBLEM items before the first fly session{tail}.")
    if by["warn"]:
        return f"{by['warn']} of {_n(n, 'morning recording')} need a look — see the yellow CHECK items{tail}."
    if gate == "warn":
        return f"Some movies in the control folder were not checked — see the yellow CHECK items{tail}."
    if gate == "unchecked":
        lead = ("Nothing was checked yet" if n == 0 else
                "The cameras were read, but some camera checks are not judged yet (their limits are not "
                "set, or a file was missing)")
        return f"{lead} — see the purple NOT TESTED items. This is not a pass{tail}."
    return "The cameras look fine."


def _headline(report: QCReport) -> str:
    n = report.n_recordings
    by = {s: sum(1 for r in report.recordings if r.worst == s) for s in ("fail", "warn", "unchecked")}
    extra = []
    if report.unpaired_sessions:
        extra.append(f"{len(report.unpaired_sessions)} missing a board file")
    if report.still_writing:
        extra.append(f"{len(report.still_writing)} still being written")
    tail = f" ({'; '.join(extra)})" if extra else ""
    also = (f"; {_n(by['unchecked'], 'recording was', 'recordings were')} not fully tested (purple)"
            if by["unchecked"] else "")
    if report.morning_only:
        return NO_FLY_TEXT
    if n == 0 and not extra:
        return "No recordings were found in this folder."
    if by["fail"]:
        return (f"{by['fail']} of {_n(n, 'recording')} {'has' if by['fail'] == 1 else 'have'} a problem that "
                f"makes it, or one of its chambers, unusable as is — see the red PROBLEM items{also}{tail}.")
    if by["warn"]:
        return (f"{by['warn']} of {_n(n, 'recording')} {'needs' if by['warn'] == 1 else 'need'} a look — "
                f"see the yellow CHECK items{also}{tail}.")
    if report.unpaired_sessions:
        lead = ("No complete recording was found" if n == 0 else
                f"No problem was found in {_n(n, 'complete recording')}" + (", though some were not fully "
                                                                          "tested" if by["unchecked"] else ""))
        return f"{lead}; some files need attention — see the yellow CHECK items{tail}."
    if by["unchecked"] or report.still_writing:
        lead = ("Nothing was checked yet" if n == 0 else
                f"No problem was found in {_n(n, 'recording')}, but some microphones or files could not be "
                "tested")
        return f"{lead} — see the purple NOT TESTED items{tail}."
    return "The recording looks fine." if n == 1 else f"All {n} recordings look fine."
