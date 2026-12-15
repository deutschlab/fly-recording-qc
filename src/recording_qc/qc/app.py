"""Point-and-click QC app: choose a recordings folder, run the checks, read what to do.

Run it with `recording-qc-app`, the packaged `RecordingQC` program, or `streamlit run` this file. It
calls the same `run_qc` engine as the command line, and words its findings through
`recording_qc.qc.explain`, the same module the saved HTML report uses, so the app, the report and the
CLI give the same answer.
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from recording_qc.qc.checks import run_qc
from recording_qc.qc.explain import (
    TITLE,
    advice,
    camera_label,
    chamber_label,
    headline,
    mic_states,
    morning_headline,
)
from recording_qc.qc.report import (
    not_checked_html,
    overview_html,
    render_html,
    save_reports,
    tiles_html,
    todo_html,
)
from recording_qc.qc.viz import mic_state_grid_html

_ICON = {"pass": "🟢", "info": "🟢", "unchecked": "⚪", "warn": "🟡", "fail": "🔴"}
# `info` is a good outcome (it never moves the gate), so it shows like a pass.
_BANNER = {"pass": "success", "info": "success", "unchecked": "info",
           "warn": "warning", "fail": "error"}
# The last folder, remembered between runs of the app on this computer.
_MEMORY = Path.home() / ".recording_qc.json"


def _remembered_folder() -> str:
    try:
        return str(json.loads(_MEMORY.read_text(encoding="utf-8")).get("last_recordings_folder", ""))
    except (OSError, ValueError):
        return ""


def _remember_folder(folder: str) -> None:
    try:
        _MEMORY.write_text(json.dumps({"last_recordings_folder": folder}), encoding="utf-8")
    except OSError:
        pass  # remembering the folder is a convenience; never let it stop a run


def _is_raw_data(folder: str) -> bool:
    """True for the project's immutable `data/raw` tree, where QC must never write its report."""
    from recording_qc.io import get_project_root
    try:
        raw = (get_project_root() / "data" / "raw").resolve()
        return Path(folder).resolve().is_relative_to(raw)
    except (OSError, FileNotFoundError):
        return False


def clean_path(text: str) -> str:
    """The folder path as typed or pasted: spaces trimmed and surrounding quotes removed.

    Windows "Copy as path" wraps the path in double quotes; left in, the folder does not exist.
    """
    t = (text or "").strip()
    while len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'":
        t = t[1:-1].strip()
    return t


def _pick_folder() -> tuple[str | None, str | None]:
    """Open the OS 'choose folder' dialog. Returns (path, unavailable_reason).

    The reason is returned rather than swallowed because the dialog needs Tk, which several common
    Python builds ship without. Silently returning None there gives a button that looks live and
    does nothing, with no way to tell that from "the user cancelled".
    """
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:  # noqa: BLE001 -- any failure to load Tk means: paste the path instead
        return None, ("This Python build has no Tk, so the folder dialog cannot open. "
                      "Paste or type the path into the box instead.")
    try:
        root = tk.Tk()
        root.withdraw()
        root.wm_attributes("-topmost", True)
        path = filedialog.askdirectory(master=root)
        root.destroy()
        return (path or None), None
    except Exception as exc:  # noqa: BLE001 -- a dialog that cannot open is reported, not fatal
        return None, (f"The folder dialog could not open ({type(exc).__name__}). "
                      "Paste or type the path into the box instead.")


def _chamber(rec, cham) -> None:
    st.markdown(f"**{_ICON[cham.worst]} {chamber_label(rec, cham)}**")
    grid_col, checks_col = st.columns([2, 3])
    with grid_col:
        if any(c.name != "reconstruct" for c in cham.checks):
            dead = (live0.data["dead_max"] if (live0 := next((c for c in cham.checks if c.name == "mic_liveness"
                                                              and "dead_max" in (c.data or {})), None)) else None)
            st.html(mic_state_grid_html(mic_states(cham), dead_max=dead))
        live = next((c for c in cham.checks if c.name == "mic_liveness" and c.data.get("corr_by_pos")), None)
        if live is not None:
            import matplotlib.pyplot as plt

            from recording_qc.qc.viz import mic_corr_figure
            # No amber band: the colour follows the check's result, as on the microphone map.
            fig = mic_corr_figure(live.data["corr_by_pos"], live.data["dead_max"])
            st.pyplot(fig)
            plt.close(fig)
    with checks_col:
        for c in cham.checks:
            _check_line(c)


def _check_line(c) -> None:
    st.markdown(f"{_ICON[c.status]} **{TITLE.get(c.name, c.name)}**")
    what = advice(c)
    if what:
        st.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;{what}")
    st.caption(c.detail)


def _render_morning(report) -> None:
    """The morning camera check: its own verdict, separate from the fly recordings."""
    gate = report.morning_gate
    if gate is None:
        return
    st.subheader("Morning camera check")
    st.caption("Recordings in a no-fly control folder. Only the cameras are checked here, and this verdict "
               "is separate from the fly recordings.")
    getattr(st, _BANNER[gate])(morning_headline(report))
    for s in report.morning_still_writing:
        st.markdown(f"{_ICON['unchecked']} {s}: still being written — run QC again when it has finished")
    for s in report.morning_not_checked:
        st.markdown(f"{_ICON['warn']} {s} — not checked")
    for m in report.morning:
        with st.expander(f"{_ICON[m.worst]}  {m.session}", expanded=m.worst in ("unchecked", "warn", "fail")):
            if m.folder_hidden:
                st.caption(f"The folder path is not shown: {m.folder_hidden}.")
            for c in m.checks:
                _check_line(c)
            for cam in m.cameras:
                st.divider()
                st.markdown(f"**{_ICON[cam.worst]} {camera_label(cam)}**" + (f" · {cam.file}" if cam.file else ""))
                for c in cam.checks:
                    _check_line(c)
    st.divider()
    st.subheader("Fly recordings")


def _render_saved(report) -> None:
    """Where the report was saved (or why it was not), and the download button."""
    saved = st.session_state.get("saved_to")
    if saved:
        st.success(f"Report saved next to the recordings: {saved}")
    elif st.session_state.get("save_error"):
        st.warning(f"The report could not be saved next to the recordings "
                   f"({st.session_state.save_error}). Use the download button instead.")
    st.download_button("⬇ Download the full report (HTML)", render_html(report),
                       file_name=f"qc_report_{report.generated_utc[:10]}.html", mime="text/html")


def _render_results(report) -> None:
    """The results page: the morning camera check, then the fly recordings. A morning-only run shows one
    neutral line for the fly part, then the save notice and the download button."""
    _render_morning(report)
    gate = report.gate
    if report.morning_only:
        st.info(headline(report))           # neutral: no fly recording is normal for a morning check
        st.caption(f"Folder: {report.root}")
        _render_saved(report)
        return
    getattr(st, _BANNER[gate])(headline(report))
    st.caption(f"Folder: {report.root}" + ("" if report.run_finder else " · song checks were OFF"))
    st.html(tiles_html(report))
    _render_saved(report)
    todo = todo_html(report, links=False)
    if todo:
        st.html(todo)
    blocked = not_checked_html(report)
    if blocked:
        st.html(blocked)
    if report.n_recordings == 0:
        if not (report.unpaired_sessions or report.still_writing or report.morning_gate):
            st.info("No recordings were found in that folder. A recording is two files named "
                    "`<name>_daq.h5` and `<name>_2_daq.h5`; folders inside it are searched too.")
        return
    st.html(overview_html(report, links=False))
    st.divider()
    st.subheader("Details per recording")
    only_issues = st.toggle("Show only recordings that need attention", value=(gate != "pass"))
    for rec in report.recordings:
        if only_issues and rec.worst in ("pass", "info"):
            continue
        title = (f"{_ICON[rec.worst]}  {rec.session}" + (f"  ·  {rec.genotype}" if rec.genotype else "")
                 + ("  ·  hardware checks only" if rec.hardware_only else ""))
        with st.expander(title, expanded=rec.worst in ("unchecked", "warn", "fail")):
            for c in rec.checks:
                _check_line(c)
            for ch in rec.chambers:
                st.divider()
                _chamber(rec, ch)


def main() -> None:
    st.set_page_config(page_title="Recording QC", page_icon="🎙️", layout="wide")
    st.title("🎙️ Recording QC")
    st.caption("Check today's recordings right after they are made: choose the folder, press Run QC, "
               "and read what to do. Nothing in the folder is changed; the report is saved in a new "
               "qc_report folder inside it.")

    with st.expander("ℹ️ How the rig is wired — chambers, DAQ boards, and the mic map"):
        from recording_qc.qc.rigview import rig_explainer_html
        st.html(rig_explainer_html())

    st.session_state.setdefault("folder", _remembered_folder())
    st.session_state.setdefault("browse_note", "")

    left, right = st.columns([5, 1])
    with right:
        st.write("")
        if st.button("📁 Browse…", use_container_width=True):
            picked, unavailable = _pick_folder()
            if picked:
                st.session_state.folder = picked
            elif unavailable:
                st.session_state.browse_note = unavailable
    with left:
        st.session_state.folder = st.text_input(
            "Recordings folder", st.session_state.folder,
            placeholder=r"e.g. C:\Recordings\today  (you can paste a path copied with 'Copy as path')")
    if st.session_state.browse_note:
        st.info(st.session_state.browse_note)

    run_finder = st.checkbox(
        "Also check that every microphone follows the fly's song (recommended; slower)", value=True,
        help="This is the only check that finds a microphone that is disconnected but still shows a "
             "normal electrical level. Turn it off only for a quick look at the files.")

    folder = clean_path(st.session_state.folder)
    target = (folder, run_finder)
    # A result belongs to the folder and settings it was made with. Never show one under another.
    if st.session_state.get("report_for") not in (None, target):
        for k in ("report", "report_for", "saved_to", "save_error"):
            st.session_state.pop(k, None)

    folder_ok = bool(folder) and Path(folder).is_dir()
    if folder and not folder_ok:
        st.error(f"Folder not found: {folder}")
    st.caption("A check takes about a minute per recording. Keep the black Recording QC window open "
               "while it runs.")

    if st.session_state.get("running") and st.session_state.get("report") is None:
        st.warning("The last run was interrupted before it finished (a button was pressed or the page "
                   "was reloaded). Press Run QC again.")

    if st.button("▶ Run QC", type="primary", disabled=not folder_ok):
        _remember_folder(folder)
        for k in ("report", "report_for", "saved_to", "save_error"):
            st.session_state.pop(k, None)
        st.session_state.running = True
        bar = st.progress(0.0, text="Starting…")

        def _progress(done: int, total: int, session: str) -> None:
            label = "Done" if session == "done" else f"Checking {session}"
            bar.progress(done / max(total, 1), text=f"{done}/{total} — {label}")

        try:
            with st.spinner("Reading recordings…"):
                report = run_qc(folder, run_finder=run_finder, progress=_progress)
        except Exception as exc:  # noqa: BLE001 -- shown to the user instead of a blank page
            st.session_state.running = False
            bar.empty()
            st.error(f"The check stopped with an error: {type(exc).__name__}: {exc}")
            st.stop()
        bar.empty()
        st.session_state.report, st.session_state.report_for = report, target
        st.session_state.running = False
        if _is_raw_data(folder):
            st.session_state.save_error = ("this is the project's raw-data folder, which is never written "
                                           "to")
        else:
            try:
                st.session_state.saved_to = str(save_reports(report, folder))
            except (OSError, ValueError) as exc:
                st.session_state.save_error = f"{type(exc).__name__}: {exc}"

    report = st.session_state.get("report")
    if report is not None:
        _render_results(report)


if __name__ == "__main__":
    main()
