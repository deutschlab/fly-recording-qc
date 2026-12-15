"""Render a `QCReport` to a self-contained HTML page and to JSON.

The HTML is one file with inline CSS (no external assets), so a teammate can open it anywhere or send
it on. It is written for the person at the rig: one sentence that answers "were these recordings OK?",
a to-do list in plain words, an overview table of every recording and chamber, and a card per
recording with each chamber's microphones drawn on their 3x3 layout. The measured details sit under
each finding in small type, and the provenance at the foot.

Recordings from a no-fly control folder get their own section, the morning camera check, with its own
verdict. It sits above the fly recordings and never changes their verdict.

The JSON carries the same content plus the overall `gate` (`pass`/`unchecked`/`warn`/`fail`) and the
morning camera check's `morning_gate` (the same words, or null when the run held no control
recording), for any script that needs a machine-readable verdict.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from recording_qc.qc.checks import QCReport
from recording_qc.qc.explain import (
    TITLE,
    advice,
    camera_label,
    chamber_label,
    headline,
    mic_states,
    morning_headline,
)
from recording_qc.qc.viz import mic_state_grid_html

_COLOR = {"pass": "#2e7d32", "info": "#5f6b7a", "unchecked": "#5a4b8a",
          "warn": "#c77700", "fail": "#c62828"}
_BG = {"pass": "#eaf4ea", "info": "#eef1f4", "unchecked": "#f0edf7",
       "warn": "#fdf3e3", "fail": "#fbe9e9"}
# Text in a status colour. Amber is too light for text on white or on its own tint (about 3.2:1), so
# amber text is a darker shade of it (above 5:1); the fills and borders keep the colour the poster teaches.
_TEXT = {**_COLOR, "warn": "#945a00"}
_MUTED = "#5f6b7a"     # secondary text: 4.8:1 or better on every background the page uses
# Plain words a person acts on. `info` is a good outcome (it never moves the gate), so it reads OK...
_LABEL = {"pass": "OK", "info": "OK", "unchecked": "NOT TESTED", "warn": "CHECK", "fail": "PROBLEM"}
# ...except where it means something was absent, which is said in words, in grey.
_ABSENT = {"video_frames": "NO FILES", "metadata": "NO SHEET"}


def _esc(text: object) -> str:
    """HTML escape for text going into the report (element content and attribute values)."""
    s = str(text)
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


def _look(status: str, name: str | None = None) -> tuple[str, str]:
    """(colour key, label) for a check result: an absent-file `info` stays grey with its own word, any
    other `info` looks exactly like OK."""
    if status == "info":
        return ("info", _ABSENT[name]) if name in _ABSENT else ("pass", _LABEL["pass"])
    return status, _LABEL[status]


def _badge(status: str, name: str | None = None) -> str:
    key, label = _look(status, name)
    ink = "#1a1f24" if key == "warn" else "#fff"     # white on amber is 3.5:1; dark text is 4.8:1
    return (f'<span style="background:{_COLOR[key]};color:{ink};border-radius:4px;'
            f'padding:1px 7px;font-size:11px;font-weight:600;white-space:nowrap">{label}</span>')


def _check_row(check) -> str:
    what = advice(check)
    key, _ = _look(check.status, check.name)
    todo = (f'<div style="margin:2px 0 0 0;font-weight:600;color:{_TEXT[key]}">{_esc(what)}</div>'
            if what else "")
    # The measurements of a check that passed are hidden until "Show measurements" is pressed: they
    # are for whoever maintains the rig, and on a passing row they only bury the rows that need a look.
    quiet = " okd" if key == "pass" else ""
    return (f'<div class="chk" data-status="{check.status}" style="padding:5px 0;border-top:1px solid #eef1f4">'
            f'<div style="display:flex;gap:10px;align-items:baseline">{_badge(check.status, check.name)}'
            f'<span style="font-weight:600">{_esc(TITLE.get(check.name, check.name))}</span></div>'
            f'<div style="margin-left:4px">{todo}'
            f'<div class="det{quiet}" style="color:{_MUTED};font-size:12px">{_esc(check.detail)}</div></div></div>')


def _dead_max(cham) -> float | None:
    """The song-tracking score below which a microphone is a problem, as the check recorded it."""
    for c in cham.checks:
        if c.name == "mic_liveness" and isinstance((c.data or {}).get("dead_max"), (int, float)):
            return float(c.data["dead_max"])
    return None


def _cham_anchor(i: int, side: str) -> str:
    return f"rec{i}-{side}"


def _chamber_card(i: int, rec, cham) -> str:
    rows = "".join(_check_row(c) for c in cham.checks)
    grid = (mic_state_grid_html(mic_states(cham), dead_max=_dead_max(cham))
            if any(c.name != "reconstruct" for c in cham.checks) else "")
    return (f'<div class="cham" id="{_cham_anchor(i, cham.side)}" data-status="{cham.worst}" '
            f'style="border-left:4px solid {_COLOR[cham.worst]};background:#fafbfc;'
            f'margin:10px 0 10px 8px;padding:8px 12px;border-radius:5px">'
            f'<div style="font-weight:700;margin-bottom:6px">{_esc(chamber_label(rec, cham))} '
            f'{_badge(cham.worst)}</div>'
            f'<div style="display:flex;flex-wrap:wrap;gap:8px"><div>{grid}</div>'
            f'<div style="flex:1;min-width:260px">{rows}</div></div></div>')


def _anchor(i: int) -> str:
    return f"rec{i}"


def _recording_card(i: int, rec, root: str = "") -> str:
    geno = f" · {_esc(rec.genotype)}" if rec.genotype else ""
    if rec.hardware_only:
        geno += ' <span style="font-weight:400;font-size:13px">· hardware checks only</span>'
    pair_rows = "".join(_check_row(c) for c in rec.checks)
    chambers = "".join(_chamber_card(i, rec, ch) for ch in rec.chambers)
    # `unchecked` opens too: a chamber nobody tested is exactly what a reader must not scroll past.
    open_attr = " open" if rec.worst in ("unchecked", "warn", "fail") else ""
    folder = ("" if not rec.folder or rec.folder == root else
              f'<div style="color:{_MUTED};font-size:12px;margin:2px 0 6px">{_esc(rec.folder)}</div>')
    if rec.hardware_only:
        folder += (f'<div style="color:{_MUTED};font-size:12px;margin:2px 0 6px">Hardware checks only: '
                   f'{_esc(rec.hardware_only)}. No song check runs and no song-dependent detail is '
                   'shown.</div>')
    return (f'<details id="{_anchor(i)}" class="rec" data-status="{rec.worst}"{open_attr} '
            f'style="border:1px solid #dde2e8;border-left:6px solid {_COLOR[rec.worst]};'
            f'background:{_BG[rec.worst]};border-radius:6px;padding:4px 16px 12px;margin:14px 0">'
            f'<summary style="cursor:pointer;font-weight:700;font-size:15px;padding:9px 0">'
            f'<h3 style="display:inline;font-size:inherit;margin:0">{_esc(rec.session)}{geno}</h3> '
            f'{_badge(rec.worst)}</summary>'
            f'{folder}'
            f'<button type="button" class="qcbtn small" aria-pressed="false" onclick="qcMeas(this)">'
            f'Show measurements</button>'
            f'<div style="background:#fff;border-radius:5px;padding:2px 10px;margin-top:6px">{pair_rows}</div>'
            f'{chambers}'
            f'<a href="#overview" style="font-size:13px">↑ Back to overview</a></details>')


def _cell(status: str | None, text: str = "", name: str | None = None) -> str:
    if status is None:
        return f'<td style="color:{_MUTED};text-align:center">—</td>'
    key, label = _look(status, name)
    return (f'<td style="text-align:center"><span title="{_esc(text)}" style="display:inline-block;'
            f'min-width:64px;background:{_BG[key]};color:{_TEXT[key]};border:1px solid {_COLOR[key]};'
            f'border-radius:4px;padding:2px 6px;font-size:12px;font-weight:600">{label}</span></td>')


_RANK = {"pass": 0, "info": 0, "unchecked": 1, "warn": 2, "fail": 3}


def _overview(report: QCReport, links: bool = True) -> str:
    """One row per recording: the pair-level checks and each chamber's verdict, coloured.

    `links=False` for the app, whose recordings are not anchors on the page."""
    if not report.recordings:
        return ""
    head = ('<thead><tr><th scope="col" style="text-align:left">Recording</th><th scope="col">Files read</th>'
            '<th scope="col">Length</th><th scope="col">Boards</th><th scope="col">Video frames</th>'
            '<th scope="col">Left chamber</th><th scope="col">Right chamber</th></tr></thead>')
    body = ""
    for i, rec in enumerate(report.recordings):
        by = {c.name: c for c in rec.checks}
        cham = {ch.side: ch for ch in rec.chambers}

        def pair(name, by=by):
            c = by.get(name)
            return _cell(c.status, c.detail, name) if c else _cell(None)

        def boards(by=by):
            # One column for both board checks: a technician cannot tell "in sync" from "in step",
            # and either going wrong means the same thing to them. The worse one is shown.
            got = [by[n] for n in ("board_sync", "board_continuity") if n in by]
            if not got:
                return _cell(None)
            worst = max(got, key=lambda c: _RANK[c.status])
            return _cell(worst.status, " | ".join(f"{TITLE.get(c.name, c.name)}: {c.detail}" for c in got))

        def side(s, cham=cham, i=i):
            ch = cham.get(s)
            if not ch:
                return _cell(None)
            cell = _cell(ch.worst)
            return cell.replace("<span ", f'<a href="#{_cham_anchor(i, s)}" style="text-decoration:none">'
                                "<span ", 1).replace("</span></td>", "</span></a></td>") if links else cell

        name = (f'<a href="#{_anchor(i)}" style="color:#1a1f24">{_esc(rec.session)}</a>' if links
                else _esc(rec.session))
        body += (f'<tr data-status="{rec.worst}"><th scope="row" style="text-align:left;font-weight:400">'
                 f'{name}</th>'
                 f'{pair("read_and_channel_order")}{pair("recording_length")}{boards()}'
                 f'{pair("video_frames")}{side("left")}{side("right")}</tr>')
    return (f'<h2 id="overview" style="font-size:16px;margin:22px 0 6px">Overview</h2>'
            f'<div style="overflow-x:auto;-webkit-overflow-scrolling:touch">'
            f'<table style="border-collapse:collapse;width:100%;font-size:13px" class="ov">{head}'
            f'<tbody>{body}</tbody></table></div>')


def _todo(report: QCReport, links: bool = True) -> str:
    """Every action in plain words, each naming its recording and chamber and the measured facts:
    first what to fix or check before recording again, then what could not be tested this time.

    `links=False` for the app, whose recordings are not anchors on the page."""
    items: list[tuple[int, str, str, str]] = []
    rank = {"fail": 0, "warn": 1, "unchecked": 2}

    def place(i, rec, ch=None):
        label = _esc(rec.session)
        if ch is not None:
            label += f" · {_esc(chamber_label(rec, ch))}"
        target = _cham_anchor(i, ch.side) if ch is not None else _anchor(i)
        return f'<a href="#{target}">{label}</a>' if links else label

    def fact(c):
        return f' — <span style="color:{_MUTED}">{_esc(c.detail)}</span>' if c.detail else ""

    for i, rec in enumerate(report.recordings):
        for c in rec.checks:
            a = advice(c)
            if a and c.status in rank:
                items.append((rank[c.status], c.status, place(i, rec) + fact(c), a))
        for ch in rec.chambers:
            for c in ch.checks:
                a = advice(c)
                if a and c.status in rank:
                    items.append((rank[c.status], c.status, place(i, rec, ch) + fact(c), a))
    for s in report.unpaired_sessions:
        items.append((1, "warn", _esc(s), ("Only one of the two board files is here (still recording, "
                      "or not copied yet). Copy the missing file and run QC again; without it neither "
                      "chamber can be checked.")))
    for s in report.still_writing:
        items.append((2, "unchecked", _esc(s),
                      "Still being written. Run QC again once the recording has finished."))
    if not items:
        return ('<h2 style="font-size:16px;margin:22px 0 6px">What to do</h2>'
                '<p style="margin:0">Nothing. You can record again.</p>')
    # The same advice for several places is said once, with every place it applies: a list that
    # repeats one sentence five times buries the one line that is different.
    grouped: dict[tuple[int, str, str], list[str]] = {}
    for r, st, where, text in items:
        grouped.setdefault((r, st, text), []).append(where)

    def lis(keep):
        return "".join(f'<li style="margin:8px 0">{_badge(st)} {_esc(text)}<br>'
                       f'<span style="font-size:12.5px">{"<br>".join(wheres)}</span></li>'
                       for (r, st, text), wheres in sorted(grouped.items(), key=lambda kv: kv[0][0])
                       if keep(r))
    act, untested = lis(lambda r: r < 2), lis(lambda r: r >= 2)
    out = '<h2 style="font-size:16px;margin:22px 0 6px">What to do</h2>'
    if act:
        out += ('<h3 style="font-size:14px;margin:10px 0 2px">Fix or check before you record again</h3>'
                f'<ul style="list-style:none;padding-left:0;margin:0">{act}</ul>')
    if untested:
        out += ('<h3 style="font-size:14px;margin:12px 0 2px">Could not be tested this time</h3>'
                f'<ul style="list-style:none;padding-left:0;margin:0">{untested}</ul>')
    return out


def _tiles(report: QCReport) -> str:
    counts = {"pass": 0, "warn": 0, "fail": 0, "unchecked": 0}
    for r in report.recordings:
        counts["pass" if r.worst in ("pass", "info") else r.worst] += 1
    tiles = [("Recordings checked", report.n_recordings, "#1a1f24"),
             ("OK", counts["pass"], _TEXT["pass"]),
             ("Need a look", counts["warn"], _TEXT["warn"]),
             ("Problem", counts["fail"], _TEXT["fail"]),
             ("Not fully tested", counts["unchecked"], _TEXT["unchecked"])]
    if report.unpaired_sessions:
        tiles.append(("Missing a board file", len(report.unpaired_sessions), _TEXT["warn"]))
    if report.still_writing:
        tiles.append(("Still being written", len(report.still_writing), _TEXT["unchecked"]))
    return ('<div style="display:flex;flex-wrap:wrap;gap:8px;margin:10px 0">' + "".join(
        f'<div style="border:1px solid #dde2e8;border-radius:6px;padding:8px 14px;min-width:96px;'
        f'background:#fff"><div style="font-size:22px;font-weight:700;color:{col}">{n}</div>'
        f'<div style="font-size:12px;color:{_MUTED}">{label}</div></div>' for label, n, col in tiles) + "</div>"
        f'<div style="font-size:12.5px;color:{_MUTED};margin:0 0 6px">{_badge("pass")} fine &nbsp; '
        f'{_badge("warn")} needs a look &nbsp; {_badge("fail")} cannot be used as is &nbsp; '
        f'{_badge("unchecked")} could not be checked, not a pass</div>')


def _not_checked(report: QCReport) -> str:
    blocks = []
    for title, items, status in (("Missing a board file (not checked)", report.unpaired_sessions, "warn"),
                                 ("Still being written (not checked)", report.still_writing, "unchecked")):
        if items:
            lis = "".join(f"<li>{_esc(x)}</li>" for x in items)
            blocks.append(f'<div style="margin:8px 0;padding:8px 12px;border-left:4px solid {_COLOR[status]};'
                          f'background:{_BG[status]};border-radius:4px"><b>{title}</b>'
                          f'<ul style="margin:4px 0 0 0">{lis}</ul></div>')
    return "".join(blocks)


def _morning_card(i: int, m) -> str:
    """One control-folder recording: its camera timestamp check, then one block per camera."""
    rows = "".join(_check_row(c) for c in m.checks)
    cams = "".join(
        f'<div class="cham" data-status="{cam.worst}" style="border-left:4px solid {_COLOR[cam.worst]};'
        f'background:#fafbfc;margin:10px 0 10px 8px;padding:8px 12px;border-radius:5px">'
        f'<div style="font-weight:700;margin-bottom:6px">{_esc(camera_label(cam))}'
        + (f' · <span style="font-weight:400">{_esc(cam.file)}</span>' if cam.file else "")
        + f' {_badge(cam.worst)}</div>{"".join(_check_row(c) for c in cam.checks)}</div>'
        for cam in m.cameras)
    folder = (f'<div style="color:{_MUTED};font-size:12px;margin:2px 0 6px">{_esc(m.folder)}</div>' if m.folder
              else "")
    if m.folder_hidden:
        folder += (f'<div style="color:{_MUTED};font-size:12px;margin:2px 0 6px">The folder path is not shown: '
                   f'{_esc(m.folder_hidden)}.</div>')
    open_attr = " open" if m.worst in ("unchecked", "warn", "fail") else ""
    return (f'<details id="morning{i}" class="mrec" data-status="{m.worst}"{open_attr} '
            f'style="border:1px solid #dde2e8;border-left:6px solid {_COLOR[m.worst]};'
            f'background:{_BG[m.worst]};border-radius:6px;padding:4px 16px 12px;margin:14px 0">'
            f'<summary style="cursor:pointer;font-weight:700;font-size:15px;padding:9px 0">'
            f'<h3 style="display:inline;font-size:inherit;margin:0">{_esc(m.session)}</h3> '
            f'{_badge(m.worst)}</summary>{folder}'
            f'<button type="button" class="qcbtn small" aria-pressed="false" onclick="qcMeas(this)">'
            f'Show measurements</button>'
            f'<div style="background:#fff;border-radius:5px;padding:2px 10px;margin-top:6px">{rows}</div>'
            f'{cams}</details>')


def _morning_todo(report: QCReport) -> str:
    """The morning section's to-do: each camera finding that needs action or was not tested, once per
    piece of advice, with every place it applies."""
    rank = {"fail": 0, "warn": 1, "unchecked": 2}
    grouped: dict[tuple[int, str, str], list[str]] = {}
    for m in report.morning:
        places = [(_esc(m.session), c) for c in m.checks]
        places += [(f"{_esc(m.session)} · {_esc(camera_label(cam))}", c) for cam in m.cameras for c in cam.checks]
        for where, c in places:
            a = advice(c)
            if a and c.status in rank:
                grouped.setdefault((rank[c.status], c.status, a), []).append(
                    where + (f' — <span style="color:{_MUTED}">{_esc(c.detail)}</span>' if c.detail else ""))
    for s in report.morning_still_writing:
        grouped.setdefault((2, "unchecked", "Still being written. Run QC again once the recording has finished."),
                           []).append(_esc(s))
    for s in report.morning_not_checked:
        grouped.setdefault((1, "warn", ("A movie in the control folder has no board file of its session beside "
                            "it, so it was not checked. Copy the recording's other files, or move the movie "
                            "out of the control folder.")), []).append(_esc(s))
    if not grouped:
        return ""
    lis = "".join(f'<li style="margin:8px 0">{_badge(st)} {_esc(text)}<br>'
                  f'<span style="font-size:12.5px">{"<br>".join(wheres)}</span></li>'
                  for (r, st, text), wheres in sorted(grouped.items(), key=lambda kv: kv[0][0]))
    return ('<h3 style="font-size:14px;margin:10px 0 2px">What to do about the cameras</h3>'
            f'<ul style="list-style:none;padding-left:0;margin:0">{lis}</ul>')


def morning_section_html(report: QCReport) -> str:
    """The morning camera check: its own verdict, its to-do list and a card per control recording; ""
    when the run held no control recording."""
    gate = report.morning_gate
    if gate is None:
        return ""
    cards = "".join(_morning_card(i, m) for i, m in enumerate(report.morning))
    return (f'<h2 id="morning" style="font-size:16px;margin:22px 0 6px">Morning camera check</h2>'
            f'<div style="font-size:12.5px;color:{_MUTED}">Recordings in a no-fly control folder. Only the '
            'cameras are checked here, and this verdict is separate from the fly recordings below.</div>'
            f'<div style="margin:10px 0;padding:12px 16px;border-radius:6px;background:{_BG[gate]};'
            f'border:1px solid {_COLOR[gate]}"><div style="font-size:15px;font-weight:700">{_badge(gate)} '
            f'&nbsp;{_esc(morning_headline(report))}</div></div>'
            f'{_morning_todo(report)}{cards}')


def _fly_banner(report: QCReport) -> str:
    """The fly recordings' verdict, tiles and to-do list. A morning-only run (`QCReport.morning_only`) shows
    one neutral grey line instead: no fly recording is normal for a morning check."""
    if report.morning_only:
        return (f'<div class="nofly" style="margin:14px 0;padding:12px 16px;border-radius:6px;background:{_BG["info"]};'
                f'border:1px solid {_COLOR["info"]}"><div style="font-size:16px;font-weight:700">'
                f'<span style="background:{_COLOR["info"]};color:#fff;border-radius:4px;padding:1px 7px;'
                f'font-size:11px;font-weight:600">NO FLY RECORDINGS</span> &nbsp;{_esc(headline(report))}</div></div>')
    gate = report.gate
    return (f'<div style="margin:14px 0;padding:12px 16px;border-radius:6px;background:{_BG[gate]};'
            f'border:1px solid {_COLOR[gate]}">'
            f'<div style="font-size:16px;font-weight:700">{_badge(gate)} &nbsp;{_esc(headline(report))}</div>'
            f'</div>{_tiles(report)}{_todo(report)}')


def render_html(report: QCReport) -> str:
    """Return the full self-contained HTML page for a `QCReport`."""
    cards = "".join(_recording_card(i, r, report.root) for i, r in enumerate(report.recordings))
    has_issues = any(r.worst in ("unchecked", "warn", "fail") for r in report.recordings)
    filters = ('<div style="margin:12px 0">'
               '<button type="button" id="btn-all" aria-pressed="true" onclick="qcFilter(false)" '
               'class="qcbtn active">Show all recordings</button>'
               '<button type="button" id="btn-issues" aria-pressed="false" onclick="qcFilter(true)" '
               'class="qcbtn">Show only recordings that need attention</button></div>'
               ) if has_issues else ""
    build = (f"app build {report.app_build}" if report.app_build
             else f"commit {report.git_commit}" + (" (uncommitted changes)" if report.git_dirty else ""))
    shas = " · ".join(f"{k} {v}" for k, v in {"rig": report.rig_config_sha, **report.config_shas}.items())
    finder = "" if report.run_finder else " · song checks turned OFF"
    if report.video_decoder:
        finder += (f" · movie decoder OpenCV {report.video_decoder.get('opencv')} "
                   f"({report.video_decoder.get('ffmpeg')})")
    short = Path(str(report.root)).name or str(report.root)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Recording QC — {_esc(short)}</title>
<style>
body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;max-width:980px;margin:24px auto;
padding:0 16px;color:#1a1f24;line-height:1.45;background:#fff}}
summary::-webkit-details-marker{{display:none}}
summary{{list-style:none}}
summary::before{{content:"▸ ";color:{_MUTED}}}
details[open]>summary::before{{content:"▾ "}}
a{{color:#2b6cb0}}
.ov th{{font-size:12px;color:{_MUTED};font-weight:600;padding:4px 6px;border-bottom:1px solid #dde2e8}}
.ov td,.ov tbody th{{padding:4px 6px;border-bottom:1px solid #f0f2f5}}
.ov tbody th{{position:sticky;left:0;background:#fff;color:#1a1f24;font-size:13px}}
.qcbtn{{border:1px solid #cfd6de;background:#fff;border-radius:5px;padding:4px 12px;margin:0 6px 6px 0;
cursor:pointer;font-size:13px}}
.qcbtn.small{{font-size:12px;padding:2px 10px}}
.qcbtn:hover{{background:#f2f5f8}}
.qcbtn.active{{background:#e3ecf5;border-color:#5f97c9;font-weight:600}}
@media (pointer:coarse){{.qcbtn{{min-height:44px;padding:10px 16px}}}}
.okd{{display:none}}
details.rec.showm .okd,details.mrec.showm .okd{{display:block}}
body.issues-only details.rec[data-status="pass"],body.issues-only details.rec[data-status="info"],
body.issues-only .ov tr[data-status="pass"],body.issues-only .ov tr[data-status="info"],
body.issues-only .cham[data-status="pass"],body.issues-only .cham[data-status="info"],
body.issues-only .chk[data-status="pass"],body.issues-only .chk[data-status="info"]{{display:none}}
@media print{{.qcbtn{{display:none}} details{{break-inside:avoid}} .okd{{display:block}}}}
</style>
<script>
function qcFilter(issues){{
  document.body.classList.toggle('issues-only', issues);
  for (const [id, on] of [['btn-all', !issues], ['btn-issues', issues]]) {{
    const b = document.getElementById(id); if (!b) continue;
    b.classList.toggle('active', on); b.setAttribute('aria-pressed', on ? 'true' : 'false');
  }}
}}
function qcMeas(btn){{
  const d = btn.closest('details'); const on = !d.classList.contains('showm');
  d.classList.toggle('showm', on); btn.setAttribute('aria-pressed', on ? 'true' : 'false');
  btn.textContent = on ? 'Hide measurements' : 'Show measurements';
}}
// A link to a recording or chamber opens it, even when it is folded or hidden by the filter.
function qcOpen(){{
  const t = document.getElementById(decodeURIComponent(location.hash.slice(1))); if (!t) return;
  const d = t.closest('details'); if (d) d.open = true;
  if (t.offsetParent === null) qcFilter(false);
  t.scrollIntoView();
}}
addEventListener('hashchange', qcOpen); addEventListener('DOMContentLoaded', qcOpen);
</script></head>
<body>
<h1 style="margin-bottom:2px">Recording QC</h1>
<div style="color:{_MUTED};font-size:13px">{_esc(report.root)} · {_esc(report.generated_utc[:16].replace("T", " "))} UTC</div>
{morning_section_html(report)}
{'<h2 style="font-size:16px;margin:22px 0 6px">Fly recordings</h2>' if report.morning_gate else ''}
{_fly_banner(report)}
{_not_checked(report)}
{filters}
{_overview(report)}
{'' if report.morning_only else '<h2 style="font-size:16px;margin:22px 0 6px">Details per recording</h2>'}
{cards or ('' if report.morning_only else f'<p style="color:{_MUTED}">No recording was checked.</p>')}
<div style="color:{_MUTED};font-size:11px;margin-top:28px;border-top:1px solid #eef1f4;padding-top:8px">
Generated {_esc(report.generated_utc)} · {_esc(build)} · configs: {_esc(shas)}{finder}
</div>
</body></html>"""


# Public names for the pieces the app shows on its own page, so both read the same markup.
overview_html = _overview
todo_html = _todo
tiles_html = _tiles
not_checked_html = _not_checked
badge_html = _badge


def write_html_report(report: QCReport, path: str | Path) -> Path:
    """Write the HTML report to `path` and return it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(report), encoding="utf-8")
    return path


def write_json_report(report: QCReport, path: str | Path) -> Path:
    """Write the machine-readable report (with the overall `gate`) to `path` and return it.

    `gate` is `pass`/`unchecked`/`warn`/`fail`. `unchecked` means at least one chamber or file was not
    tested -- it is not a pass. `morning_gate` is the morning camera check's verdict in the same words,
    or null when the run held no control-folder recording; it never changes `gate`.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(report)
    payload["gate"] = report.gate
    payload["morning_gate"] = report.morning_gate
    payload["morning_only"] = report.morning_only
    # allow_nan=False: Python's default emits a bare `NaN`, which is NOT valid JSON, so a single
    # non-finite value would silently produce a report no strict reader (JSON.parse, jq, serde) can
    # load. Fail loud here instead.
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return path


def save_reports(report: QCReport, folder: str | Path) -> Path:
    """Write report.html and report.json into `<folder>/qc_report_<UTC date-time>/` and return that folder.

    The time stamp keeps every run: a second run never overwrites the first one's report.
    """
    stamp = report.generated_utc[:19].replace(":", "").replace("-", "").replace("T", "_")
    out = Path(folder) / f"qc_report_{stamp}"
    write_html_report(report, out / "report.html")
    write_json_report(report, out / "report.json")
    return out
