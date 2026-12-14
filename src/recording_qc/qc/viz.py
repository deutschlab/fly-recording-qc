"""Visualizations for QC: each chamber's microphones on the physical 3x3 layout, and their song tracking.

Everything is drawn from what the checks already computed (`explain.mic_states`, and the liveness
check's `corr_by_pos`), so nothing re-reads the audio. The HTML pieces are self-contained, so the same
markup serves the app and the saved report.
"""

from __future__ import annotations

import html as _html

# The 3x3 microphone tile, top row to bottom row.
_LAYOUT = [["UL", "UC", "UR"], ["ML", "MC", "MR"], ["DL", "DC", "DR"]]

# Fill, border and text colour per microphone verdict (see `explain.mic_states`).
STATE_COLORS = {
    "ok": ("#d4edda", "#2e7d32", "works"),
    "weak": ("#fff3cd", "#c77700", "check"),
    "bad": ("#f8d7da", "#c62828", "problem"),
    "unknown": ("#eef1f4", "#5f6b7a", "not tested"),
}


def mic_state_grid_html(states: dict[str, dict], title: str = "", dead_max: float | None = None) -> str:
    """A 3x3 grid of the chamber's microphones coloured by their combined verdict.

    Each cell shows the position, the song-tracking score when it was measured, and in small type why
    a microphone is red or amber. Positions with no finding are green. When every microphone carries
    the same note (e.g. none could be tested), it is said once under the grid instead of nine times.
    `dead_max` is the score below which a microphone is a problem, shown in the legend when given.
    """
    notes = {"; ".join(st["notes"]) for st in states.values() if st["notes"] and st["state"] != "ok"}
    shared = (next(iter(notes)) if len(notes) == 1 and len(states) == 9
              and all(st["notes"] and st["state"] != "ok" for st in states.values()) else None)
    rows = ""
    for row in _LAYOUT:
        cells = ""
        for pos in row:
            st = states.get(pos, {"state": "ok", "notes": [], "corr": None})
            bg, border, _ = STATE_COLORS[st["state"]]
            corr = st.get("corr")
            score = f'<div style="font-size:12px;color:#333">{corr:.2f}</div>' if isinstance(corr, float) else ""
            ink = {"weak": "#945a00"}.get(st["state"], border)    # amber text needs the darker shade
            note = (f'<div style="font-size:10.5px;color:{ink};line-height:1.2;margin-top:2px">'
                    f'{_html.escape("; ".join(st["notes"]))}</div>'
                    ) if st["notes"] and st["state"] != "ok" and shared is None else ""
            cells += (f'<td title="{_html.escape(pos)}" style="background:{bg};border:1.5px solid {border};'
                      f'border-radius:7px;padding:8px 6px;text-align:center;width:78px;height:58px;'
                      f'vertical-align:middle"><b>{pos}</b>{score}{note}</td>')
        rows += f"<tr>{cells}</tr>"
    legend = " ".join(
        f'<span style="display:inline-block;width:10px;height:10px;background:{bg};border:1px solid {bd};'
        f'border-radius:2px;margin:0 3px 0 8px;vertical-align:middle"></span>{label}'
        for bg, bd, label in STATE_COLORS.values())
    head = f'<div style="font-weight:600;font-size:13px;margin-bottom:4px">{_html.escape(title)}</div>' if title else ""
    return (f'<div style="font-family:-apple-system,Segoe UI,Roboto,sans-serif;display:inline-block;'
            f'margin:4px 18px 8px 0;vertical-align:top">{head}'
            f'<table style="border-spacing:5px">{rows}</table>'
            f'<div style="font-size:11px;color:#5f6b7a;margin-top:2px">{legend}</div>'
            + (f'<div style="font-size:11.5px;color:#1a1f24;margin-top:2px">All nine: '
               f'{_html.escape(shared)}</div>' if shared else "")
            + f'<div style="font-size:11px;color:#5f6b7a">number = how well the mic follows the song '
            f'(higher is better{"" if dead_max is None else f"; below {dead_max:g} is a problem"})</div></div>')


def mic_corr_figure(corr_by_pos: dict[str, float | None], dead_max: float, amber: float | None = None):
    """A horizontal bar chart of per-mic song-tracking correlation, with the dead-mic threshold line.

    A microphone whose score could not be computed (None) is drawn as an empty grey bar labelled
    "not scored", rather than dropped or crashing the page.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = [n for row in _LAYOUT for n in row if n in corr_by_pos]
    vals = [corr_by_pos[n] for n in order]

    def color(v):
        if v is None:
            return "#cfd6de"
        if v < dead_max:
            return "#c62828"
        return "#c77700" if amber is not None and v < amber else "#2e7d32"

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.barh(range(len(order)), [0.0 if v is None else v for v in vals], color=[color(v) for v in vals])
    for i, v in enumerate(vals):
        if v is None:
            ax.text(0.01, i, "not scored", va="center", fontsize=8, color="#5f6b7a")
    ax.axvline(dead_max, color="#888", ls="--", lw=1)
    ax.text(dead_max + 0.01, len(order) - 0.5, f"problem below {dead_max}", color="#888", fontsize=8,
            va="top")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("how well the mic follows the song")
    fig.tight_layout()
    return fig
