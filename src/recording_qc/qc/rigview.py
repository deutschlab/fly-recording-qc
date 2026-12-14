"""Draw the current rig wiring — chambers, DAQ boards, and the left/right mic map — as HTML.

Everything here reads `configs/rig.yaml` through `rig.mic_positions`, so the picture always matches the
wiring the pipeline actually uses. Used by the app to show lab members how a chamber is put together.
"""

from __future__ import annotations

from ..rig import load_rig_config, mic_positions

# One colour per DAQ board, so you can see at a glance that a chamber's mics come from both.
_DAQ_BG = {1: "#eadcf2", 2: "#d8e8f5"}
_DAQ_BORDER = {1: "#a97fc4", 2: "#5f97c9"}

# The 3x3 microphone tile, top row to bottom row.
_LAYOUT = [["UL", "UC", "UR"], ["ML", "MC", "MR"], ["DL", "DC", "DR"]]


def _grid(side: str, rig: dict) -> str:
    """A 3x3 grid for one chamber: each cell is a mic position and the DAQ board:column feeding it."""
    pos = {name: (daq, col) for name, daq, col in mic_positions(side, rig)}
    rows = ""
    for row in _LAYOUT:
        cells = ""
        for name in row:
            daq, col = pos[name]
            cells += (f'<td style="background:{_DAQ_BG[daq]};border:1px solid {_DAQ_BORDER[daq]};'
                      f'border-radius:6px;padding:8px 6px;text-align:center;min-width:58px">'
                      f'<b>{name}</b><br><span style="font-size:11px;color:#555">DAQ{daq}·col{col}</span></td>')
        rows += f"<tr>{cells}</tr>"
    setups = "1, 3, 5" if side == "left" else "2, 4, 6"
    return (f'<div><div style="font-weight:700;margin-bottom:6px">'
            f'{side.capitalize()} chamber <span style="color:#5f6b7a;font-weight:400">'
            f'(setups {setups})</span></div>'
            f'<table style="border-spacing:5px">{rows}</table></div>')


def rig_explainer_html(rig: dict | None = None) -> str:
    """A self-contained HTML block: a short explanation plus the left and right chamber mic maps."""
    rig = rig or load_rig_config()
    left, right = _grid("left", rig), _grid("right", rig)
    return f"""<div style="font-family:-apple-system,Segoe UI,Roboto,sans-serif;color:#1a1f24;
line-height:1.5;font-size:13px">
<p style="margin-top:0">A recording is <b>one DAQ pair</b> — two board files, <code>..._daq.h5</code>
(DAQ 1) and <code>..._2_daq.h5</code> (DAQ 2). Each pair records <b>two chambers at once</b>: the
<b>left</b> chamber (odd setups 1, 3, 5) and the <b>right</b> chamber (even setups 2, 4, 6).</p>
<p>Each chamber has <b>9 microphones in a 3&times;3 grid</b>. The nine mics are split across
<b>both</b> DAQ boards on purpose, so that each board's electrical noise cannot line up and look like
song. Because of that split, reconstructing one chamber needs <b>both</b> files — neither board on its
own is a whole chamber.</p>
<p style="margin-bottom:14px">Computer 1 &rarr; setups 1 &amp; 2 &nbsp;·&nbsp; Computer 2 &rarr; setups
3 &amp; 4 &nbsp;·&nbsp; Computer 3 &rarr; setups 5 &amp; 6.</p>
<div style="display:flex;gap:28px;flex-wrap:wrap">{left}{right}</div>
<div style="margin-top:12px;font-size:12px;color:#5f6b7a">
<span style="background:{_DAQ_BG[1]};border:1px solid {_DAQ_BORDER[1]};border-radius:4px;padding:1px 8px">
DAQ 1</span>
&nbsp;<span style="background:{_DAQ_BG[2]};border:1px solid {_DAQ_BORDER[2]};border-radius:4px;
padding:1px 8px">DAQ 2</span>
&nbsp; Each cell is a mic position (UL = upper-left … DR = down-right) and the board·column it comes
from. The two chambers are mirror-wired: what DAQ 1 feeds on the left, DAQ 2 feeds on the right.</div>
</div>"""
