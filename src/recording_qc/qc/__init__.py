"""Recording QC: check raw DAQ recordings for integrity before DAS inference, and report the issues.

A teammate points this at a folder of their own DAQ recordings, runs it, and gets a report plus a
pass/unchecked/warn/fail gate. It reuses the same primitives the training pipeline uses (`recording_qc.rig`,
`recording_qc.recordings`, `recording_qc.song_finder`), so a recording that passes here is one the model
will read the same way. The module is the single source of truth; the command line and the app are two
front-ends over `run_qc`.
"""

from recording_qc.qc.checks import (
    CheckResult,
    QCReport,
    RecordingReport,
    Status,
    run_qc,
)
from recording_qc.qc.report import write_html_report, write_json_report

__all__ = [
    "CheckResult",
    "QCReport",
    "RecordingReport",
    "Status",
    "run_qc",
    "write_html_report",
    "write_json_report",
]
