"""Command-line front-end for recording QC: `recording-qc <recordings-folder> [--out DIR]`.

Runs the check battery over a folder of DAQ recordings, writes an HTML report and a JSON gate, and
prints a one-line-per-recording summary.

ONLY `fail` EXITS NON-ZERO. `warn` and `unchecked` both exit 0, so a script branching on `$?` alone
does not stop for either — and `--no-finder` gates every run `unchecked`, because the one check that
can see a microphone which is unplugged but still carries a normal electrical level did not run. A
caller that must not proceed on an uncertified corpus reads `gate` out of the JSON report rather than
the exit code; the exit code separates "this run found a defect" from "this run is not a clean bill of
health", and only the first is fatal.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from recording_qc.qc.checks import run_qc
from recording_qc.qc.explain import TITLE, advice, chamber_label, headline
from recording_qc.qc.report import save_reports, write_html_report, write_json_report

_MARK = {"pass": "OK  ", "info": "OK  ", "unchecked": "----", "warn": "WARN", "fail": "FAIL"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="recording-qc",
        description="Check raw DAQ recordings for integrity and report issues before DAS inference.")
    ap.add_argument("recordings", help="folder of DAQ recordings (searched recursively for *_daq.h5 pairs)")
    ap.add_argument("--out", default=None,
                    help="output folder for report.html + report.json (default: a new "
                         "qc_report_<date-time> folder in the current directory, so a run never "
                         "overwrites an earlier report)")
    ap.add_argument("--no-finder", action="store_true",
                    help="skip both per-chamber song checks -- song_present (which runs the finder) "
                         "and mic_liveness (which does not, but shares the flag because both need a "
                         "chamber that actually sang). Faster, but mic_liveness is the only check "
                         "that catches a disconnected microphone: it reads a normal electrical "
                         "level, so dead_mic passes it")
    args = ap.parse_args(argv)

    report = run_qc(args.recordings, run_finder=not args.no_finder)
    if args.out is None:
        out = save_reports(report, Path.cwd())
        html, js = out / "report.html", out / "report.json"
    else:
        out = Path(args.out)
        html = write_html_report(report, out / "report.html")
        js = write_json_report(report, out / "report.json")

    for rec in report.recordings:
        print(f"  [{_MARK[rec.worst]}] {rec.session}"
              + (f"  ({rec.genotype})" if rec.genotype else "")
              + (f"  [hardware checks only: {rec.hardware_only}]" if rec.hardware_only else ""))
        for where, c in ([("", c) for c in rec.checks]
                         + [(f"{chamber_label(rec, ch)}: ", c) for ch in rec.chambers for c in ch.checks]):
            # `unchecked` printed too, or a skipped check is invisible on the terminal path.
            if c.status in ("unchecked", "warn", "fail"):
                print(f"           {_MARK[c.status]}  {where}{TITLE.get(c.name, c.name)} — {c.detail}")
                what = advice(c)
                if what:
                    print(f"                 -> {what}")
    for s in report.unpaired_sessions:
        print(f"  [WARN] {s}: only one of the two board files is here — not checked")
    for s in report.still_writing:
        print(f"  [----] {s}: still being written — run QC again when it has finished")
    for s in report.skipped_controls:
        print(f"  [skip] {s}: no-fly control folder")

    print(f"\n{headline(report)}")
    print(f"Gate: {report.gate.upper()}  ({report.n_recordings} recording(s) checked)")
    print(f"Report: {html}\n        {js}")
    if report.gate == "fail":
        return 1
    if report.gate == "unchecked":
        # Said on the TERMINAL path too, not only in the HTML: the exit code and a clean run's are
        # identical, which is exactly what this status exists to make visible.
        why = ("the song checks were turned off (--no-finder)" if not report.run_finder
               else "some chambers had too little song to test their microphones, or a file was still "
                    "being written")
        print(f"\nNOT FULLY TESTED: {why}. This is not a pass.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
