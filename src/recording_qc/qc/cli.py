"""Command-line front-end for recording QC: `recording-qc <recordings-folder> [--out DIR]`.

Runs the check battery over a folder of DAQ recordings, writes an HTML report and a JSON gate, and
prints a one-line-per-recording summary. Recordings in a no-fly control folder get the morning camera
check, printed in its own section with its own verdict (`morning_gate`).

THE EXIT CODE IS 1 WHEN EITHER VERDICT IS `fail`: the fly recordings' `gate` or the morning camera
check's `morning_gate`. Otherwise it is 0. A morning-only run (no fly pair, no lone board file, no fly
recording still being written, and at least one control recording) follows `morning_gate` alone: its
`gate` reads `fail` because there is no fly recording to certify, which is normal for a morning check.

ONLY `fail` EXITS NON-ZERO. `warn` and `unchecked` both exit 0, so a script branching on `$?` alone
does not stop for either — and `--no-finder` gates every run `unchecked`, because the one check that
can see a microphone which is unplugged but still carries a normal electrical level did not run. A
caller that must not proceed on an uncertified corpus reads `gate` (and `morning_gate`) out of the
JSON report rather than the exit code; the exit code separates "this run found a defect" from "this run is not a clean bill of
health", and only the first is fatal.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from recording_qc.qc.checks import run_qc
from recording_qc.qc.explain import (
    TITLE,
    advice,
    camera_label,
    chamber_label,
    headline,
    morning_headline,
)
from recording_qc.qc.report import save_reports, write_html_report, write_json_report

_MARK = {"pass": "OK  ", "info": "OK  ", "unchecked": "----", "warn": "WARN", "fail": "FAIL"}
_EXIT_RULE = ("Exit code: 1 when the fly recordings' verdict (gate) or the morning camera check's verdict "
              "(morning_gate) is fail (PROBLEM); otherwise 0. A run with only control recordings and no fly "
              "item at all follows morning_gate alone. CHECK and NOT TESTED exit 0, so a script that "
              "must stop on them reads gate and morning_gate from report.json.")


def exit_code(report) -> int:
    """1 when `gate` or `morning_gate` is `fail`, else 0; for a morning-only run (`morning_only`), 1 only
    when `morning_gate` is `fail`."""
    if report.morning_only:
        return 1 if report.morning_gate == "fail" else 0
    return 1 if "fail" in (report.gate, report.morning_gate) else 0


def _print_findings(rows) -> None:
    for where, c in rows:
        # `unchecked` printed too, or a skipped check is invisible on the terminal path.
        if c.status in ("unchecked", "warn", "fail"):
            print(f"           {_MARK[c.status]}  {where}{TITLE.get(c.name, c.name)} — {c.detail}")
            what = advice(c)
            if what:
                print(f"                 -> {what}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="recording-qc",
        description="Check raw DAQ recordings for integrity and report issues before DAS inference. "
                    "Recordings in a no-fly control folder get the morning camera check instead.",
        epilog=_EXIT_RULE)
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
        _print_findings([("", c) for c in rec.checks]
                        + [(f"{chamber_label(rec, ch)}: ", c) for ch in rec.chambers for c in ch.checks])
    for s in report.unpaired_sessions:
        print(f"  [WARN] {s}: only one of the two board files is here — not checked")
    for s in report.still_writing:
        print(f"  [----] {s}: still being written — run QC again when it has finished")
    if report.morning_gate is not None:
        print("\nMorning camera check (no-fly control recordings):")
        for m in report.morning:
            print(f"  [{_MARK[m.worst]}] {m.session}"
                  + (f"  [folder not shown: {m.folder_hidden}]" if m.folder_hidden else ""))
            _print_findings([("", c) for c in m.checks]
                            + [(f"{camera_label(cam)}: ", c) for cam in m.cameras for c in cam.checks])
        for s in report.morning_still_writing:
            print(f"  [----] {s}: still being written — run QC again when it has finished")
        for s in report.morning_not_checked:
            print(f"  [WARN] {s} — not checked")
        print(f"{morning_headline(report)}")
        print(f"Morning gate: {report.morning_gate.upper()}")

    print(f"\n{headline(report)}")
    if report.morning_only:
        print("Fly recordings: none (report.json gate reads fail: nothing to certify)")
    else:
        print(f"Gate: {report.gate.upper()}  ({report.n_recordings} recording(s) checked)")
    print(f"Report: {html}\n        {js}")
    if exit_code(report):
        return 1
    if report.gate == "unchecked" and not report.morning_only:
        # Said on the TERMINAL path too, not only in the HTML: the exit code and a clean run's are
        # identical, which is exactly what this status exists to make visible.
        why = ("the song checks were turned off (--no-finder)" if not report.run_finder
               else "some chambers had too little song to test their microphones, or a file was still "
                    "being written")
        print(f"\nNOT FULLY TESTED: {why}. This is not a pass.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
