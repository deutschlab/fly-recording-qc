# Recording QC

Recording QC checks a rig recording right after it is made and tells you what to fix before the next
recording. Point it at a folder of recordings, click **Run QC**, and you get a one-line verdict, a to-do
list and a saved report.

It reads recordings with the same code the song model uses, so a recording is read here exactly as the
model will read it.

## Run it on a rig computer (Windows, nothing to install)

Use a computer with at least 16 GB of memory, and not while that computer is recording. One 30-minute
recording takes about 50 s to check and peaks at about 6.7 GB of memory (measured on a Mac).

1. Signed in to GitHub, open **Actions → Build Recording QC app (Windows)**, pick the latest run with a
   green tick and download `RecordingQC-windows` under **Artifacts**. Each build is kept for 7 days. If
   there is none, click **Run workflow** and wait about 8 minutes.
2. Right-click the downloaded zip → **Properties** → tick **Unblock** → OK. Unzip it; inside is
   `RecordingQC-windows.zip`. Unzip that too, anywhere; the desktop is fine.
3. In the `RecordingQC` folder, double-click **`RecordingQC.exe`**. A black window opens, then the app
   opens in your browser. Leave the black window open while you work and close it when you are done.
4. Click **Browse…**, pick the recordings folder and click **Run QC**.

| If you see | Do this |
|---|---|
| "Windows protected your PC" | **More info** → **Run anyway** |
| "blocked by your organisation", or the `.exe` disappeared after unzipping | IT policy or the antivirus is blocking it. Ask IT to allow it |

Don't move `RecordingQC.exe` out of its folder; it needs the files beside it. The app is reachable only
from this computer (`127.0.0.1`), not from the network.

A build never updates itself (the report footer names the commit it was built from), so download a fresh
copy after an update.

## Reading the result

| Colour | The report says | Meaning | `gate` |
|---|---|---|---|
| Red | **PROBLEM** | The recording, or one of its chambers, can't be used as it is | `fail` |
| Yellow | **CHECK** | Usable, but something needs a look (see the to-do list) | `warn` |
| Purple | **NOT TESTED** | Something couldn't be tested. This is not a pass | `unchecked` |
| Green | **OK** | Checked and fine | `pass` |
| Grey | **NO SHEET**, **NO FILES** | An optional file wasn't there. This does not change the verdict | |

The overall verdict is the worst colour any check reached. Below, "fails" means red and "warns" means
yellow.

Each chamber also gets a microphone map, laid out the way the nine microphones sit in the chamber:

<table>
<tr><td>UL</td><td>UC</td><td>UR</td></tr>
<tr><td>ML</td><td>MC</td><td>MR</td></tr>
<tr><td>DL</td><td>DC</td><td>DR</td></tr>
</table>

U, M and D are the upper, middle and lower row; L, C and R the left, centre and right column. A
microphone turns green only when the song test ran on it. That test is the only one that catches a
microphone that is unplugged but still shows a normal voltage. If the chamber had too little song to
test, its microphones are drawn grey (not tested).

## What happens when you click Run QC

```mermaid
flowchart TD
    A["Recordings folder"] --> B{"Sort each recording<br/>needs name_daq.h5 + name_2_daq.h5"}
    B -- "only one of them" --> W1["Listed as CHECK"]
    B -- "still being written" --> W2["Listed as NOT TESTED<br/>run again later"]
    B -- "no-fly control folder" --> W3["Listed, not checked"]
    B -- "both there" --> C["Recording checks<br/>files, length, board timing,<br/>video frames, sheet"]
    C --> D["Rebuild each chamber<br/>left and right, 9 microphones each"]
    D --> E["Chamber checks<br/>voltage, signal, clipping, song"]
    E --> F["Report saved next to<br/>the recordings"]
```

The report goes into a new `qc_report_<date-time>/` folder inside the recordings folder. Nothing else
there is touched, and a later run never overwrites an earlier report.

## How a recording is stored

Each computer records two chambers. Their microphones are split across the computer's two DAQ boards,
and each board saves its own file. To rebuild a chamber, QC needs both files and has to line them up in
time using the sync pulse that both boards record on input `ai1`.

```mermaid
flowchart LR
    subgraph PC["one recording computer"]
        B1["board 1<br/>name_daq.h5"]
        B2["board 2<br/>name_2_daq.h5"]
    end
    S["sync pulse (ai1)"] --> B1
    S --> B2
    B1 --> L["left chamber<br/>(odd setup)"]
    B2 --> L
    B1 --> R["right chamber<br/>(even setup)"]
    B2 --> R
```

If the two files can't be lined up, or one board drops samples partway through, the rebuilt chamber is
wrong even though each file looks fine on its own. The board checks catch this.

## What it checks

The names below are the titles the report prints.

#### Per recording

| Check | What it looks at | Worst result |
|---|---|---|
| Files read, wiring order | Both board files open, and their channel order matches the rig wiring | Red |
| Recording length | Shorter than `qc.yaml: min_recording_s` means the recording stopped early | Yellow |
| The two recording boards start together | The boards start about 0.1 s apart and drift slightly; both are measured from `ai1`. Fails if they can't be lined up, which includes any recording under about 40 s. Warns if the start times saved in the files disagree with `ai1` | Red |
| The two recording boards stay together through the recording | The same `ai1` lag, measured about every 30 s. A jump on top of the smooth drift means one board dropped or added samples; the report says when and by how much. See the notes below | Yellow |
| Video frames recorded without big gaps | The two camera timestamp files beside the recording. See the notes below | Red |
| Experiment sheet | Supplies the setup numbers. No sheet is fine (grey); a sheet that can't be used warns | Yellow |

#### Per chamber

| Check | What it looks at | Worst result |
|---|---|---|
| Chamber rebuilt from both boards | The nine channels come apart cleanly from the two board files | Red |
| Microphone resting voltage | Each microphone idles in the expected voltage range | Yellow |
| Every microphone carries signal | Silent for the whole recording, or for at least half of its 1 s windows, fails. Silent for part of the recording, or far quieter than the others, warns | Red |
| Loudness limit (clipping) | Brief clipping on loud song is normal and only noted. A channel stuck at the limit or at 0 V warns | Yellow |
| Microphones follow the song | Each microphone's level rises and falls with the chamber's song. Needs at least `liveness.yaml: min_song_s` of song, otherwise not tested | Yellow |
| Song found | No song at all usually means an empty chamber or wrong audio | Yellow |

Notes on two of the checks:

- **The boards staying together** is not tested when the boards barely drift (below
  `qc.yaml: board_gap_min_abs_drift_ppm`). A jump in about the first or last 15 s of the recording isn't
  seen (45 s for a one-sample jump). It also warns if the sync pulse couldn't be read at some points.
- **Video frames** reads `name_timestamps.h5` and `name_2_timestamps.h5`. A single gap of
  `qc.yaml: video_gap_warn_frames` frames or more warns, and the report gives when it happened (time
  after the camera's first frame) and how long it was. Shorter gaps are counted. Gaps in the first
  `qc.yaml: video_startup_s` seconds are only listed. A changed frame rate warns, because dropped frames
  can't be counted then. No timestamp files at all is grey. For recordings dated on or after
  `qc.yaml: video_timestamps_required_from`, a missing or unreadable file fails (a changed frame rate
  still only warns).

If a check crashes, the report says so and gives no result for it. A crash of the file, voltage, signal
or clipping check counts as red. A crash of the song checks, the start-time cross-check, the
boards-stay-together check or the video check counts as yellow, or red for the video check when its
timestamp files are required.

**Not checked yet:** two microphones swapped within one chamber, and samples lost by both boards at the
same moment.

All thresholds are in `configs/analysis.yaml: ingest_gate`, `configs/rig.yaml`, `configs/liveness.yaml`
and `configs/qc.yaml`, and every report records a fingerprint of each.

### Hardware-only reports

Some recordings get a report with the hardware checks only:

- recordings from a machine listed in `configs/reservation.yaml`,
- recordings whose name gives no machine, while any machine is reserved,
- any session listed in `qc.yaml: hardware_only_sessions`.

This is switched on by `qc.yaml: hardware_only_reserved`. In these reports:

- the song checks don't run, so the microphones show as not tested;
- the genotype and the recording's folder path aren't shown anywhere, including error messages and the
  list of sessions not checked;
- clipping, the signal check, the resting-voltage check and the sheet check keep their colour and name the
  microphones involved, but show no measured values, and clipping on loud song shows as green;
- the signal check judges only silence: "far quieter than the others" is left out, because loud song
  makes the other microphones louder.

The folder you point QC at is still shown at the top of the report, so pick one whose name says nothing
about the flies.

## For developers

**From a checkout.** Run `pip install -e ".[app]"`, then `recording-qc-app` opens the same app. On a Mac,
double-click `scripts/setup_qc.command` once, then `scripts/launch_qc_app.command`. The **Browse…**
button needs Tk (`brew install python-tk@3.13`; use the version that matches your Python). Without it,
paste the path into the box instead.

**Command line.**

```bash
recording-qc /path/to/recordings                 # report into ./qc_report_<date-time>/
recording-qc /path/to/recordings --out qc_report
recording-qc /path/to/recordings --no-finder     # skip the song checks: faster, verdict at best NOT TESTED
```

It exits non-zero only on PROBLEM (`fail`). CHECK and NOT TESTED both exit 0, so a script that must not
go on in either case should read `gate` from `report.json`.

**Python.**

```python
from recording_qc.qc import run_qc, write_html_report, write_json_report

report = run_qc("/path/to/recordings")
write_html_report(report, "qc_report/report.html")
write_json_report(report, "qc_report/report.json")
print(report.gate)   # "pass" | "unchecked" | "warn" | "fail"
```

**The Windows build.** PyInstaller only builds for the system it runs on, so the Windows app is built on
GitHub. `.github/workflows/build-qc-app.yml` runs when a push changes `src/recording_qc/`, `configs/`,
`packaging/qc_app/`, `tests/`, `scripts/`, `pyproject.toml`, `vendored.yaml` or `.gitattributes`, or when
you click **Run workflow**. It runs the whole test suite on Linux, then on Windows runs the QC tests and
the copied-code check, builds with PyInstaller from `packaging/qc_app/qc_app.spec`, and runs
`RecordingQC.exe --selftest` on a synthetic recording that must pass before it zips the app.
`--selftest <folder>` runs the full QC on a real folder without the browser.

**Files.** The QC code is in `src/recording_qc/qc/`.

| File | What it does |
|---|---|
| `checks.py` | The checks and `run_qc` |
| `explain.py` | Plain-language titles, advice, the headline and the per-microphone verdict |
| `report.py` | The HTML and JSON report |
| `viz.py` | The microphone map and the song-tracking chart |
| `app.py`, `app_launch.py` | The web app and its launcher |
| `cli.py` | The `recording-qc` command |
| `synthetic.py` | Synthetic recordings for the tests and the self-test |
| `rigview.py` | The "how the rig is wired" panel |

### The copied audio code

The modules that read the rig's audio (`io`, `corpus`, `provenance`, `recordings`, `reservation`, `rig`,
`liveness` and `song_finder` in `src/recording_qc/`) and their configs come from the lab's
song-segmentation repository. They go through one fixed step, `scripts/vendor.py`, which keeps the code
and settings and drops comments and docstrings (and rewords a few error messages). This is why QC and the
song model read a recording the same way.

```mermaid
flowchart LR
    A["lab's song-segmentation<br/>repository, at a commit"] -- "scripts/vendor.py update" --> B["src/recording_qc/<br/>+ configs/<br/>(this repository)"]
    B -- "recorded in" --> C["vendored.yaml<br/>commit + file hashes"]
    C -.->|"tests/test_vendored.py:<br/>fails if a file was edited here"| B
    A -.->|"scripts/vendor.py check:<br/>fails if the source has moved on"| B
```

Never edit these files here. A change is made in the source repository, then brought in with
`scripts/vendor.py update --source <checkout> --commit <sha>`. `scripts/vendor.py check --source <checkout>`
reports any difference. Two configs are not copied but cut down to what QC reads: `configs/reservation.yaml`
(the reserved machines, which must match the source's; the test and `check` both compare them) and
`configs/metadata_supplement.yaml` (only the no-fly control folders).

**Licence.** BSD 3-Clause, see `LICENSE`.
