#!/bin/bash
# Double-click this to open the Recording QC app (macOS).
# First time on this machine? Double-click setup_qc.command instead — it creates the environment
# and installs the app. This file only opens it.
cd "$(dirname "$0")/.." || exit 1

pause_close() { echo; read -n 1 -s -r -p "Press any key to close this window."; echo; }

if [ ! -f .venv/bin/activate ]; then
  echo "ERROR: no .venv environment found in:"
  echo "  $(pwd)"
  echo
  echo "Double-click  scripts/setup_qc.command  first (once per machine), then try this again."
  pause_close; exit 1
fi

# shellcheck disable=SC1091
source .venv/bin/activate

if ! command -v recording-qc-app >/dev/null 2>&1; then
  echo "ERROR: the QC app is not installed in this environment."
  echo
  echo "Double-click  scripts/setup_qc.command  to install it, then try this again."
  pause_close; exit 1
fi

echo "Opening the Recording QC app in your browser..."
echo "Leave this window open while you use the app. Close it, or press Ctrl-C, to stop."
echo
recording-qc-app
rc=$?
# Ctrl-C is the documented way to stop the app and is not an error: SIGINT gives 130, and click's
# own Abort handler prints "Aborted!" and exits 1. Exit 2 is NOT an abort -- it is click's
# UsageError (a bad flag or a bad path), which is precisely when the window must stay open.
if [ "$rc" -ne 0 ] && [ "$rc" -ne 130 ] && [ "$rc" -ne 1 ]; then
  echo
  echo "The app stopped with an error (exit $rc) — see the messages above."
  pause_close; exit "$rc"
fi
