#!/bin/bash
# Double-click to set up the Recording QC app (macOS). Run this ONCE per machine.
# It creates the analysis environment and installs the app. When it finishes, double-click
# launch_qc_app.command to open the app. Safe to run again — it reuses what is already there.
set -e
cd "$(dirname "$0")/.." || exit 1

pause_close() { echo; read -n 1 -s -r -p "Press any key to close this window."; echo; }
trap 'echo; echo "Setup did not finish — see the messages above."; pause_close' ERR

echo "Setting up the Recording QC app in:"
echo "  $(pwd)"
echo

# 1. Find a Python 3.11 or newer.
PY=""
for cand in python3.13 python3.12 python3.11 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    minor=$("$cand" -c 'import sys; print(sys.version_info[1] if sys.version_info[0]==3 else -1)' 2>/dev/null)
    if [ "${minor:-0}" -ge 11 ] 2>/dev/null; then PY="$cand"; break; fi
  fi
done
if [ -z "$PY" ]; then
  echo "ERROR: this app needs Python 3.11 or newer, and none was found."
  echo "Install Python from https://www.python.org/downloads/ and double-click this again."
  pause_close; exit 1
fi
echo "Using $PY  ($($PY --version))"

# 2. Create the virtual environment if it is not there yet.
if [ ! -d .venv ]; then
  echo "Creating the .venv environment..."
  "$PY" -m venv .venv
else
  echo ".venv already exists — reusing it."
fi

# 3. Install the package and the app (Streamlit).
echo "Installing (this can take a couple of minutes the first time)..."
source .venv/bin/activate
python -m pip install --upgrade pip >/dev/null
python -m pip install -e ".[app]"

echo
echo "Done. The Recording QC app is ready."
echo "Next step: double-click  scripts/launch_qc_app.command  to open it."
pause_close
