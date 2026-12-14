"""Start the QC web app. `recording-qc-app` runs Streamlit on `app.py` and opens it in the browser."""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    try:
        from streamlit.web import cli as stcli
    except ImportError:
        print("The QC app needs Streamlit. Install it once by double-clicking "
              "scripts/setup_qc.command, or from a terminal with:\n  pip install -e \".[app]\"")
        return 1
    app = Path(__file__).with_name("app.py")
    sys.argv = ["streamlit", "run", str(app)]
    stcli.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
