"""Streamlit entry point: `uv run streamlit run streamlit_app.py`.

The UI implementation lives in `entsearch.ui` so it ships with the package. This thin
launcher adds `src/` to the path when the package is not installed (Streamlit Community
Cloud only installs `requirements.txt`).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if SRC.is_dir() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from entsearch.ui import main

main()
