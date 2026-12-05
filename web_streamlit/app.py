"""Public entry point: use only the six recordings shipped as examples."""
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

@st.cache_resource(show_spinner=False)
def prepare_examples():
    folder = tempfile.TemporaryDirectory(prefix="audiomoth-public-examples-")
    data = Path(folder.name)
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "install_demo.py"), "--data-root", str(data)],
        cwd=ROOT, check=True, capture_output=True, timeout=120,
        env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
    )
    return folder

os.environ["AUDIOMOTH_PUBLIC_VIEWER"] = "1"
try:
    demo = prepare_examples()
except (subprocess.SubprocessError, OSError):
    st.error("The Copenhagen example datasets could not be loaded.")
    st.stop()
os.environ["AUDIOMOTH_DATA_ROOT"] = demo.name
os.environ["AUDIOMOTH_DB"] = str(Path(demo.name) / "datasets" / "audiomoth.duckdb")
runpy.run_path(str(ROOT / "dashboard" / "app.py"), run_name="__main__")
