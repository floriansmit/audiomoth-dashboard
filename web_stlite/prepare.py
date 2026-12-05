"""Prepare the six public Copenhagen examples for the original UI in Stlite."""
import argparse
import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXAMPLE_COMMIT = "23cef259ed6b02e7e8ea79f0cb73190b05e615ca"
DATASET_IDS = {"demo_copenhagen_bats", "demo_copenhagen_birds"}

def build_browser_source(source):
    swaps = {
        "import duckdb\nimport librosa\nimport librosa.display":
            "from wasm_runtime import Snapshot, detections_for, spectrogram_db, draw_spectrogram, species_profiles",
        'DEFAULT_DB_PATH = PROJECT_ROOT / "datasets" / "audiomoth.duckdb"':
            'DEFAULT_DB_PATH = PROJECT_ROOT / "datasets" / "snapshot.json"',
        "return duckdb.connect(db_path, read_only=True)": "return Snapshot(db_path)",
        "return librosa.load(str(wav_path.resolve()), sr=None, offset=start, duration=duration)": "raise",
        'st.audio(buffer.getvalue(), format="audio/wav")': """encoded_audio = base64.b64encode(buffer.getvalue()).decode("ascii")
        st.html(f'<audio aria-label="Detection playback" controls playsinline preload="metadata" style="width:100%" src="data:audio/wav;base64,{encoded_audio}"></audio>')""",
        "librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)": "spectrogram_db(y)",
        'librosa.display.specshow(spectrum, sr=sr, x_axis="time", y_axis="log", ax=ax)':
            "draw_spectrogram(ax, spectrum, sr)",
        'public_viewer = os.environ.get("AUDIOMOTH_PUBLIC_VIEWER") == "1"': "public_viewer = True",
        'st.caption("Profile saved locally for faster loading and offline reuse.")':
            'st.caption("Profile text: Wikipedia contributors, CC BY-SA 4.0. Image credits are on the linked article.")',

    }
    for old, new in swaps.items():
        if source.count(old) != 1:
            raise RuntimeError(f"Original dashboard changed: {old}")
        source = source.replace(old, new)
    implementations = {
        "has_platform_schema": "def has_platform_schema(con):\n    return True",
        "load_platform_datasets": "def load_platform_datasets(con):\n    return con.datasets.copy()",
        "load_platform_detections":
            "def load_platform_detections(con, detector=None, dataset_ids=None):\n"
            "    return detections_for(con, detector=detector, dataset_ids=dataset_ids)",
        "wikipedia_species_profile":
            "def wikipedia_species_profile(species_name):\n"
            "    return species_profiles(PROJECT_ROOT / 'datasets/profiles.json').get(species_name)",
        "wikipedia_species_images":
            "def wikipedia_species_images(species_names):\n"
            "    profiles = species_profiles(PROJECT_ROOT / 'datasets/profiles.json')\n"
            "    return {name: profiles.get(name, {}).get('image_url') for name in species_names}",
    }
    lines = source.splitlines(keepends=True)
    nodes = [node for node in ast.parse(source).body
             if isinstance(node, ast.FunctionDef) and node.name in implementations]
    assert len(nodes) == len(implementations)
    for node in reversed(nodes):
        lines[node.lineno-1:node.end_lineno] = [implementations[node.name]+"\n"]
    return "".join(lines)

def snapshot(root):
    con = duckdb.connect(str(root / "datasets/audiomoth.duckdb"), read_only=True)
    datasets = con.execute("SELECT dataset_id,dataset_type,location_name,latitude,longitude,period_label FROM datasets ORDER BY dataset_id").df()
    assert set(datasets.dataset_id) == DATASET_IDS
    detections = con.execute("""
        SELECT d.detection_id,d.dataset_id,ds.dataset_type,d.Detector,ds.location_name,
            ds.latitude,ds.longitude,ds.period_label,d.recording_id,r.relative_audio_path,
            d.CommonName,d.Confidence,d.BeginPath,d.BeginTime,d.EndTime,d.DateTime,d.SpeciesCode,
            d.LowFreqHz,d.HighFreqHz,d.SourceTable,
            m.mean_dbfs MeanDbfs,m.signal_dbfs SignalDbfs,m.noise_dbfs NoiseDbfs,m.snr_db SnrDb
        FROM detections d JOIN datasets ds USING(dataset_id)
        JOIN recordings r USING(recording_id)
        LEFT JOIN detection_audio_metrics m USING(detection_id)
        ORDER BY d.DateTime,d.detection_id
    """).df()
    assets = sorted(set(detections.relative_audio_path))
    assert len(assets) == 6 and all(not Path(name).is_absolute() for name in assets)
    for rel in assets:
        source = "demo_data/" + rel
        assert (ROOT/source).is_file()
    out = {"datasets": json.loads(datasets.to_json(orient="records")),
           "detections": json.loads(detections.to_json(orient="records", date_format="iso", double_precision=15))}
    return out, assets

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        subprocess.run([sys.executable, str(ROOT/"scripts/install_demo.py"), "--data-root", t],
                       check=True, cwd=ROOT)
        data, audio = snapshot(root)
    out = args.out
    viewer_source = build_browser_source((ROOT/"dashboard/app.py").read_text(encoding="utf-8"))
    (out/"dashboard.py").write_text(viewer_source, encoding="utf-8")
    (out/"snapshot.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",",":")), encoding="utf-8")
    files = {path: f"https://cdn.jsdelivr.net/gh/floriansmit/audiomoth-dashboard@{EXAMPLE_COMMIT}/demo_data/{path}"
             for path in audio}
    (out/"audio.json").write_text(json.dumps(files, ensure_ascii=False), encoding="utf-8")
    shutil.copyfile(ROOT/"dashboard/assets/audiomoth-bird-bat-logo-sidebar.png", out/"logo.png")
    for name in ("wasm_runtime.py", "index.html", "profiles.json"):
        shutil.copyfile(HERE / name, out / name)

if __name__ == "__main__":
    main()
