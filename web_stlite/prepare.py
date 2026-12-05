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
            "from wasm_runtime import (Snapshot, detections_for, spectrogram_db, draw_spectrogram, species_profiles, "
            "load_demo_segment, demo_audio_available, demo_audio_bytes, render_location_map, saved_choice)",
        'DEFAULT_DB_PATH = PROJECT_ROOT / "datasets" / "audiomoth.duckdb"':
            'DEFAULT_DB_PATH = PROJECT_ROOT / "datasets" / "snapshot.json"',
        "return duckdb.connect(db_path, read_only=True)": "return Snapshot(db_path)",
        "import pydeck as pdk": "",
        "import matplotlib.pyplot as plt\nfrom matplotlib.patches import PathPatch\n"
        "from matplotlib.path import Path as MatplotlibPath\n": "",
        "import plotly.express as px\n": "",
        "def add_horizontal_brace(ax, x_start, x_end, label):":
            "def add_horizontal_brace(ax, x_start, x_end, label):\n"
            "    from matplotlib.patches import PathPatch\n"
            "    from matplotlib.path import Path as MatplotlibPath",
        "def render_audio_inspector(row, data_root, dataset_type, key_prefix, context_df=None):":
            "def render_audio_inspector(row, data_root, dataset_type, key_prefix, context_df=None):\n"
            "    import matplotlib.pyplot as plt",
        "import requests": "",
        "import soundfile as sf": "",
        "from bs4 import BeautifulSoup": "",
        "return librosa.load(str(wav_path.resolve()), sr=None, offset=start, duration=duration)": "raise",
        'if wav_path is None or not wav_path.exists():': 'if not demo_audio_available(wav_path):',
        'y, sr = cached_audio_segment(str(wav_path.resolve()), wav_path.stat().st_mtime_ns, cache_start, cache_duration)':
            'y, sr = load_demo_segment(wav_path, cache_start, cache_duration)',
        'sf.write(buffer, y, playback_sr, format="WAV")': 'buffer.write(demo_audio_bytes(y, playback_sr))',
        "st.pyplot(fig)\n        plt.close(fig)": """image = io.BytesIO()
        try:
            fig.savefig(image, format="png", dpi=110, bbox_inches="tight")
            st.image(image.getvalue(), width="stretch")
        finally:
            plt.close(fig)""",
        'sidebar_deck = map_deck(points, selected_dataset_id=selected_dataset_id, satellite=False)\n        st.pydeck_chart(sidebar_deck, width="stretch")':
            'render_location_map(points, selected_dataset_id, small=True)',
        'map_style = st.radio("Map style", ["Satellite", "Standard"], horizontal=True, key="overview_map_style")':
            'map_style = saved_choice(st.radio, "Map style", ["Satellite", "Standard"], horizontal=True, key="overview_map_style")',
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
        if source.count(old) != (2 if old == 'if wav_path is None or not wav_path.exists():' else 1):
            raise RuntimeError(f"Original dashboard changed: {old}")
        source = source.replace(old, new)
    overview_start = source.index('        if map_style == "Satellite":', source.index("with overview_tab:"))
    overview_end = source.index('    else:\n        st.info("No coordinates saved for this project yet.")', overview_start)
    source = (source[:overview_start] +
              '        render_location_map(selected_points, selected_dataset_id, satellite=map_style == "Satellite")\n'
              + source[overview_end:])
    # Streamlit normally renders every tab eagerly, including WebGL and audio in hidden tabs.
    source = source.replace('        "Detection Inspector",\n    ]\n)',
                            '        "Detection Inspector",\n    ], key="dashboard_tab", on_change="rerun"\n)')
    for tab in ("overview", "histogram", "matrix", "species", "temporal", "inspector"):
        old = f"with {tab}_tab:"
        assert source.count(old) == 1
        source = source.replace(old, f"if {tab}_tab.open:\n    with {tab}_tab:")
        start = source.index(f"    with {tab}_tab:\n") + len(f"    with {tab}_tab:\n")
        lines_after = source[start:].splitlines(keepends=True)
        for i, line in enumerate(lines_after):
            if line.strip() and not line.startswith(" "):
                break
        source = source[:start] + "".join("    " + line if line.strip() else line for line in lines_after[:i]) + "".join(lines_after[i:])
    for chart_tab in ("histogram", "temporal"):
        source = source.replace(f"if {chart_tab}_tab.open:\n",
                                f"if {chart_tab}_tab.open:\n    import plotly.express as px\n")
    old = (
        '        selected_display = st.selectbox("Select species", species_options)\n'
        '        selected_species = species_lookup[selected_display]\n\n'
        '        species_df = df[df["CommonName"] == selected_species]\n\n'
    )
    assert source.count(old) == 1
    source = source.replace(old, "")
    source = source.replace('if species_tab.open:',
        'active_species_view = next((t for t in (species_tab, temporal_tab, inspector_tab) if t.open), None)\n'
        'if active_species_view is not None:\n'
        '    with active_species_view:\n'
        '        selected_display = saved_choice(st.selectbox, "Select species", species_options,\n'
        '                                        key=f"viewer_species_{selected_dataset_id}")\n'
        '    selected_species = species_lookup[selected_display]\n'
        '    species_df = df[df["CommonName"] == selected_species]\n\n'
        'if species_tab.open:')
    source = source.replace('matrix_resolution_choice = st.radio(', 'matrix_resolution_choice = saved_choice(st.radio,')
    source = source.replace('"Matrix time resolution",\n            matrix_resolution_options,', '"Matrix time resolution",\n            matrix_resolution_options,\n            key="matrix_resolution",')
    source = source.replace('temporal_resolution_choice = st.radio(', 'temporal_resolution_choice = saved_choice(st.radio,')
    source = source.replace('"Temporal plot resolution",\n            temporal_resolution_options,', '"Temporal plot resolution",\n            temporal_resolution_options,\n            key="temporal_resolution",')
    source = source.replace('selected_conf = st.slider(', 'selected_conf = saved_choice(st.slider,')
    source = source.replace('                value=min_conf,', '                value=min_conf,\n                key=f"inspector_conf_{selected_dataset_id}_{selected_species}",')
    source = source.replace('        playback_label = st.selectbox(', '        playback_label = saved_choice(st.selectbox,')
    # One expanded player at a time; each species still gets its full ranking and player.
    source = source.replace(
        '    gallery_progress = st.progress(0.0, text=f"Preparing spectrograms: 0 / {len(selected_species)}")',
        '    active_species = st.selectbox("Load audio and spectrogram for", selected_species)'
    )
    lines = source.splitlines(keepends=True)
    parsed = ast.parse(source)
    gallery = next(n for n in parsed.body if isinstance(n, ast.FunctionDef) and n.name == "render_gallery")
    changes = []
    for node in ast.walk(gallery):
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
            continue
        fn = node.value.func
        if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "gallery_progress":
            changes.append((node.lineno - 1, node.end_lineno, []))
        elif isinstance(fn, ast.Name) and fn.id == "render_audio_inspector":
            begin, end = node.lineno - 1, node.end_lineno
            indent = lines[begin][:len(lines[begin]) - len(lines[begin].lstrip())]
            changes.append((begin, end, [indent + 'if species == active_species:\n'] + ["    " + line for line in lines[begin:end]]))
    assert len(changes) == 4
    for start, finish, replacement in sorted(changes, reverse=True):
        lines[start:finish] = replacement
    source = "".join(lines)

    implementations = {
        "load_audio_segment": "def load_audio_segment(wav_path, start, duration):\n"
            "    return load_demo_segment(wav_path, start, duration)",
        "resolve_audio_path": "def resolve_audio_path(row, data_root):\n"
            "    return Path(row['relative_audio_path']) if pd.notna(row.get('relative_audio_path')) else None",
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
