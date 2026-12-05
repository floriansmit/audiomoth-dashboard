"""Run after prepare.py: python web_stlite/test_parity.py DIST."""
from pathlib import Path
import sys
import librosa
import numpy as np
from wasm_runtime import Snapshot, detections_for, spectrogram_db

output = Path(sys.argv[1])
project = Path(__file__).resolve().parents[1]
snapshot = Snapshot(output / "snapshot.json")
assert len(snapshot.datasets) == 2
assert snapshot.detections.groupby("dataset_type").size().to_dict() == {"bats": 136, "birds": 4}
assert len(detections_for(snapshot, "batdetect2")) == 136
assert len(detections_for(snapshot, ["birdnet", "birda"], ["demo_copenhagen_birds"])) == 4
for path in sorted((project / "demo_data/datasets").glob("*/audio/*.wav")):
    y, sr = librosa.load(path, sr=None, duration=2)
    expected = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    np.testing.assert_allclose(spectrogram_db(y), expected, atol=.005, rtol=0)
print("Both public snapshots and six audio/spectrogram parity checks passed")
