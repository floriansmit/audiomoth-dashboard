"""Browser-only storage and signal adapters for the original dashboard."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

class Snapshot:
    def __init__(self, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        self.datasets = pd.DataFrame.from_records(data["datasets"])
        self.detections = pd.DataFrame.from_records(data["detections"])
        self.detections["DateTime"] = pd.to_datetime(self.detections["DateTime"], format="mixed")

    def close(self):
        pass

def detections_for(snapshot, detector=None, dataset_ids=None):
    rows = snapshot.detections
    if detector:
        detectors = detector if isinstance(detector, (list, tuple, set)) else [detector]
        rows = rows[rows["Detector"].fillna("birdnet").str.lower().isin([d.lower() for d in detectors])]
    if dataset_ids is not None:
        rows = rows[rows["dataset_id"].isin(dataset_ids)]
    return rows.copy().reset_index(drop=True)

def spectrogram_db(y, n_fft=2048, hop=512):
    """Match Librosa's centered Hann STFT and default 80 dB display range."""
    padded = np.pad(y, n_fft // 2, mode="constant")
    # Construct only the hopped frames: the unit-stride intermediate can
    # exceed the 32-bit array-size limit even though no data would be copied.
    frames = 1 + (padded.size - n_fft) // hop
    stride = padded.strides[0]
    windows = np.lib.stride_tricks.as_strided(
        padded, shape=(frames, n_fft), strides=(hop * stride, stride), writeable=False
    )
    window = np.hanning(n_fft + 1)[:-1]
    magnitude = np.empty((n_fft // 2 + 1, frames), dtype=np.float32)
    for begin in range(0, frames, 128):
        end = min(frames, begin + 128)
        fft = np.fft.rfft(windows[begin:end] * window).astype(np.complex64)
        magnitude[:, begin:end] = np.abs(fft).T
    peak = max(1e-5, float(magnitude.max()))
    db = 20 * (np.log10(np.maximum(1e-5, magnitude)) - np.log10(peak))
    return np.maximum(db, db.max() - 80)

def draw_spectrogram(ax, spectrum, sample_rate, hop=512):
    time_edges = (np.arange(spectrum.shape[1] + 1) - 0.5) * hop / sample_rate
    centers = np.linspace(0, sample_rate / 2, spectrum.shape[0])
    frequency_edges = np.r_[0, (centers[1:] + centers[:-1]) / 2, sample_rate / 2]
    ax.pcolormesh(time_edges, frequency_edges, spectrum, shading="flat", cmap="magma")
    ax.set_yscale("symlog", linthresh=sample_rate / 2048)
    ax.set_ylabel("Hz")
    ax.set_xlabel("Time (s)")

from functools import lru_cache

@lru_cache(maxsize=1)
def species_profiles(path):
    return json.loads(path.read_text(encoding="utf-8"))
