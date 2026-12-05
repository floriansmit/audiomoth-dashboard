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
    np.maximum(magnitude, 1e-5, out=magnitude)
    np.log10(magnitude, out=magnitude)
    magnitude -= np.log10(peak)
    magnitude *= 20
    np.maximum(magnitude, magnitude.max() - 80, out=magnitude)
    return magnitude

def draw_spectrogram(ax, spectrum, sample_rate, hop=512):
    time_edges = (np.arange(spectrum.shape[1] + 1) - 0.5) * hop / sample_rate
    centers = np.linspace(0, sample_rate / 2, spectrum.shape[0])
    frequency_edges = np.r_[0, (centers[1:] + centers[:-1]) / 2, sample_rate / 2]
    # Pool only the rendered raster. The full-resolution FFT and annotation axes
    # are unchanged; use the peak dB in each pixel bin to retain short pulses.
    freq_step = max(1, (spectrum.shape[0] + 383) // 384)
    time_step = max(1, (spectrum.shape[1] + 767) // 768)
    columns = np.arange(0, spectrum.shape[1], time_step)
    rows = np.arange(0, spectrum.shape[0], freq_step)
    display = np.maximum.reduceat(np.maximum.reduceat(spectrum, columns, axis=1), rows, axis=0)
    ax.pcolormesh(np.r_[time_edges[columns], time_edges[-1]],
                  np.r_[frequency_edges[rows], frequency_edges[-1]], display,
                  shading="flat", cmap="magma")
    ax.set_yscale("symlog", linthresh=sample_rate / 2048)
    ax.set_ylabel("Hz")
    ax.set_xlabel("Time (s)")

from functools import lru_cache

@lru_cache(maxsize=1)
def species_profiles(path):
    return json.loads(path.read_text(encoding="utf-8"))


def saved_choice(widget, label, options=None, *, key, **kwargs):
    """Retain a control's value even when Streamlit unmounts its hidden tab."""
    import streamlit as st
    memory_key = "_viewer_value_" + key
    control_key = "_viewer_control_" + key
    prior = st.session_state.get(memory_key)
    if control_key not in st.session_state and prior is not None:
        if options is None or prior in options:
            st.session_state[control_key] = prior
    value = widget(label, options, key=control_key, **kwargs) if options is not None else widget(
        label, key=control_key, **kwargs
    )
    st.session_state[memory_key] = value
    return value


def render_location_map(points, selected_dataset_id, *, satellite=False, small=False):
    """Use a raster map instead of creating multiple WebGL contexts on iOS."""
    from streamlit import iframe
    markers = [
        [float(p.lat), float(p.lon), str(p.label), p.dataset_id == selected_dataset_id]
        for p in points.itertuples()
    ]
    data = json.dumps(markers, ensure_ascii=True).replace("<", "\\u003c")
    iframe(f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>{'Satellite map' if satellite else 'Standard map'}</title>
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.css">
    <style>html,body,#map{{height:100%;margin:0;color-scheme:light}}
    #map{{background:#eef2f7;border-radius:10px}}</style>
    <div id="map" aria-label="Interactive recording location map"></div>
    <script src="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.js"></script>
    <script>
    const points = {data};
    const satellite = {json.dumps(satellite)};
    const map = L.map('map', {{scrollWheelZoom:false, attributionControl:true}});
    const layer = satellite
      ? L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}',
        {{maxNativeZoom:19, attribution:'Tiles &copy; Esri'}})
      : L.tileLayer('https://basemaps.cartocdn.com/rastertiles/voyager/{{z}}/{{x}}/{{y}}{{r}}.png',
        {{maxNativeZoom:19, attribution:'&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> &copy; <a href="https://carto.com/attributions">CARTO</a>'}});
    layer.addTo(map);
    const group = L.featureGroup();
    points.forEach(([lat, lng, label, selected]) => {{
      const marker = L.circleMarker([lat,lng], {{radius:selected?9:6, weight:2, color:'#fff',
          fillColor:satellite?'#ffd246':selected?'#c73b4f':'#277da1',fillOpacity:1}});
      const note = document.createElement('span');
      note.textContent = label;
      marker.bindPopup(note);
      marker.addTo(group);
    }});
    group.addTo(map);
    const bounds = group.getBounds();
    if (bounds.getSouthWest().equals(bounds.getNorthEast())) map.setView(bounds.getCenter(), {'11' if small else '12'});
    else map.fitBounds(bounds, {{padding:[20,20],maxZoom:12}});
    new ResizeObserver(() => map.invalidateSize()).observe(document.getElementById('map'));
    </script></html>""", height=215 if small else 425, tab_index=0, alt="Recording locations")


@lru_cache(maxsize=1)
def _demo_audio_urls():
    return json.loads((Path(__file__).parent / "datasets" / "audio.json").read_text(encoding="utf-8"))


def demo_audio_available(path):
    return path is not None and Path(path).as_posix() in _demo_audio_urls()


def _download_wave(relative_path):
    url = _demo_audio_urls()[relative_path]
    from js import XMLHttpRequest, Uint8Array
    # Stlite runs Python in a dedicated worker, not on the UI thread.
    request = XMLHttpRequest.new()
    request.open("GET", url, False)
    request.responseType = "arraybuffer"
    request.send()
    if request.status != 200:
        raise OSError("The recording did not load. Check your connection and try again.")
    return Uint8Array.new(request.response).to_py().tobytes()


@lru_cache(maxsize=1)
def load_demo_segment(path, start, duration):
    from io import BytesIO
    import wave
    with wave.open(BytesIO(_download_wave(Path(path).as_posix()))) as wav:
        if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
            raise ValueError("This example must be mono 16-bit PCM.")
        rate = wav.getframerate()
        wav.setpos(min(wav.getnframes(), int(start * rate)))
        pcm = wav.readframes(int(duration * rate))
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / np.float32(32768), rate


def demo_audio_bytes(y, sample_rate):
    from io import BytesIO
    import wave
    out = BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams((1, 2, sample_rate, len(y), "NONE", "not compressed"))
        wav.writeframes(np.clip(np.floor(y * 32768), -32768, 32767).astype("<i2").tobytes())
    return out.getvalue()
