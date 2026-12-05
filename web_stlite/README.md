# AudioMoth browser port (Stlite / Pyodide)

This distribution uses the original Streamlit dashboard UI: dataset selector,
Overview and both map styles, Histogram, Matrix, Species, Temporal Pattern,
Detection Inspector, and both highlights galleries. The published entry point
forces viewer mode, so Processing and creation controls are not available.
The desktop app and optional Streamlit server entry point are unchanged.

```sh
python -m pip install duckdb numpy pandas soundfile
python web_stlite/prepare.py /tmp/audiomoth-preview
python -m http.server 4189 --directory /tmp/audiomoth-preview
```

Preparation uses only the six field-recording excerpts already checked into
the public example directory. It materializes the same read-only rows and
audio metrics as the normal DuckDB queries. No database or new private
recording is published. Audio remains at its original sample rate for the
spectrogram and annotations; playback applies the original selectable time
expansion. The Python process and analyzer installation are build-time only.

The browser fetches pinned Stlite JS/CSS and the six unchanged example
excerpts from jsDelivr. The short delay on the first load is expected.
Species descriptions and map tiles remain third-party network resources.

Wikipedia profiles are a build-time snapshot for the eight example labels.
The included extracts are from Wikipedia contributors, licensed under
CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/); each record
links to the article and identifies its revision. Images load from Wikimedia,
and the linked articles point to their individual license and attribution.
Refresh when needed with `python web_stlite/fetch_profiles.py DIST/snapshot.json web_stlite/profiles.json`
after installing beautifulsoup4.

The public viewer uses a consistent light palette. Only the open tab runs
its analysis and only the active recording is fetched and decoded; the
highlights galleries retain all their rankings with one active player.
The two interactive map styles use raster tiles rather than WebGL for
mobile Safari. The spectrogram keeps the original FFT and pulse timestamps,
pooling the display pixels to limit rendering memory.
