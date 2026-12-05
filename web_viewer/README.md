# AudioMoth browser viewer

A static, read-only viewer for AudioMoth Dashboard datasets. It has dataset selection,
species and clip counts, classifier-score sorting, and browser playback. No server
or Processing tab. The bundled preview uses synthetic audio and invented detector scores.

## Bring your datasets
1. In the desktop app use **Processing → Playback Clips** for each dataset you
   want to include. It merges overlapping detection windows and leaves originals untouched.
   Review the confidence filters and clip limit before export. A WAV with no eligible
   detections won't have a clip; the exporter reports uncovered WAVs rather than uploading
   arbitrary ambient audio. Keep the existing clips manifest next to the exported clips.
2. Copy example.json and set the approved display labels, coarse areas, folders and
   kind (birds, bats, or mixed). Use forward slashes even on Windows, e.g.
   C:/AudioMoth Dashboard/datasets/project. In mixed datasets, clips with BatDetect2
   detections use slowed playback; use separate bird and bat exports if you need both
   playback modes for a merged clip. Birda-only bat datasets should be marked bats.
3. With Python 3.10+ and FFmpeg/ffprobe on PATH, run:
   python export_web.py my-datasets.json review
4. Open review/index.html locally. Listen to the clips and approve what to share,
   especially bird clips with possible voices. To omit particular clips, add an
   `"exclude_clips": ["clips/name.wav"]` array to that dataset in the config,
   using names from the local manifest, and export into a new folder. The export contains MP3s,
   display labels, detector names, and scores, not source WAVs, coordinates, source
   paths, the manifest, or the database. Use coarse area names, not addresses.
5. For a public GeoDecision-style deployment, publish only the generated review
   folder to GitHub Pages after explicit approval. Anyone who can reach the site
   can download its media. For a first handoff to ecologists, use hosting with access
   control, or send an approved bundle directly. An unlisted public URL is not private.

## Public demo
Open `demo/index.html` from a local checkout, or [open the GGS preview](https://www.greengrowthscientific.com/demos/audiomoth/). This demo is built from the six Copenhagen examples already included in the repository. No local or unpublished datasets are included.
