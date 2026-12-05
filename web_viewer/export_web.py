"""Build a static review bundle from the existing dashboard clip exports."""
import argparse, csv, json, math, shutil, subprocess
from pathlib import Path

def safe(root, rel):
    p = (root / rel).resolve()
    if not p.is_relative_to(root.resolve()) or not p.is_file():
        raise ValueError(f"Missing file or outside dataset: {rel}")
    return p

def split(s):
    return [v.strip() for v in (s or "").split(";") if v.strip()]

def number(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path, help="New directory for a private review")
    args = p.parse_args()
    fingerprints = set()
    jobs = []
    data = {"notice": "Field recordings. Species labels are automated suggestions unless independently reviewed.", "datasets": []}
    for spec in json.loads(args.config.read_text(encoding="utf-8-sig"))["datasets"]:
        label = spec["label"]
        dataset = (args.config.parent / spec["folder"]).resolve()
        kind = spec["kind"]
        if kind not in {"bats", "birds", "mixed"}:
            p.error(f"{label}: kind must be bats, birds or mixed")
        manifest = safe(dataset, "clips/clips_manifest.csv")
        with manifest.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        exported = {"label": label, "area": spec.get("area", ""), "clips": []}
        sources = set()
        for row in rows:
            rel = row["clip_file"]
            if rel in spec.get("exclude_clips", []):
                continue
            clip = safe(dataset / "clips", str(Path(rel).relative_to("clips")))
            key = (len(data["datasets"]), clip)
            if key in fingerprints:
                continue
            fingerprints.add(key)
            detectors = split(row.get("detectors"))
            if kind == "mixed":
                is_bat = any("batdetect" in d.lower() for d in detectors)
            else:
                is_bat = kind == "bats"
            index = len(jobs) + 1
            url = f"media/clip-{index:06d}.mp3"
            duration = number(row.get("clip_duration_seconds"))
            score = number(row.get("max_confidence"))
            event_count = number(row.get("detections"))
            exported["clips"].append({"url": url, "species": split(row.get("species")),
                "detectors": detectors, "score": score, "events": int(event_count or 0),
                "duration": duration, "speed": 0.1 if is_bat else 1})
            sources.add(row["source_audio_path"])
            jobs.append((clip, url, is_bat))
        if not exported["clips"]:
            p.error(f"{label}: clip manifest has no clips")
        wavs = {f.name for f in (dataset / "audio").rglob("*") if f.is_file() and f.suffix.lower() == ".wav"}
        covered = {s.replace(chr(92), "/").rsplit("/", 1)[-1] for s in sources}
        print(f"{label}: {len(exported['clips'])} clips; {len(sources)} source recordings represented")
        if wavs:
            missing = wavs - covered
            print(f"  {len(missing)}/{len(wavs)} WAVs have no clip in this manifest. No arbitrary audio added.")
        data["datasets"].append(exported)

    if not jobs:
        p.error("No clips selected")
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__).parent / "site" / "index.html", args.output / "index.html")
    (args.output / "media").mkdir()
    try:
        for clip, url, is_bat in jobs:
            cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(clip), "-map", "0:a:0", "-map_metadata", "-1", "-map_chapters", "-1"]
            if is_bat:
                rate = int(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate", "-of", "csv=p=0", str(clip)], text=True).strip())
                if rate < 96000:
                    raise ValueError(f"Expected ultrasonic recording at >=96 kHz: {clip}")
                cmd += ["-af", f"asetrate={rate // 10},aresample=44100"]
            subprocess.run([*cmd, "-ar", "44100", "-ac", "1", "-codec:a", "libmp3lame", "-b:a", "96k", str(args.output / url)], check=True)
        (args.output / "data.js").write_text("window.AUDIOMOTH = " + json.dumps(data, ensure_ascii=True) + ";\n", encoding="utf-8")
    except Exception:
        shutil.rmtree(args.output)
        raise
    print(f"Review {args.output / 'index.html'} and the audio before sharing.")

if __name__ == "__main__":
    main()
