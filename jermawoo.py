"""Recursive Jermawoo sample scanner. Run python jermawoo.py --help."""
import argparse
import json
import sys
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", type=Path, help="Music folders, recursively scanned")
    parser.add_argument("--reference", type=Path, default=ROOT / "JERMA SCREAMS.wav")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "scan")
    parser.add_argument("--clips", action="store_true", help="Export candidate WAV clips")
    parser.add_argument("--sensitive", action="store_true", help="Use experimental higher-recall detector")
    args = parser.parse_args()
    if not args.folders:
        print("Enter music folders, one per line. Blank line starts scanning.")
        while True:
            value = input("Folder: ").strip().strip('"')
            if not value: break
            args.folders.append(Path(value))
    if not args.folders: parser.error("At least one folder is required")
    for folder in args.folders:
        if not folder.is_dir(): parser.error(f"Folder not found: {folder}")
    if not args.reference.is_file(): parser.error(f"Reference WAV not found: {args.reference}; use --reference")
    if not shutil.which("ffmpeg"): parser.error("FFmpeg must be installed and on PATH")
    import detector as d
    import scan_partials as p
    import build_compilation as b
    if args.sensitive:
        import detector_prototype as d
    # Reuse tuned generic selection rules without personal track exclusions.
    b.is_excluded_track = lambda path: False
    b.is_rejected_partial_event = lambda path, time: False
    b.category_sort_key = lambda path: (path.casefold(),)
    # Generic selector is extracted from the existing tuned rules.
    from portable_selection import select
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    reference = args.reference.resolve()
    extensions = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".aiff", ".aif", ".wma"}
    files = sorted({f.resolve() for folder in args.folders for f in folder.rglob("*")
                    if f.is_file() and f.suffix.lower() in extensions
                    and f.resolve() != reference and not f.resolve().is_relative_to(out)
                    and not f.resolve().is_relative_to(ROOT / "results")})
    q, active, trim, duration = d.load_trimmed_query(str(reference))
    kernel, _, fbin = d.build_query_template(q, trim, duration)
    p._init_worker(str(reference), d.DEFAULT_SR)
    report = {"reference": str(reference), "files": len(files), "tracks": [], "errors": [], "candidates": []}
    for i, path in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {path}", flush=True)
        try:
            full = d.scan_single_file(str(path), active, kernel, fbin)
            partial = p._scan_one(str(path))
            if partial.get("error"): raise RuntimeError(partial["error"])
            candidates = select(full["hits"], partial["wave_hits"])
            report["tracks"].append({"path": str(path), "full": full["hits"], "partial": partial["wave_hits"], "ridge": partial["ridge_hits"]})
            report["candidates"].extend(candidates)
            print(f"  {len(candidates)} candidates", flush=True)
        except Exception as exc:
            report["errors"].append({"path": str(path), "error": str(exc)})
            print(f"  ERROR: {exc}", flush=True)
        (out / "scan.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    lines = []
    for i, event in enumerate(report["candidates"], 1):
        t = event["time_sec"]
        lines.append(f"#{i:03d} | {b.fmt_ts(t)} | {event['path']} | {event['cut_tag'] or 'FULL CANDIDATE'}")
        if args.clips:
            clips = out / "clips"; clips.mkdir(exist_ok=True)
            b.export_clip_ffmpeg(event["path"], t, str(clips / f"{i:03d}_{b.safe_slug(Path(event['path']).stem)}.wav"))
    (out / "scan.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    (out / "tracklist.txt").write_text("\n".join(lines), encoding="utf8")
    print(f"{len(report['candidates'])} candidates, {len(report['errors'])} errors. Results: {out}")
    return int(bool(report["errors"]))

if __name__ == "__main__":
    sys.exit(main())
