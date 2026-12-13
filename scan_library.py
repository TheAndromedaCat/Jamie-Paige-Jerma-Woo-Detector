import argparse
import concurrent.futures
import csv
import json
import os
import sys
import time
from collections import defaultdict
from typing import List

from detector import (
    DEFAULT_SR,
    build_query_template,
    load_trimmed_query,
    scan_single_file,
)

QUERY_PATH = r"C:\Users\Andromeda\Downloads\jerma\JERMA SCREAMS.wav"
ROOTS = [
    r"P:\Music\Vocal\Jamie Paige",
    r"P:\Music\Vocal\FLAVOR FOLEY",
    r"P:\Music\Vocal\Apple's Eye",
]
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
OUT_DIR = r"C:\Users\Andromeda\Downloads\jerma\results"

_WORKER_STATE = {}


def _init_worker(query_path: str, sr: int):
    q_full, q_active, trim_start, active_dur = load_trimmed_query(query_path, sr=sr)
    q_kernel, _, q_fbin_start = build_query_template(q_full, trim_start, active_dur, sr=sr)
    _WORKER_STATE["q_active"] = q_active
    _WORKER_STATE["q_kernel"] = q_kernel
    _WORKER_STATE["q_fbin_start"] = q_fbin_start
    _WORKER_STATE["sr"] = sr


def _worker_scan(path: str) -> dict:
    try:
        res = scan_single_file(
            path,
            _WORKER_STATE["q_active"],
            _WORKER_STATE["q_kernel"],
            _WORKER_STATE["q_fbin_start"],
            sr=_WORKER_STATE["sr"],
        )
        res["error"] = None
        return res
    except Exception as exc:
        return {"path": path, "duration_sec": 0.0, "channels_scanned": [], "hits": [], "error": repr(exc)}


def collect_audio_files(roots: List[str]) -> List[str]:
    files: List[str] = []
    for root in roots:
        for dp, _, fns in os.walk(root):
            for fn in fns:
                if os.path.splitext(fn)[1].lower() in AUDIO_EXTS:
                    files.append(os.path.join(dp, fn))
    files.sort()
    return files


def fmt_ts(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def print_top_table(hits: List[dict], title: str, sort_key: str, limit: int):
    print(f"\n=== {title} (top {limit} by {sort_key}) ===", flush=True)
    print(f"{'#':>2} | {'Track':42s} | {'Time':8s} | {'Score':7s} | {'Z':6s} | {'Pitch':7s} | {'Scale':5s} | {'Ch':4s}", flush=True)
    print("-" * 98, flush=True)
    ranked = sorted(hits, key=lambda h: h[sort_key], reverse=True)[:limit]
    for i, h in enumerate(ranked, 1):
        name = os.path.basename(h["path"])
        if len(name) > 42:
            name = name[:39] + "..."
        print(
            f"{i:2d} | {name:42s} | {fmt_ts(h['time_sec']):8s} | {h['zncc']:7.4f} | "
            f"{h['zscore']:6.2f} | {h['pitch_st']:+5.1f}st | {h['time_stretch']:5.2f} | {h['channel']:4s}",
            flush=True,
        )


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    files = collect_audio_files(ROOTS)
    print(f"Discovered {len(files)} audio files across {len(ROOTS)} folders.", flush=True)
    q_full, q_active, trim_start, active_dur = load_trimmed_query(QUERY_PATH, sr=DEFAULT_SR)
    print(
        f"Query: {QUERY_PATH} | trim_start={trim_start:.4f}s | active_dur={active_dur:.4f}s | workers={args.workers}",
        flush=True,
    )

    t0 = time.time()
    results = []
    errors = []

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(QUERY_PATH, DEFAULT_SR),
    ) as ex:
        for idx, res in enumerate(ex.map(_worker_scan, files, chunksize=2), 1):
            results.append(res)
            if res["error"] is not None:
                errors.append((res["path"], res["error"]))
            if idx % 20 == 0 or idx == len(files):
                elapsed = time.time() - t0
                rate = idx / max(elapsed, 1e-6)
                eta = (len(files) - idx) / max(rate, 1e-6)
                print(
                    f"[{idx:3d}/{len(files)}] elapsed={elapsed:5.1f}s ({rate:.2f} files/s, ETA={eta:4.1f}s) errors={len(errors)}",
                    flush=True,
                )

    all_hits = []
    for r in results:
        for h in r["hits"]:
            h_out = dict(h)
            h_out["timestamp_mmss"] = fmt_ts(h["time_sec"])
            all_hits.append(h_out)

    json_path = os.path.join(OUT_DIR, "scan_results.json")
    payload = {
        "query_path": QUERY_PATH,
        "trim_start_sec": round(trim_start, 5),
        "active_dur_sec": round(active_dur, 5),
        "total_files": len(files),
        "error_count": len(errors),
        "errors": errors,
        "elapsed_sec": round(time.time() - t0, 2),
        "tracks": results,
        "all_hits": all_hits,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    csv_path = os.path.join(OUT_DIR, "scan_results.csv")
    fieldnames = ["path", "detector", "channel", "time_sec", "timestamp_mmss", "zncc", "zscore", "pitch_st", "time_stretch"]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for h in sorted(all_hits, key=lambda x: x["zscore"], reverse=True):
            writer.writerow({k: h[k] for k in fieldnames})

    print(f"\nScan complete in {time.time() - t0:.1f}s. Errors: {len(errors)}. Total hits logged: {len(all_hits)}", flush=True)
    if errors:
        for p, e in errors:
            print(f"  ERROR: {p} -> {e}", flush=True)

    w_hits = [h for h in all_hits if h["detector"] == "waveform"]
    c_hits = [h for h in all_hits if h["detector"] == "2d_cqt"]

    print_top_table(w_hits, "Detector 1 (Waveform)", "zncc", 30)
    print_top_table(w_hits, "Detector 1 (Waveform)", "zscore", 30)
    print_top_table(c_hits, "Detector 2 (2D Ridge)", "zncc", 40)
    print_top_table(c_hits, "Detector 2 (2D Ridge)", "zscore", 40)

    # Track-grouped summary of strong hits (waveform z >= 8.0 or 2d_cqt z >= 7.5)
    by_track = defaultdict(list)
    for h in all_hits:
        if (h["detector"] == "waveform" and h["zscore"] >= 8.0) or (h["detector"] == "2d_cqt" and h["zscore"] >= 7.5):
            by_track[h["path"]].append(h)

    print(f"\n=== Strong Hits Grouped by Track ({len(by_track)} tracks) ===", flush=True)
    for path, thits in sorted(by_track.items(), key=lambda kv: max(x["zscore"] for x in kv[1]), reverse=True):
        # Deduplicate hits within 0.8s keeping max zscore
        thits_sorted = sorted(thits, key=lambda x: x["zscore"], reverse=True)
        unique_ts = []
        for h in thits_sorted:
            if not any(abs(h["time_sec"] - u["time_sec"]) <= 0.8 for u in unique_ts):
                unique_ts.append(h)
        unique_ts.sort(key=lambda x: x["time_sec"])
        ts_summary = ", ".join(
            f"{fmt_ts(u['time_sec'])}({u['detector'][0].upper()}:z={u['zscore']:.1f},p={u['pitch_st']:+.1f}st,s={u['time_stretch']:.2f})"
            for u in unique_ts
        )
        print(f"  [{len(unique_ts):2d} hits] {os.path.basename(path)} -> {ts_summary}", flush=True)


if __name__ == "__main__":
    main()
