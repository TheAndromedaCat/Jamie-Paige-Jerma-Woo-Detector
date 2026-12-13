import json
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from typing import Dict, List

import numpy as np
import soundfile as sf

SCAN_JSON = r"C:\Users\Andromeda\Downloads\jerma\results\scan_results.json"
VERIFIED_JSON = r"C:\Users\Andromeda\Downloads\jerma\results\verified_candidates.json"
PARTIAL_JSON = r"C:\Users\Andromeda\Downloads\jerma\results\partial_scan_results.json"
OUT_DIR = r"C:\Users\Andromeda\Downloads\jerma\results"
CLIPS_DIR = os.path.join(OUT_DIR, "confirmed_clips")
COMPILATION_WAV = os.path.join(OUT_DIR, "jerma_screams_compilation.wav")
TRACKLIST_TXT = os.path.join(OUT_DIR, "compilation_tracklist.txt")

TARGET_SR = 44100
CLIP_PRE_SEC = 1.2
CLIP_DUR_SEC = 3.0
FADE_SEC = 0.025
GAP_SEC = 0.15

# Alternate editions / pre-releases that duplicate tracks already included + 03 Human (buried -22.5dB side-only)
EXCLUDE_SUBSTRINGS = [
    "ROT ft. Yuma.wav",
    "06 Liaison (pre-release)",
    "FLAVOR FOLEY - Water the Roses - 01 Water the Roses.wav",
    "ROT FOR CLOUT (UNBEATABLE Edit)",
    "BIRDBRAIN (UNBEATABLE Edit)",
    "Machine Love - UNBEATABLE Arcade",
    "02 Dyad (pre-release)",
    "07 I Wish That I Could Fall (pre-release)",
    "09 Object of Affection (pre-release)",
    "エビチャーハン!",
    "09 object of affection wip 1",
    "02 Spoken For.wav",
    "06 Clover.wav",
    "02 When Spring Comes.wav",
    "05 All I Want To Do (Gust) -idea 3-",
    "10 Autumn Every Day (Lavande Remix)",
    "05 I WISH THAT I COULD FALL -peak divide arrange-",
    "02 Destiny (Marcy Nabors Remix)",
    "04 All I Want To Do -idea 2-",
    "18 Chinatown Blues",
    "07 Aggrandicize.wav",
    "04 炜WARD ROMANCE",
    "03 weathergirl.wav",
    "08 Liaison.wav",
    "09 Too Much Autotune",
    "02 Not Quite There (feat. telebasher)",
    "Square Up.wav",
    "04 It's 2013 Again (feat. ODDEEO)",
    "02 🤼‍♀️ (-women_wrestling-) -Instrumental-",
    "01 🤼‍♀️ (-women_wrestling-)",
]

# Tracks excluded from full-mix scan_results.json above, or completely false positive for partials
PARTIAL_REJECT_SUBSTRINGS = [
    "06 Liaison (pre-release)",
    "FLAVOR FOLEY - Water the Roses - 01 Water the Roses.wav",
    "ROT FOR CLOUT (UNBEATABLE Edit)",
    "BIRDBRAIN (UNBEATABLE Edit)",
    "Machine Love - UNBEATABLE Arcade",
    "02 Dyad (pre-release)",
    "07 I Wish That I Could Fall (pre-release)",
    "09 Object of Affection (pre-release)",
    "01 Destiny.wav",
    "02 Destiny (Marcy Nabors Remix)",
    "If I Could Change.wav",
    "08 fantasize wip 1",
    "women_wrestling",
]


def is_rejected_partial_event(path: str, t_sec: float) -> bool:
    if any(sub in path for sub in PARTIAL_REJECT_SUBSTRINGS):
        return True
    bname = os.path.basename(path)
    # Visually inspected noisy/false-positive individual timestamps
    reject_windows = [
        ("03 Human.wav", [192.9791, 156.6846]),
        ("01 BUTCHER VANITY.wav", [35.6, 79.6, 93.1, 152.2]),
        ("06 Queen of Venus.wav", [112.7]),
        ("01 Dyad.wav", [254.5]),
        ("04 炜WARD ROMANCE.wav", [11.5]),
        ("05 Water the Roses.wav", [78.9]),
        ("06 Manifesto -idea 4-.wav", [26.3]),
        ("12 Machine Love.wav", [75.5]),
        ("03 weathergirl.wav", [158.6]),
        ("07 Aggrandicize.wav", [180.7]),
    ]
    for substr, times in reject_windows:
        if substr in bname and any(abs(t_sec - rt) <= 1.0 for rt in times):
            return True
    return False


def safe_slug(text: str, max_len: int = 44) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")
    return (s or "track")[:max_len]


def fmt_ts(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def is_excluded_track(path: str) -> bool:
    return any(sub in path for sub in EXCLUDE_SUBSTRINGS)


def category_sort_key(path: str) -> tuple:
    rel = path.replace("P:\\Music\\Vocal\\", "")
    if rel.startswith("FLAVOR FOLEY\\"):
        cat = 0
    elif any(
        sub in rel
        for sub in [
            "Jam Pack",
            "April 2024",
            "May 2024",
            "March 2024",
            "June 2024",
            "Initial Ideas",
        ]
    ):
        cat = 2
    else:
        cat = 1
    return (cat, os.path.basename(path).lower(), rel.lower())


def collect_confirmed_events(scan_data: dict, refined_rows: List[dict], partial_data: dict) -> List[dict]:
    refined_lookup: Dict[str, List[dict]] = defaultdict(list)
    for r in refined_rows:
        refined_lookup[r["path"]].append(r)

    by_track: Dict[str, List[dict]] = defaultdict(list)
    for h in scan_data["all_hits"]:
        if not is_excluded_track(h["path"]):
            by_track[h["path"]].append(h)

    selected: List[dict] = []
    for path, thits in by_track.items():
        thits_sorted = sorted(thits, key=lambda x: (x["detector"] == "waveform", x["zscore"]), reverse=True)
        events = []
        for h in thits_sorted:
            matched = next((ev for ev in events if abs(ev["time_sec"] - h["time_sec"]) <= 0.8), None)
            if matched is None:
                events.append({
                    "path": path,
                    "time_sec": h["time_sec"],
                    "channel": h["channel"],
                    "w_zncc": h["zncc"] if h["detector"] == "waveform" else 0.0,
                    "w_z": h["zscore"] if h["detector"] == "waveform" else 0.0,
                    "r_sc": h["zncc"] if h["detector"] == "2d_cqt" else 0.0,
                    "r_z": h["zscore"] if h["detector"] == "2d_cqt" else 0.0,
                    "pitch_st": h["pitch_st"] if h["detector"] == "2d_cqt" else 0.0,
                    "scale": h["time_stretch"] if h["detector"] == "2d_cqt" else 1.0,
                    "cut_tag": "",
                })
            else:
                if h["detector"] == "waveform" and h["zscore"] > matched["w_z"]:
                    matched["w_zncc"] = h["zncc"]
                    matched["w_z"] = h["zscore"]
                    matched["time_sec"] = h["time_sec"]
                    matched["channel"] = h["channel"]
                elif h["detector"] == "2d_cqt" and h["zscore"] > matched["r_z"]:
                    matched["r_sc"] = h["zncc"]
                    matched["r_z"] = h["zscore"]
                    matched["pitch_st"] = h["pitch_st"]
                    matched["scale"] = h["time_stretch"]

        bname = os.path.basename(path)
        for ev in events:
            t = ev["time_sec"]
            if "03 Human.wav" in bname and any(abs(t - bad) <= 1.0 for bad in (192.9791, 156.6846)):
                continue
            if "01 FIRE!!!.wav" in bname and t > 60.0:
                continue
            if "17 Dance Delightful.wav" in bname and not (ev["r_z"] >= 9.5 and abs(ev["pitch_st"] - 4.0) <= 0.5):
                continue
            if "This_feeling_is_a_clich" in bname and t < 30.0:
                continue
            if "13 BIRDBRAIN.wav" in bname and t > 210.0:
                continue

            is_confirmed = (
                (ev["w_z"] >= 13.0 and ev["w_zncc"] >= 0.25 and ev["r_z"] >= 6.5 and ev["r_sc"] >= 7.0)
                or (ev["w_z"] >= 22.0 and ev["w_zncc"] >= 0.42)
                or ("17 Dance Delightful.wav" in bname and ev["r_z"] >= 9.5 and abs(ev["pitch_st"] - 4.0) <= 0.5)
                or ("04 Nothing (with You).wav" in bname and ev["w_z"] >= 15.5 and ev["w_zncc"] >= 0.32)
                or (
                    any(k in bname for k in ["09 Object of Affection.wav", "05 Standing Up (demo).wav", "03 Pitter Patter", "04 Get Down"])
                    and ev["w_z"] >= 17.0
                    and ev["w_zncc"] >= 0.33
                    and ev["r_sc"] >= 6.5
                )
            )
            if not is_confirmed:
                continue

            for rr in refined_lookup.get(path, []):
                if abs(rr["scan_time_sec"] - ev["time_sec"]) <= 0.6:
                    ev["time_sec"] = rr["refined_time_sec"]
                    ev["pitch_st"] = rr["refined_pitch_st"]
                    ev["scale"] = rr["refined_time_stretch"]
                    break

            selected.append(ev)

    # Merge visually verified partial/cut screams from partial_scan_results.json
    for h in partial_data.get("new_wave_hits", []):
        if not ((h["max_run"] >= 4 and h["run_sum"] >= 1.79) or (h["max_run"] >= 3 and h["sub_zncc"] >= 0.65)):
            continue
        p = h["path"]
        t = h["time_sec"]
        if is_rejected_partial_event(p, t):
            continue
        if any(s["path"] == p and abs(s["time_sec"] - t) <= 0.8 for s in selected):
            continue
        selected.append({
            "path": p,
            "time_sec": t,
            "channel": h["channel"],
            "w_zncc": h["sub_zncc"],
            "w_z": h["sub_z"],
            "r_sc": 0.0,
            "r_z": 0.0,
            "pitch_st": 0.0,
            "scale": 1.0,
            "cut_tag": f" [CUT {h['span_start_ms']}-{h['span_end_ms']}ms]",
        })

    selected.sort(key=lambda e: (*category_sort_key(e["path"]), e["time_sec"]))
    return selected


def export_clip_ffmpeg(src_path: str, t_sec: float, out_wav: str) -> tuple[float, float]:
    start = max(0.0, t_sec - CLIP_PRE_SEC)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{CLIP_DUR_SEC:.3f}",
        "-i",
        src_path,
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(TARGET_SR),
        "-ac",
        "2",
        out_wav,
    ]
    subprocess.run(cmd, check=True)
    scream_offset = t_sec - start
    return start, scream_offset


def apply_fade(audio: np.ndarray, fade_samples: int) -> np.ndarray:
    out = audio.copy()
    n = min(fade_samples, len(out) // 2)
    if n > 0:
        ramp_in = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
        ramp_out = np.linspace(1.0, 0.0, n, dtype=np.float32)[:, None]
        out[:n] *= ramp_in
        out[-n:] *= ramp_out
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    with open(SCAN_JSON, "r", encoding="utf-8") as f:
        scan_data = json.load(f)
    with open(VERIFIED_JSON, "r", encoding="utf-8") as f:
        verified_rows = json.load(f)
    with open(PARTIAL_JSON, "r", encoding="utf-8") as f:
        partial_data = json.load(f)

    events = collect_confirmed_events(scan_data, verified_rows, partial_data)
    unique_tracks = len({e["path"] for e in events})
    partial_count = sum(1 for e in events if e["cut_tag"])
    print(f"Confirmed clips to export & combine: {len(events)} clips ({partial_count} new cuts/partials) across {unique_tracks} tracks.", flush=True)

    if os.path.exists(CLIPS_DIR):
        shutil.rmtree(CLIPS_DIR)
    os.makedirs(CLIPS_DIR, exist_ok=True)

    fade_samples = int(round(FADE_SEC * TARGET_SR))
    gap_buf = np.zeros((int(round(GAP_SEC * TARGET_SR)), 2), dtype=np.float32)

    pieces: List[np.ndarray] = []
    tracklist_lines: List[str] = []
    cursor_sec = 0.0

    for idx, ev in enumerate(events, 1):
        bname = os.path.basename(ev["path"])
        stem = os.path.splitext(bname)[0]
        slug = safe_slug(stem)
        ts_slug = fmt_ts(ev["time_sec"]).replace(":", "m") + "s"
        clip_name = f"{idx:03d}_{slug}_{ts_slug}.wav"
        clip_path = os.path.join(CLIPS_DIR, clip_name)

        _, scream_offset = export_clip_ffmpeg(ev["path"], ev["time_sec"], clip_path)
        audio, sr = sf.read(clip_path, dtype="float32", always_2d=True)
        if sr != TARGET_SR or audio.shape[1] != 2:
            raise RuntimeError(f"Unexpected format ({sr}Hz, {audio.shape[1]}ch) in {clip_path}")

        faded = apply_fade(audio, fade_samples)
        clip_dur = len(faded) / float(TARGET_SR)
        comp_start = cursor_sec
        comp_scream = cursor_sec + scream_offset

        if idx > 1:
            pieces.append(gap_buf)
        pieces.append(faded)
        cursor_sec += clip_dur + (GAP_SEC if idx < len(events) else 0.0)

        rel = ev["path"].replace("P:\\Music\\Vocal\\", "")
        line = (
            f"#{idx:03d} | Comp: {fmt_ts(comp_start)} (scream @ {fmt_ts(comp_scream)}) | "
            f"Orig: {fmt_ts(ev['time_sec'])} | p={ev['pitch_st']:+5.2f}st s={ev['scale']:.2f}x{ev['cut_tag']} | "
            f"{rel} | clip={clip_name}"
        )
        tracklist_lines.append(line)

    combined = np.concatenate(pieces, axis=0)
    peak = float(np.max(np.abs(combined)))
    if peak > 0.999:
        combined = combined * (0.98 / peak)

    sf.write(COMPILATION_WAV, combined, TARGET_SR, subtype="PCM_16")
    total_dur = len(combined) / float(TARGET_SR)

    header = [
        f"Jerma Screams Confirmed Compilation (Full + Verified Cuts/Partials)",
        f"Total clips: {len(events)} ({partial_count} cut/partial hits) across {unique_tracks} unique tracks",
        f"Total duration: {fmt_ts(total_dur)} ({total_dur:.2f}s) | 44100 Hz, 16-bit stereo PCM",
        f"Gap between clips: {GAP_SEC:.2f}s | Fade in/out: {FADE_SEC*1000:.0f}ms",
        "-" * 110,
    ]
    with open(TRACKLIST_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(header + tracklist_lines) + "\n")

    print(f"Exported {len(events)} clips to {CLIPS_DIR}", flush=True)
    print(f"Written compilation: {COMPILATION_WAV} (duration={fmt_ts(total_dur)}, peak={peak:.4f})", flush=True)
    print(f"Written tracklist: {TRACKLIST_TXT}", flush=True)


if __name__ == "__main__":
    main()
