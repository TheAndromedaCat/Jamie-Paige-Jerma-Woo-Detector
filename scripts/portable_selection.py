from collections import defaultdict
from typing import Dict, List

def collect_confirmed_events(scan_data: dict, refined_rows: List[dict], partial_data: dict) -> List[dict]:
    refined_lookup: Dict[str, List[dict]] = defaultdict(list)
    for r in refined_rows:
        refined_lookup[r["path"]].append(r)

    by_track: Dict[str, List[dict]] = defaultdict(list)
    for h in scan_data["all_hits"]:
        if True:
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

        for ev in events:
            is_confirmed = (
                (ev['w_z'] >= 13 and ev['w_zncc'] >= .25 and ev['r_z'] >= 6.5 and ev['r_sc'] >= 7)
                or (ev['w_z'] >= 22 and ev['w_zncc'] >= .42)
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
        if False:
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

    selected.sort(key=lambda e: (e["path"].casefold(), e["time_sec"]))
    return selected



def select(full, partial):
    return collect_confirmed_events({"all_hits": full}, [], {"new_wave_hits": partial})
