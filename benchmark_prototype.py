import json
from pathlib import Path
import detector as baseline
import detector_prototype as prototype

ROOT = Path(r"P:\Music\Vocal\Jamie Paige")
REFERENCE = {
    "ROT FOR CLOUT": [0.7, 1.2, 45.8, 109.9, 165.8, 188.1],
    "Object of Affection": [156, 215, 232],
    "Clouddrop": [282],
    "Dance Delightful": [26, 32, 37, 43, 112],
    "People Posture Play Pretend": [48, 84, 160, 172, 207, 254],
    "Ride on Time (Jamie Paige Arrange)": [40, 55, 108, 124, 169, 185, 200, 215]
}

def select(name, files):
    matches = [p for p in files if name.casefold() in p.stem.casefold()]
    if name in ("ROT FOR CLOUT", "Object of Affection", "Clouddrop", "Dance Delightful"):
        preferred = [p for p in matches if "Constant Companions (Deluxe Edition)" in str(p)]
    else:
        preferred = [p for p in matches if "Jam Pack" not in str(p) and name.casefold() in p.stem.casefold().split(' - ')[-1]]
    return sorted(preferred or matches, key=lambda p: len(str(p)))[0]

def assess(hits, expected, tolerance=1.1):
    candidates = sorted(hits, key=lambda h: h["zscore"], reverse=True)
    unmatched = list(range(len(candidates)))
    matched = []
    for t in expected:
        eligible = [i for i in unmatched if abs(candidates[i]["time_sec"] - t) <= tolerance]
        if eligible:
            i = min(eligible, key=lambda i: abs(candidates[i]["time_sec"] - t))
            unmatched.remove(i)
            matched.append({"expected_sec":t, "found_sec":candidates[i]["time_sec"], "score":candidates[i]["zscore"], "detector": candidates[i]["detector"]})
    return matched

def main():
    files = list(ROOT.rglob("*.wav"))
    q, active, trim, duration = baseline.load_trimmed_query("JERMA SCREAMS.wav")
    kernel, _, fbin = baseline.build_query_template(q, trim, duration)
    original = json.loads(Path("results/scan_results.json").read_text(encoding="utf8"))
    base_hits = original["all_hits"]
    report = {"settings": {"min_sep_sec": 0.25, "top_k": 80}, "tracks": []}
    for song, times in REFERENCE.items():
        path = select(song, files)
        orig_hits = [h for h in base_hits if h["path"].casefold() == str(path).casefold()]
        updated = prototype.scan_single_file(str(path), active, kernel, fbin)
        old_matched = assess(orig_hits, times)
        new_matched = assess(updated["hits"], times)
        entry = {"song":song, "path":str(path), "expected":times, "baseline":old_matched, "prototype":new_matched, "baseline_candidates":len(orig_hits), "prototype_candidates":len(updated["hits"])}
        report["tracks"].append(entry)
        print(f"{song}: baseline {len(old_matched)}/{len(times)}, prototype {len(new_matched)}/{len(times)}, raw candidates {len(orig_hits)} -> {len(updated['hits'])}", flush=True)
    report["summary"] = {"expected": sum(len(t) for t in REFERENCE.values()), "baseline":sum(len(t["baseline"]) for t in report["tracks"]), "prototype":sum(len(t["prototype"]) for t in report["tracks"])}
    dest = Path("results/detector_prototype_benchmark.json")
    dest.write_text(json.dumps(report, indent=2), encoding="utf8")
    print("SUMMARY",report["summary"],"Saved:",dest,flush=True)

if __name__ == "__main__":
    main()
