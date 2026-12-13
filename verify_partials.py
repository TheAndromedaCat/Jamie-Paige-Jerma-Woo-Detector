import json
import os
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from detector import (
    BINS_PER_OCTAVE,
    DEFAULT_SR,
    HOP_LENGTH,
    build_query_template,
    compute_local_z_logspec,
    compute_mid_side,
    load_audio_ffmpeg,
    load_trimmed_query,
)

PARTIAL_JSON = r"C:\Users\Andromeda\Downloads\jerma\results\partial_scan_results.json"
QUERY_PATH = r"C:\Users\Andromeda\Downloads\jerma\JERMA SCREAMS.wav"
PLOTS_DIR = r"C:\Users\Andromeda\Downloads\jerma\results\plots"


def fmt_ts(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def plot_partial_grid(entries: List[dict], q_patch: np.ndarray, q_fbin_start: int, title_prefix: str, out_prefix: str):
    if not entries:
        return
    for g_idx, start_i in enumerate(range(0, len(entries), 16), 1):
        subset = entries[start_i : start_i + 16]
        n = len(subset)
        cols = 4
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols * 2, figsize=(20, 3.2 * rows), constrained_layout=True)
        if rows == 1:
            axes = np.expand_dims(axes, axis=0)

        for idx in range(rows * cols):
            r = idx // cols
            c = (idx % cols) * 2
            ax_q = axes[r, c]
            ax_t = axes[r, c + 1]
            if idx >= n:
                ax_q.axis("off")
                ax_t.axis("off")
                continue

            item = subset[idx]
            h = item["hit"]
            spec = item["spec"]
            pitch_st = h.get("pitch_st", 0.0)
            scale = h.get("time_stretch", 1.0)
            Qt = q_patch if abs(scale - 1.0) < 1e-4 else ndimage.zoom(q_patch, (1.0, scale), order=1)
            fq, tq = Qt.shape

            r0 = int(np.clip(round(q_fbin_start + pitch_st * (BINS_PER_OCTAVE / 12.0)), 0, spec.shape[0] - fq))
            t0 = int(np.clip(round(h["time_sec"] * DEFAULT_SR / HOP_LENGTH), 0, max(0, spec.shape[1] - tq - 1)))

            mt = int(round(0.25 * DEFAULT_SR / HOP_LENGTH))
            mf = 6
            f_lo = max(0, r0 - mf)
            f_hi = min(spec.shape[0], r0 + fq + mf)
            t_lo = max(0, t0 - mt)
            t_hi = min(spec.shape[1], t0 + tq + mt)

            qt_disp = np.zeros((f_hi - f_lo, tq), dtype=np.float32)
            qt_disp[r0 - f_lo : r0 - f_lo + fq, :] = Qt

            ax_q.imshow(qt_disp, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=3.5)
            if "span_start_ms" in h:
                s_fr = h["span_start_ms"] / 1000.0 * DEFAULT_SR / HOP_LENGTH
                e_fr = h["span_end_ms"] / 1000.0 * DEFAULT_SR / HOP_LENGTH
                sub_rect = patches.Rectangle((s_fr, r0 - f_lo), max(1.0, e_fr - s_fr), fq, linewidth=1.4, edgecolor="cyan", facecolor="none")
                ax_q.add_patch(sub_rect)
                ax_q.set_title(f"#{start_i+idx+1} [{h['span_start_ms']}-{h['span_end_ms']}ms]", fontsize=8)
            else:
                ax_q.set_title(f"#{start_i+idx+1} ({pitch_st:+.1f}st/{scale:.2f}x)", fontsize=8)
            ax_q.set_xticks([])
            ax_q.set_yticks([])

            ax_t.imshow(spec[f_lo:f_hi, t_lo:t_hi], origin="lower", aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=3.5)
            rect = patches.Rectangle((t0 - t_lo, r0 - f_lo), tq, fq, linewidth=1.3, edgecolor="lime", facecolor="none")
            ax_t.add_patch(rect)
            if "span_start_ms" in h:
                s_fr = (t0 - t_lo) + h["span_start_ms"] / 1000.0 * DEFAULT_SR / HOP_LENGTH
                e_fr = (t0 - t_lo) + h["span_end_ms"] / 1000.0 * DEFAULT_SR / HOP_LENGTH
                sub_rect2 = patches.Rectangle((s_fr, r0 - f_lo), max(1.0, e_fr - s_fr), fq, linewidth=1.5, edgecolor="cyan", facecolor="none")
                ax_t.add_patch(sub_rect2)
                stat = f"run={h['max_run']} sum={h['run_sum']:.2f} ({h['channel']})"
            else:
                stat = f"{h['slice']} sc={h['score']:.1f} z={h['zscore']:.1f} ({h['channel']})"

            bname = os.path.basename(h["path"])
            if len(bname) > 22:
                bname = bname[:19] + "..."
            ax_t.set_title(f"{bname} @ {fmt_ts(h['time_sec'])}\n{stat}", fontsize=8)
            ax_t.set_xticks([])
            ax_t.set_yticks([])

        out_png = os.path.join(PLOTS_DIR, f"{out_prefix}_{g_idx}.png")
        fig.suptitle(f"{title_prefix} (#{start_i+1}-#{start_i+n})", fontsize=13)
        fig.savefig(out_png, dpi=140)
        plt.close(fig)
        print(f"Saved {out_png}", flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(PLOTS_DIR, exist_ok=True)
    with open(PARTIAL_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    q_full, _, trim_start, active_dur = load_trimmed_query(QUERY_PATH, sr=DEFAULT_SR)
    _, q_patch, q_fbin_start = build_query_template(q_full, trim_start, active_dur, sr=DEFAULT_SR)

    skip_subs = [
        "06 Liaison (pre-release)",
        "FLAVOR FOLEY - Water the Roses - 01 Water the Roses.wav",
    ]
    new_wave = [
        h
        for h in data["new_wave_hits"]
        if ((h["max_run"] >= 4 and h["run_sum"] >= 1.79) or (h["max_run"] >= 3 and h["sub_zncc"] >= 0.65))
        and not any(s in h["path"] for s in skip_subs)
        and not ("03 Human.wav" in h["path"] and any(abs(h["time_sec"] - bad) <= 1.0 for bad in (192.9791, 156.6846)))
    ]
    print(f"Filtered strong new partial hits to inspect: {len(new_wave)}", flush=True)
    new_ridge = data["new_ridge_hits"][:24]

    audio_cache: Dict[str, tuple] = {}

    def load_spec_window(h: dict) -> np.ndarray:
        p = h["path"]
        if p not in audio_cache:
            L, R = load_audio_ffmpeg(p, sr=DEFAULT_SR)
            audio_cache[p] = compute_mid_side(L, R)
        mid, side = audio_cache[p]
        sig = mid if h["channel"] == "mid" else side
        return compute_local_z_logspec(sig, sr=DEFAULT_SR)

    wave_entries = [{"hit": h, "spec": load_spec_window(h)} for h in new_wave]
    ridge_entries = [{"hit": h, "spec": load_spec_window(h)} for h in new_ridge]

    plot_partial_grid(wave_entries, q_patch, q_fbin_start, "NEW Waveform Partial Hits", "partial_new_grid_wave")
    plot_partial_grid(ridge_entries, q_patch, q_fbin_start, "NEW 2D Pitch-Shifted Half Hits", "partial_new_grid_ridge")


if __name__ == "__main__":
    main()
