import json
import os
import re
import subprocess
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage, signal

from detector import (
    BINS_PER_OCTAVE,
    DEFAULT_SR,
    HOP_LENGTH,
    N_FFT,
    N_PERSEG,
    build_query_template,
    compute_local_z_logspec,
    compute_mid_side,
    get_filterbank,
    load_audio_ffmpeg,
    load_trimmed_query,
)

RESULTS_JSON = r"C:\Users\Andromeda\Downloads\jerma\results\scan_results.json"
OUT_BASE = r"C:\Users\Andromeda\Downloads\jerma\results"
CLIPS_DIR = os.path.join(OUT_BASE, "clips")
PLOTS_DIR = os.path.join(OUT_BASE, "plots")


def safe_slug(text: str, max_len: int = 40) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")
    if not s:
        s = "track"
    return s[:max_len]


def fmt_ts(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def select_candidates(data: dict, max_candidates: int = 55) -> List[dict]:
    all_hits = data["all_hits"]
    w_hits = sorted(
        [h for h in all_hits if h["detector"] == "waveform"],
        key=lambda h: h["zscore"],
        reverse=True,
    )
    c_hits_valid = [h for h in all_hits if h["detector"] == "2d_cqt" and h["zncc"] >= 7.0]
    top_c_z = sorted(c_hits_valid, key=lambda h: h["zscore"], reverse=True)
    top_c_score = sorted(c_hits_valid, key=lambda h: h["zncc"], reverse=True)

    # Deduplicate each list separately first so neither detector starves the other
    def dedup_take(src: List[dict], limit: int) -> List[dict]:
        out: List[dict] = []
        for h in src:
            if not any(u["path"] == h["path"] and abs(u["time_sec"] - h["time_sec"]) <= 0.8 for u in out):
                out.append(h)
                if len(out) >= limit:
                    break
        return out

    pool = dedup_take(w_hits, 25) + dedup_take(top_c_z, 25) + dedup_take(top_c_score, 15)

    deduped: List[dict] = []
    for h in pool:
        dup = False
        for d in deduped:
            if d["path"] == h["path"] and abs(d["time_sec"] - h["time_sec"]) <= 0.8:
                if h["detector"] == "waveform":
                    d["waveform_zncc"] = max(d.get("waveform_zncc") or 0.0, h["zncc"])
                    d["waveform_zscore"] = max(d.get("waveform_zscore") or 0.0, h["zscore"])
                if h["detector"] == "2d_cqt":
                    if d.get("ridge_zscore") is None or h["zscore"] > d["ridge_zscore"]:
                        d["ridge_score"] = h["zncc"]
                        d["ridge_zscore"] = h["zscore"]
                        d["pitch_st"] = h["pitch_st"]
                        d["time_stretch"] = h["time_stretch"]
                dup = True
                break
        if not dup:
            entry = dict(h)
            if h["detector"] == "waveform":
                entry["waveform_zncc"] = h["zncc"]
                entry["waveform_zscore"] = h["zscore"]
            else:
                entry["ridge_score"] = h["zncc"]
                entry["ridge_zscore"] = h["zscore"]
            deduped.append(entry)

    # Also attach any matching 2D ridge or waveform hit from all_hits for the selected candidates
    for d in deduped:
        for h in all_hits:
            if h["path"] == d["path"] and abs(h["time_sec"] - d["time_sec"]) <= 0.8:
                if h["detector"] == "waveform" and h["zscore"] > (d.get("waveform_zscore") or 0.0):
                    d["waveform_zncc"] = h["zncc"]
                    d["waveform_zscore"] = h["zscore"]
                elif h["detector"] == "2d_cqt" and h["zscore"] > (d.get("ridge_zscore") or 0.0):
                    d["ridge_score"] = h["zncc"]
                    d["ridge_zscore"] = h["zscore"]
                    if d["detector"] == "waveform":
                        d["pitch_st"] = h["pitch_st"]
                        d["time_stretch"] = h["time_stretch"]

    def final_sort_key(d):
        w_z = d.get("waveform_zscore") or 0.0
        r_z = d.get("ridge_zscore") or 0.0
        has_both = 1 if (w_z >= 15.0 and r_z >= 8.0) else 0
        return (has_both, max(w_z, r_z * 2.5), d["zscore"])

    deduped.sort(key=final_sort_key, reverse=True)
    return deduped[:max_candidates]


def compute_raw_logspec(x: np.ndarray, sr: int = DEFAULT_SR) -> np.ndarray:
    W, _ = get_filterbank(sr=sr)
    _, _, Zxx = signal.stft(
        x,
        fs=sr,
        window="hann",
        nperseg=N_PERSEG,
        noverlap=N_PERSEG - HOP_LENGTH,
        nfft=N_FFT,
        boundary="zeros",
        padded=True,
    )
    S = W @ np.abs(Zxx).astype(np.float32)
    return np.log1p(200.0 * S).astype(np.float32)


def refine_candidate(
    sig: np.ndarray,
    q_active: np.ndarray,
    q_kernel: np.ndarray,
    q_patch: np.ndarray,
    q_fbin_start: int,
    t_est: float,
    pitch_est: float,
    scale_est: float,
    sr: int = DEFAULT_SR,
) -> dict:
    pad_sec = 0.8
    win_start_sec = max(0.0, t_est - 0.8 - pad_sec)
    win_end_sec = min(len(sig) / sr, t_est + 2.0 + pad_sec)
    s0 = int(round(win_start_sec * sr))
    s1 = int(round(win_end_sec * sr))
    seg = sig[s0:s1]

    spec = compute_local_z_logspec(seg, sr=sr)
    raw_spec = compute_raw_logspec(seg, sr=sr)

    t_rel_min = max(0.0, (t_est - 0.5) - win_start_sec)
    t_rel_max = max(t_rel_min + 0.1, (t_est + 0.5) - win_start_sec)
    f_min_frame = int(round(t_rel_min * sr / HOP_LENGTH))
    f_max_frame = min(spec.shape[1] - 1, int(round(t_rel_max * sr / HOP_LENGTH)))

    best = {
        "score": -1e9,
        "time_sec": t_est,
        "pitch_st": pitch_est,
        "time_stretch": scale_est,
        "Qt": q_patch,
        "r0": q_fbin_start,
        "t0_frame": f_min_frame,
    }

    pitch_offsets = np.linspace(-1.0, 1.0, 9)  # 0.25 st steps
    scale_factors = [0.88, 0.91, 0.94, 0.97, 1.00, 1.03, 1.06, 1.09, 1.12]

    for sf in scale_factors:
        sc = float(np.clip(scale_est * sf, 0.40, 2.20))
        Ks_base = ndimage.zoom(q_kernel, (1.0, sc), order=1)
        Qs_base = ndimage.zoom(q_patch, (1.0, sc), order=1)
        for dp in pitch_offsets:
            p_cand = pitch_est + float(dp)
            if p_cand < -13.0 or p_cand > 13.0:
                continue
            r_float = q_fbin_start + p_cand * (BINS_PER_OCTAVE / 12.0)
            r_int = int(np.floor(r_float))
            frac_r = r_float - r_int
            if r_int < 0 or r_int + q_kernel.shape[0] + 1 >= spec.shape[0]:
                continue

            if abs(frac_r) > 1e-4:
                Ks = ndimage.shift(Ks_base, (frac_r, 0.0), order=1, mode="nearest")
                Qt = ndimage.shift(Qs_base, (frac_r, 0.0), order=1, mode="nearest")
            else:
                Ks = Ks_base
                Qt = Qs_base

            fq, tq = Ks.shape
            if f_min_frame + tq >= spec.shape[1]:
                continue
            k_norm = float(np.linalg.norm(Ks))
            if k_norm < 1e-9:
                continue
            Ks_n = (Ks / k_norm).astype(np.float64)

            t_hi = min(f_max_frame, spec.shape[1] - tq - 1)
            for tf in range(f_min_frame, t_hi + 1):
                patch = spec[r_int : r_int + fq, tf : tf + tq].astype(np.float64)
                val = float(np.sum(patch * Ks_n))
                if val > best["score"]:
                    best = {
                        "score": val,
                        "time_sec": win_start_sec + tf * HOP_LENGTH / sr,
                        "pitch_st": p_cand,
                        "time_stretch": sc,
                        "Qt": Qt,
                        "r0": r_int,
                        "t0_frame": tf,
                    }

    # Resampled waveform bandpass ZNCC check using implied pitch-speed ratio
    speed = 2.0 ** (best["pitch_st"] / 12.0)
    new_len = max(64, int(round(len(q_active) / speed)))
    q_resamp = signal.resample(q_active, new_len).astype(np.float64)
    sos = signal.butter(4, [450.0, 4500.0], btype="bandpass", fs=sr, output="sos")
    q_bp = signal.sosfiltfilt(sos, q_resamp)
    q_bp0 = q_bp - np.mean(q_bp)
    q_bp_norm = float(np.linalg.norm(q_bp0))

    seg_bp = signal.sosfiltfilt(sos, seg.astype(np.float64))
    t_center_rel = best["time_sec"] - win_start_sec
    c_lo = max(0, int(round((t_center_rel - 0.6) * sr)))
    c_hi = min(len(seg_bp), int(round((t_center_rel + 0.6) * sr)) + len(q_bp0))
    resamp_w_zncc = 0.0
    if c_hi - c_lo > len(q_bp0) + 10 and q_bp_norm > 1e-9:
        sub = seg_bp[c_lo:c_hi]
        N = len(q_bp0)
        num = signal.fftconvolve(sub, q_bp0[::-1], mode="valid")
        cs1 = np.concatenate(([0.0], np.cumsum(sub)))
        cs2 = np.concatenate(([0.0], np.cumsum(sub * sub)))
        var = np.maximum((cs2[N:] - cs2[:-N]) - ((cs1[N:] - cs1[:-N]) ** 2) / N, 1e-12)
        resamp_w_zncc = float(np.max(np.abs(num) / (np.sqrt(var) * q_bp_norm)))

    best["resampled_wave_zncc"] = resamp_w_zncc
    best["spec"] = spec
    best["raw_spec"] = raw_spec
    best["win_start_sec"] = win_start_sec
    return best


def export_clip_ffmpeg(src_path: str, t_sec: float, out_wav: str):
    start = max(0.0, t_sec - 1.2)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-ss",
        f"{start:.3f}",
        "-t",
        "3.000",
        "-i",
        src_path,
        "-acodec",
        "pcm_s16le",
        "-ar",
        "44100",
        "-ac",
        "2",
        out_wav,
    ]
    subprocess.run(cmd, check=True)


def plot_candidate(cand: dict, refined: dict, out_png: str, rank: int):
    Qt = refined["Qt"]
    spec = refined["spec"]
    raw_spec = refined["raw_spec"]
    r0 = refined["r0"]
    t0 = refined["t0_frame"]
    fq, tq = Qt.shape

    margin_t = int(round(0.30 * DEFAULT_SR / HOP_LENGTH))
    margin_f = 8
    f_lo = max(0, r0 - margin_f)
    f_hi = min(spec.shape[0], r0 + fq + margin_f)
    t_lo = max(0, t0 - margin_t)
    t_hi = min(spec.shape[1], t0 + tq + margin_t)

    patch_w = spec[f_lo:f_hi, t_lo:t_hi]
    patch_raw = raw_spec[f_lo:f_hi, t_lo:t_hi]

    qt_disp = np.zeros((f_hi - f_lo, tq), dtype=np.float32)
    qt_disp[r0 - f_lo : r0 - f_lo + fq, :] = Qt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)

    axes[0].imshow(qt_disp, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=3.5)
    axes[0].set_title(f"Query Local-Z\n(pitch {refined['pitch_st']:+.2f}st, scale {refined['time_stretch']:.2f}x)")
    axes[0].set_xlabel("Template frames")
    axes[0].set_ylabel("Log-freq bin (E3 + k/24 oct)")

    axes[1].imshow(patch_w, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=3.5)
    rect = patches.Rectangle((t0 - t_lo, r0 - f_lo), tq, fq, linewidth=1.8, edgecolor="lime", facecolor="none")
    axes[1].add_patch(rect)
    w_info = f" | W_Z={cand['waveform_zscore']:.1f}" if cand.get("waveform_zscore") else ""
    axes[1].set_title(
        f"Track Local-Z ({cand['channel']})\nRidge={refined['score']:.2f} | ScanZ={cand['zscore']:.1f}{w_info} | ResW={refined['resampled_wave_zncc']:.3f}"
    )
    axes[1].set_xlabel(f"Window around {fmt_ts(refined['time_sec'])}")

    axes[2].imshow(patch_raw, origin="lower", aspect="auto", cmap="magma")
    rect2 = patches.Rectangle((t0 - t_lo, r0 - f_lo), tq, fq, linewidth=1.8, edgecolor="cyan", facecolor="none")
    axes[2].add_patch(rect2)
    axes[2].set_title("Track Raw Log-Magnitude\n(unwhitened)")
    axes[2].set_xlabel("Track frames")

    track_name = os.path.basename(cand["path"])
    fig.suptitle(f"#{rank:02d} | {track_name} @ {fmt_ts(refined['time_sec'])} ({refined['time_sec']:.3f}s)", fontsize=11)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def plot_summary_grid(entries: List[dict], start_idx: int, end_idx: int, out_png: str):
    subset = entries[start_idx:end_idx]
    n = len(subset)
    if n == 0:
        return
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
        global_rank = start_idx + idx + 1
        ref = item["refined"]
        cand = item["cand"]
        Qt = ref["Qt"]
        spec = ref["spec"]
        r0, t0 = ref["r0"], ref["t0_frame"]
        fq, tq = Qt.shape
        mt = int(round(0.25 * DEFAULT_SR / HOP_LENGTH))
        mf = 6
        f_lo = max(0, r0 - mf)
        f_hi = min(spec.shape[0], r0 + fq + mf)
        t_lo = max(0, t0 - mt)
        t_hi = min(spec.shape[1], t0 + tq + mt)

        qt_disp = np.zeros((f_hi - f_lo, tq), dtype=np.float32)
        qt_disp[r0 - f_lo : r0 - f_lo + fq, :] = Qt

        ax_q.imshow(qt_disp, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=3.5)
        ax_q.set_title(f"#{global_rank} ({ref['pitch_st']:+.1f}st/{ref['time_stretch']:.2f}x)", fontsize=8)
        ax_q.set_xticks([])
        ax_q.set_yticks([])

        ax_t.imshow(spec[f_lo:f_hi, t_lo:t_hi], origin="lower", aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=3.5)
        rect = patches.Rectangle((t0 - t_lo, r0 - f_lo), tq, fq, linewidth=1.4, edgecolor="lime", facecolor="none")
        ax_t.add_patch(rect)
        bname = os.path.basename(cand["path"])
        if len(bname) > 22:
            bname = bname[:19] + "..."
        ax_t.set_title(f"{bname} @ {fmt_ts(ref['time_sec'])}\nR={ref['score']:.2f} Z={cand['zscore']:.1f}", fontsize=8)
        ax_t.set_xticks([])
        ax_t.set_yticks([])

    fig.suptitle(f"Candidates #{start_idx + 1}-#{start_idx + n}: Query Local-Z (left) vs Track Local-Z (right)", fontsize=13)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(CLIPS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    query_path = data["query_path"]
    q_full, q_active, trim_start, active_dur = load_trimmed_query(query_path, sr=DEFAULT_SR)
    q_kernel, q_patch, q_fbin_start = build_query_template(q_full, trim_start, active_dur, sr=DEFAULT_SR)

    candidates = select_candidates(data, max_candidates=55)
    print(f"Selected {len(candidates)} unique candidate locations for fine verification.", flush=True)

    audio_cache: Dict[str, tuple] = {}
    verified = []

    for idx, cand in enumerate(candidates, 1):
        path = cand["path"]
        if path not in audio_cache:
            L, R = load_audio_ffmpeg(path, sr=DEFAULT_SR)
            mid, side = compute_mid_side(L, R)
            audio_cache[path] = (mid, side)
        mid, side = audio_cache[path]
        sig = mid if cand["channel"] == "mid" else side

        refined = refine_candidate(
            sig,
            q_active,
            q_kernel,
            q_patch,
            q_fbin_start,
            cand["time_sec"],
            cand["pitch_st"],
            cand["time_stretch"],
            sr=DEFAULT_SR,
        )

        slug = safe_slug(os.path.splitext(os.path.basename(path))[0])
        ts_slug = fmt_ts(refined["time_sec"]).replace(":", "m") + "s"
        clip_name = f"cand_{idx:02d}_{slug}_{ts_slug}.wav"
        plot_name = f"cand_{idx:02d}_{slug}_{ts_slug}.png"
        clip_path = os.path.join(CLIPS_DIR, clip_name)
        plot_path = os.path.join(PLOTS_DIR, plot_name)

        export_clip_ffmpeg(path, refined["time_sec"], clip_path)
        plot_candidate(cand, refined, plot_path, idx)

        verified.append({"cand": cand, "refined": refined, "clip": clip_path, "plot": plot_path})

    # Generate summary grids in chunks of 16
    for g_idx, start_i in enumerate(range(0, len(verified), 16), 1):
        end_i = min(len(verified), start_i + 16)
        grid_path = os.path.join(PLOTS_DIR, f"top_candidates_grid_{g_idx}.png")
        plot_summary_grid(verified, start_i, end_i, grid_path)
        print(f"Saved summary grid: {grid_path}", flush=True)

    summary_rows = []
    print(f"\n{'#':>2} | {'Track':38s} | {'Time':8s} | {'RefSc':6s} | {'ScanZ':6s} | {'W_Z':5s} | {'Pitch':7s} | {'Scale':5s} | {'ResW':6s} | {'Ch':4s}", flush=True)
    print("-" * 110, flush=True)
    for rank, item in enumerate(verified, 1):
        c = item["cand"]
        r = item["refined"]
        name = os.path.basename(c["path"])
        if len(name) > 38:
            name = name[:35] + "..."
        wz = c.get("waveform_zscore") or 0.0
        print(
            f"{rank:2d} | {name:38s} | {fmt_ts(r['time_sec']):8s} | {r['score']:6.3f} | "
            f"{c['zscore']:6.2f} | {wz:5.1f} | {r['pitch_st']:+5.2f}st | {r['time_stretch']:5.2f} | "
            f"{r['resampled_wave_zncc']:6.4f} | {c['channel']:4s}",
            flush=True,
        )
        summary_rows.append({
            "rank": rank,
            "path": c["path"],
            "detector": c["detector"],
            "channel": c["channel"],
            "scan_time_sec": c["time_sec"],
            "refined_time_sec": round(r["time_sec"], 4),
            "timestamp_mmss": fmt_ts(r["time_sec"]),
            "refined_ridge_score": round(r["score"], 4),
            "scan_zscore": c["zscore"],
            "waveform_zncc": c.get("waveform_zncc"),
            "waveform_zscore": c.get("waveform_zscore"),
            "ridge_score": c.get("ridge_score"),
            "ridge_zscore": c.get("ridge_zscore"),
            "refined_pitch_st": round(r["pitch_st"], 3),
            "refined_time_stretch": round(r["time_stretch"], 3),
            "resampled_wave_zncc": round(r["resampled_wave_zncc"], 5),
            "clip_path": item["clip"],
            "plot_path": item["plot"],
        })

    out_summary = os.path.join(OUT_BASE, "verified_candidates.json")
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, ensure_ascii=False, indent=2)
    print(f"\nSaved verified summary to {out_summary}", flush=True)


if __name__ == "__main__":
    main()
