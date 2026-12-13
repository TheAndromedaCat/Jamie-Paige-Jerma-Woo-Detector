import os
import sys
import time
import numpy as np
import librosa
from scipy import signal

from detector import (
    DEFAULT_SR,
    load_audio_ffmpeg,
    compute_mid_side,
    load_trimmed_query,
    build_query_template,
    compute_local_z_logspec,
    detect_waveform,
    detect_2d_cqt,
)

QUERY_PATH = r"C:\Users\Andromeda\Downloads\jerma\JERMA SCREAMS.wav"

TRACKS = [
    r"P:\Music\Vocal\Jamie Paige\Constant Companions (Deluxe Edition)\03 ROT FOR CLOUT.wav",
    r"P:\Music\Vocal\Jamie Paige\Constant Companions (Deluxe Edition)\13 BIRDBRAIN.wav",
    r"P:\Music\Vocal\FLAVOR FOLEY\Cardiac Contrepoint\FLAVOR FOLEY - CARDIAC CONTREPOINT - 01 BUTCHER VANITY.wav",
    r"P:\Music\Vocal\Apple's Eye\ROT\ROT ft. Yuma.wav",
]


def local_rms(sig: np.ndarray, center_sec: float, sr: int = DEFAULT_SR, win_sec: float = 2.0) -> float:
    c = int(round(center_sec * sr))
    half = int(round(0.5 * win_sec * sr))
    lo = max(0, c - half)
    hi = min(len(sig), c + half)
    seg = sig[lo:hi]
    return float(np.sqrt(np.mean(seg * seg)))


def make_variant(q_active: np.ndarray, kind: str, sr: int = DEFAULT_SR) -> tuple[np.ndarray, float, float]:
    """Return (variant_waveform, expected_pitch_st, expected_dur_scale)."""
    if kind == "exact":
        return q_active.copy(), 0.0, 1.0
    if kind == "pitch_-7":
        y = librosa.effects.pitch_shift(q_active.astype(np.float32), sr=sr, n_steps=-7.0, n_fft=512)
        return y, -7.0, 1.0
    if kind == "pitch_+5":
        y = librosa.effects.pitch_shift(q_active.astype(np.float32), sr=sr, n_steps=5.0, n_fft=512)
        return y, 5.0, 1.0
    if kind == "pitch_+10":
        y = librosa.effects.pitch_shift(q_active.astype(np.float32), sr=sr, n_steps=10.0, n_fft=512)
        return y, 10.0, 1.0
    if kind == "stretch_0.65x":
        y = librosa.effects.time_stretch(q_active.astype(np.float32), rate=1.0 / 0.65, n_fft=512)
        return y, 0.0, 0.65
    if kind == "stretch_1.50x":
        y = librosa.effects.time_stretch(q_active.astype(np.float32), rate=1.0 / 1.50, n_fft=512)
        return y, 0.0, 1.50
    if kind == "resample_0.75x":
        new_len = int(round(len(q_active) / 0.75))
        y = signal.resample(q_active, new_len).astype(np.float32)
        return y, float(12.0 * np.log2(0.75)), 1.0 / 0.75
    if kind == "resample_1.35x":
        new_len = int(round(len(q_active) / 1.35))
        y = signal.resample(q_active, new_len).astype(np.float32)
        return y, float(12.0 * np.log2(1.35)), 1.0 / 1.35
    raise ValueError(kind)


def run_benchmark():
    print("\n================ RIDGE-MASKED LOCAL-Z BENCHMARK ================", flush=True)
    q_full, q_active, trim_start, active_dur = load_trimmed_query(QUERY_PATH, sr=DEFAULT_SR)
    print(f"Query trimmed: start={trim_start:.4f}s, active_dur={active_dur:.4f}s, samples={len(q_active)}", flush=True)
    q_kernel, q_patch, q_fbin_start = build_query_template(q_full, trim_start, active_dur, sr=DEFAULT_SR)
    print(f"Query kernel shape: {q_kernel.shape}, q_fbin_start={q_fbin_start}", flush=True)

    loaded_tracks = []
    for p in TRACKS:
        L, R = load_audio_ffmpeg(p, sr=DEFAULT_SR)
        mid, _ = compute_mid_side(L, R)
        w_base = detect_waveform(mid, q_active, sr=DEFAULT_SR, channel="mid", top_k=25)
        spec_base = compute_local_z_logspec(mid, sr=DEFAULT_SR)
        c_base = detect_2d_cqt(spec_base, q_kernel, q_fbin_start, sr=DEFAULT_SR, channel="mid", top_k=25)

        # Mask any pre-existing strong real hits (waveform z >= 8.0 or 2d_cqt z >= 7.5)
        real_times = sorted(
            {
                round(h.time_sec, 1)
                for h in w_base
                if h.zscore >= 8.0
            }
            | {
                round(h.time_sec, 1)
                for h in c_base
                if h.zscore >= 7.5
            }
        )
        if real_times:
            for rt in real_times:
                s0 = max(0, int((rt - 1.5) * DEFAULT_SR))
                s1 = min(len(mid), int((rt + 1.5) * DEFAULT_SR))
                L[s0:s1] = 0.0
                R[s0:s1] = 0.0
                mid[s0:s1] = 0.0
            w_base = detect_waveform(mid, q_active, sr=DEFAULT_SR, channel="mid", top_k=25)
            spec_base = compute_local_z_logspec(mid, sr=DEFAULT_SR)
            c_base = detect_2d_cqt(spec_base, q_kernel, q_fbin_start, sr=DEFAULT_SR, channel="mid", top_k=25)
            print(f"  [Masked pre-existing strong hit(s) at {real_times}s in {os.path.basename(p)}]", flush=True)

        loaded_tracks.append({
            "name": os.path.basename(p),
            "L": L,
            "R": R,
            "mid": mid,
            "masked_times": real_times,
            "base_w_max": w_base[0].zncc if w_base else 0.0,
            "base_c_max": c_base[0].zncc if c_base else 0.0,
            "base_c_z": c_base[0].zscore if c_base else 0.0,
        })
        print(
            f"Baseline {os.path.basename(p)[:34]:34s} | "
            f"W_max={w_base[0].zncc:.4f} (z={w_base[0].zscore:.1f}) | "
            f"2D_max={c_base[0].zncc:.2f} (z={c_base[0].zscore:.1f})",
            flush=True,
        )

    cases = [
        ("exact_-6dB", "exact", -6.0, "center", 0, 45.0),
        ("exact_-12dB", "exact", -12.0, "center", 1, 75.0),
        ("exact_-18dB", "exact", -18.0, "center", 2, 105.0),
        ("exact_-24dB", "exact", -24.0, "center", 3, 45.0),
        ("pitch_-7st_-12dB", "pitch_-7", -12.0, "center", 0, 75.0),
        ("pitch_+5st_-12dB", "pitch_+5", -12.0, "center", 1, 105.0),
        ("pitch_+10st_-12dB", "pitch_+10", -12.0, "center", 2, 45.0),
        ("stretch_0.65x_-12dB", "stretch_0.65x", -12.0, "center", 3, 75.0),
        ("stretch_1.50x_-12dB", "stretch_1.50x", -12.0, "center", 0, 105.0),
        ("resample_0.75x_-12dB", "resample_0.75x", -12.0, "center", 1, 45.0),
        ("resample_1.35x_-12dB", "resample_1.35x", -12.0, "center", 2, 75.0),
        ("pan_left_-15dB", "exact", -15.0, "left", 3, 105.0),
    ]

    print(
        f"\n{'Case':22s} | {'Track':18s} | {'Inj(s)':6s} | {'Det':4s} | {'Rank':4s} | "
        f"{'Err(ms)':7s} | {'Score':6s} | {'Z':5s} | {'Pitch':6s} | {'Scale':5s} | {'BeatFP':6s}",
        flush=True,
    )
    print("-" * 116, flush=True)

    top1_passes = 0
    for label, kind, snr_db, pan, tr_idx, t_inj in cases:
        tr = loaded_tracks[tr_idx]
        while any(abs(t_inj - rt) <= 2.0 for rt in tr["masked_times"]):
            t_inj += 10.0

        var_wav, _, _ = make_variant(q_active, kind, sr=DEFAULT_SR)
        var_rms = float(np.sqrt(np.mean(var_wav * var_wav)))
        idx0 = int(round(t_inj * DEFAULT_SR))

        if pan == "left":
            L = tr["L"].copy()
            R = tr["R"].copy()
            ref_rms = local_rms(L, t_inj, DEFAULT_SR)
            gain = (ref_rms * (10.0 ** (snr_db / 20.0))) / max(var_rms, 1e-9)
            L[idx0 : idx0 + len(var_wav)] += gain * var_wav
            _, side = compute_mid_side(L, R)
            sig_for_2d = side
            sig_for_w = side
            ch_label = "side"
        else:
            sig = tr["mid"].copy()
            ref_rms = local_rms(sig, t_inj, DEFAULT_SR)
            gain = (ref_rms * (10.0 ** (snr_db / 20.0))) / max(var_rms, 1e-9)
            sig[idx0 : idx0 + len(var_wav)] += gain * var_wav
            sig_for_2d = sig
            sig_for_w = sig
            ch_label = "mid"

        w_hits = detect_waveform(sig_for_w, q_active, sr=DEFAULT_SR, channel=ch_label, top_k=25)
        spec = compute_local_z_logspec(sig_for_2d, sr=DEFAULT_SR)
        c_hits = detect_2d_cqt(spec, q_kernel, q_fbin_start, sr=DEFAULT_SR, channel=ch_label, top_k=25)

        best_rank = None
        best_hit = None
        best_det = "2D"
        for rank, h in enumerate(c_hits, 1):
            if abs(h.time_sec - t_inj) <= 0.15:
                best_rank = rank
                best_hit = h
                break

        w_match = None
        w_rank = None
        for rank, h in enumerate(w_hits, 1):
            if abs(h.time_sec - t_inj) <= 0.15:
                w_rank = rank
                w_match = h
                break

        if w_match is not None and (best_hit is None or w_rank < best_rank or (w_rank == best_rank and w_match.zscore > best_hit.zscore)):
            best_hit = w_match
            best_rank = w_rank
            best_det = "W"

        if best_hit is None:
            print(
                f"{label:22s} | {tr['name'][:18]:18s} | {t_inj:6.2f} | {'MISS':4s} | {'-':4s} | "
                f"{'-':7s} | {c_hits[0].zncc:6.2f} | {c_hits[0].zscore:5.1f} | {'-':6s} | {'-':5s} | {'NO':6s}",
                flush=True,
            )
        else:
            err_ms = (best_hit.time_sec - t_inj) * 1000.0
            fp_ref = tr["base_w_max"] if best_det == "W" else tr["base_c_max"]
            beat_fp = best_hit.zncc > fp_ref and best_rank == 1
            if best_rank == 1 and abs(err_ms) < 80.0:
                top1_passes += 1
            print(
                f"{label:22s} | {tr['name'][:18]:18s} | {t_inj:6.2f} | {best_det:4s} | #{best_rank:<3d} | "
                f"{err_ms:+7.1f} | {best_hit.zncc:6.3f} | {best_hit.zscore:5.1f} | "
                f"{best_hit.pitch_st:+5.1f}st | {best_hit.time_stretch:5.2f} | {str(beat_fp):6s}",
                flush=True,
            )

    print(f"Top-1 accurate (<80ms) passes: {top1_passes}/{len(cases)}", flush=True)
    return top1_passes


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    passes = run_benchmark()
    print(f"\nBenchmark finished in {time.time() - t0:.1f}s (passes={passes}/12)", flush=True)
