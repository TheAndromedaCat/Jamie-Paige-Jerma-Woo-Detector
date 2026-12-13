import concurrent.futures
import json
import os
import re
import sys
import time
from typing import Dict, List

import numpy as np
from scipy import fft as sp_fft, ndimage, signal

from detector import (
    BINS_PER_OCTAVE,
    DEFAULT_SR,
    HOP_LENGTH,
    Hit,
    build_query_template,
    compute_local_z_logspec,
    compute_mid_side,
    load_audio_ffmpeg,
    load_trimmed_query,
    nms_top_peaks,
    robust_zscore,
)

QUERY_PATH = r"C:\Users\Andromeda\Downloads\jerma\JERMA SCREAMS.wav"
ROOTS = [
    r"P:\Music\Vocal\Jamie Paige",
    r"P:\Music\Vocal\FLAVOR FOLEY",
    r"P:\Music\Vocal\Apple's Eye",
]
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
OUT_DIR = r"C:\Users\Andromeda\Downloads\jerma\results"
OUT_JSON = os.path.join(OUT_DIR, "partial_scan_results.json")
TRACKLIST_TXT = os.path.join(OUT_DIR, "compilation_tracklist.txt")

SUB_SLICES = [
    ("head", 0.020, 0.130),
    ("rise", 0.070, 0.180),
    ("peak", 0.120, 0.230),
    ("tail", 0.170, 0.280),
]
PARTIAL_SCALES = [0.70, 0.85, 1.00, 1.18, 1.40]

DUPLICATE_EDITIONS = [
    "ROT FOR CLOUT (UNBEATABLE Edit)",
    "BIRDBRAIN (UNBEATABLE Edit)",
    "Machine Love - UNBEATABLE Arcade",
    "02 Dyad (pre-release)",
    "07 I Wish That I Could Fall (pre-release)",
    "09 Object of Affection (pre-release)",
]

_W = {}


def _init_worker(query_path: str, sr: int):
    q_full, q_active, trim_start, active_dur = load_trimmed_query(query_path, sr=sr)
    q_kernel, _, q_fbin_start = build_query_template(q_full, trim_start, active_dur, sr=sr)

    sos = signal.butter(4, [500.0, 4000.0], btype="bandpass", fs=sr, output="sos")
    q_bp = signal.sosfiltfilt(sos, q_active.astype(np.float64))

    sub_templates = []
    for name, s_sec, e_sec in SUB_SLICES:
        i0 = int(round(s_sec * sr))
        i1 = min(len(q_bp), int(round(e_sec * sr)))
        seg = q_bp[i0:i1]
        seg0 = seg - np.mean(seg)
        sub_templates.append((name, s_sec, seg0.astype(np.float32), float(np.linalg.norm(seg0))))

    k_head = q_kernel[:, :15].copy()
    k_head = (k_head / (np.linalg.norm(k_head) + 1e-9)).astype(np.float32)
    k_tail = q_kernel[:, 10:].copy()
    k_tail = (k_tail / (np.linalg.norm(k_tail) + 1e-9)).astype(np.float32)

    _W["sr"] = sr
    _W["sos"] = sos
    _W["q_bp"] = q_bp
    _W["sub_templates"] = sub_templates
    _W["k_head"] = k_head
    _W["k_tail"] = k_tail
    _W["q_fbin_start"] = q_fbin_start


def block_coherence_check(sig_bp: np.ndarray, q_bp: np.ndarray, t_onset: float, sr: int) -> dict:
    i_t = int(round(t_onset * sr))
    blk = int(round(0.030 * sr))
    corrs = []
    for ms in range(0, 300, 30):
        iq = int(round(ms * sr / 1000.0))
        if i_t + iq < 0 or i_t + iq + blk > len(sig_bp) or iq + blk > len(q_bp):
            corrs.append(0.0)
            continue
        q0 = q_bp[iq : iq + blk]
        q0 = q0 - np.mean(q0)
        m0 = sig_bp[i_t + iq : i_t + iq + blk]
        m0 = m0 - np.mean(m0)
        qn = float(np.linalg.norm(q0))
        mn = float(np.linalg.norm(m0))
        if qn < 1e-9 or mn < 1e-9:
            corrs.append(0.0)
        else:
            corrs.append(float(np.sum(q0 * m0) / (qn * mn)))

    best_run = 0
    best_sum = 0.0
    best_span = (0, 0)
    for sign in (+1.0, -1.0):
        run = 0
        r_sum = 0.0
        r_start = 0
        for idx, c in enumerate(corrs):
            val = c * sign
            if val >= 0.22:
                if run == 0:
                    r_start = idx
                run += 1
                r_sum += val
                if run > best_run or (run == best_run and r_sum > best_sum):
                    best_run = run
                    best_sum = r_sum
                    best_span = (r_start * 30, (idx + 1) * 30)
            else:
                run = 0
                r_sum = 0.0

    return {
        "max_run": best_run,
        "run_sum": round(best_sum, 4),
        "span_start_ms": best_span[0],
        "span_end_ms": best_span[1],
        "blocks": [round(c, 3) for c in corrs],
    }


def detect_2d_cqt_precomputed(
    S_fft: np.ndarray,
    F: int,
    T: int,
    fft_r: int,
    fft_c: int,
    q_kernel: np.ndarray,
    q_fbin_start: int,
    sr: int,
    channel: str,
) -> List[Hit]:
    fq = q_kernel.shape[0]
    max_rows = F - fq + 1
    r_min = max(0, int(np.ceil(q_fbin_start - 12.0 * (BINS_PER_OCTAVE / 12.0))))
    r_max = min(max_rows - 1, int(np.floor(q_fbin_start + 12.0 * (BINS_PER_OCTAVE / 12.0))))
    if r_max < r_min:
        return []

    best_score = np.full(T, -1e9, dtype=np.float32)
    best_r = np.zeros(T, dtype=np.int32)
    best_scale = np.ones(T, dtype=np.float32)

    for scale in PARTIAL_SCALES:
        Ks = q_kernel if abs(scale - 1.0) < 1e-6 else ndimage.zoom(q_kernel, (1.0, scale), order=1)
        fq_s, tq_s = Ks.shape
        if tq_s < 4 or T < tq_s:
            continue
        kn = float(np.linalg.norm(Ks))
        if kn < 1e-9:
            continue
        Ks = (Ks / kn).astype(np.float32)
        K_fft = sp_fft.rfft2(Ks[::-1, ::-1], s=(fft_r, fft_c))
        conv = sp_fft.irfft2(S_fft * K_fft, s=(fft_r, fft_c))
        corr = conv[fq_s - 1 : F, tq_s - 1 : T]
        out_t = corr.shape[1]

        sub = corr[r_min : r_max + 1, :]
        lbi = np.argmax(sub, axis=0)
        lbv = sub[lbi, np.arange(out_t)].astype(np.float32)

        imp = lbv > best_score[:out_t]
        best_score[:out_t] = np.where(imp, lbv, best_score[:out_t])
        best_r[:out_t] = np.where(imp, r_min + lbi, best_r[:out_t])
        best_scale[:out_t] = np.where(imp, scale, best_scale[:out_t])

    valid_mask = best_score > -1e8
    if not np.any(valid_mask):
        return []
    valid_len = int(np.max(np.where(valid_mask)[0])) + 1
    scores = best_score[:valid_len]
    zscores = robust_zscore(scores)
    peaks = nms_top_peaks(scores, min_dist=max(1, int(round(0.8 * sr / HOP_LENGTH))), top_k=15)

    hits: List[Hit] = []
    for idx, val in peaks:
        z = float(zscores[idx])
        if z >= 8.5 and val >= 8.0:
            pitch_st = (int(best_r[idx]) - q_fbin_start) * (12.0 / BINS_PER_OCTAVE)
            if abs(pitch_st) >= 1.0:
                hits.append(
                    Hit(
                        detector="2d_cqt",
                        channel=channel,
                        time_sec=float(idx * HOP_LENGTH / sr),
                        zncc=float(val),
                        zscore=z,
                        pitch_st=float(pitch_st),
                        time_stretch=float(best_scale[idx]),
                    )
                )
    return hits


def _scan_one(path: str) -> dict:
    try:
        sr = _W["sr"]
        sos = _W["sos"]
        q_bp = _W["q_bp"]
        L, R = load_audio_ffmpeg(path, sr=sr)
        mid, side = compute_mid_side(L, R)
        mid_rms = float(np.sqrt(np.mean(mid * mid)))
        side_rms = float(np.sqrt(np.mean(side * side)))
        channels = [("mid", mid)]
        if side_rms >= 0.02 * max(mid_rms, 1e-9):
            channels.append(("side", side))

        wave_hits = []
        ridge_hits = []

        for ch_name, sig in channels:
            sig_bp = signal.sosfiltfilt(sos, sig.astype(np.float64))
            L_sig = len(sig_bp)
            max_N = max(len(t[2]) for t in _W["sub_templates"])
            fft_n = sp_fft.next_fast_len(L_sig + max_N - 1)
            sig_fft = sp_fft.rfft(sig_bp.astype(np.float32), n=fft_n)

            cs1 = np.empty(L_sig + 1, dtype=np.float64)
            cs1[0] = 0.0
            np.cumsum(sig_bp, out=cs1[1:])
            cs2 = np.empty(L_sig + 1, dtype=np.float64)
            cs2[0] = 0.0
            np.cumsum(sig_bp * sig_bp, out=cs2[1:])

            raw_candidates = []
            for sub_name, sub_start, q0, q_norm in _W["sub_templates"]:
                N = len(q0)
                if L_sig <= N + 16 or q_norm < 1e-9:
                    continue
                q_fft = sp_fft.rfft(q0[::-1], n=fft_n)
                conv = sp_fft.irfft(sig_fft * q_fft, n=fft_n)
                num = conv[N - 1 : L_sig].astype(np.float64)

                win_sum = cs1[N:] - cs1[:-N]
                win_sq = cs2[N:] - cs2[:-N]
                win_var = win_sq - (win_sum * win_sum) / float(N)
                zncc = np.where(win_var > 1e-8, np.abs(num) / (np.sqrt(np.maximum(win_var, 1e-12)) * q_norm), 0.0)
                zscores = robust_zscore(zncc)
                peaks = nms_top_peaks(zncc, min_dist=int(round(0.5 * sr)), top_k=20)
                for idx, val in peaks:
                    z = float(zscores[idx])
                    if val >= 0.30 and z >= 8.0:
                        t_onset = (idx / float(sr)) - sub_start
                        if t_onset >= -0.05:
                            raw_candidates.append((t_onset, sub_name, float(val), z))

            raw_candidates.sort(key=lambda x: x[2], reverse=True)
            dedup_onsets = []
            for cand in raw_candidates:
                if not any(abs(cand[0] - d[0]) <= 0.30 for d in dedup_onsets):
                    dedup_onsets.append(cand)

            for t_onset, sub_name, val, z in dedup_onsets:
                coh = block_coherence_check(sig_bp, q_bp, max(0.0, t_onset), sr)
                if coh["max_run"] >= 3 and coh["run_sum"] >= 1.25:
                    wave_hits.append({
                        "path": path,
                        "channel": ch_name,
                        "time_sec": round(max(0.0, t_onset), 4),
                        "slice": sub_name,
                        "sub_zncc": round(val, 4),
                        "sub_z": round(z, 2),
                        **coh,
                    })

        return {"path": path, "wave_hits": wave_hits, "ridge_hits": ridge_hits, "error": None}
    except Exception as exc:
        return {"path": path, "wave_hits": [], "ridge_hits": [], "error": repr(exc)}


def collect_audio_files() -> List[str]:
    files = []
    for root in ROOTS:
        for dp, _, fns in os.walk(root):
            for fn in fns:
                if os.path.splitext(fn)[1].lower() in AUDIO_EXTS:
                    files.append(os.path.join(dp, fn))
    files.sort()
    return files


def parse_existing_tracklist(txt_path: str) -> Dict[str, List[float]]:
    existing: Dict[str, List[float]] = {}
    if not os.path.exists(txt_path):
        return existing
    pat = re.compile(r"Orig:\s*(\d+):(\d+\.\d+)\s*\|.*?\|\s*(.+?)\s*\|\s*clip=")
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            m = pat.search(line)
            if m:
                t_sec = int(m.group(1)) * 60 + float(m.group(2))
                rel = m.group(3).strip()
                full = os.path.join(r"P:\Music\Vocal", rel)
                existing.setdefault(full, []).append(t_sec)
    return existing


def fmt_ts(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    files = collect_audio_files()
    existing = parse_existing_tracklist(TRACKLIST_TXT)
    print(f"Scanning {len(files)} audio files for cut/partial screams (FFT-optimized)...", flush=True)

    t0 = time.time()
    all_wave = []
    all_ridge = []
    errors = []

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=min(6, os.cpu_count() or 4),
        initializer=_init_worker,
        initargs=(QUERY_PATH, DEFAULT_SR),
    ) as ex:
        for idx, res in enumerate(ex.map(_scan_one, files, chunksize=2), 1):
            if res["error"] is not None:
                errors.append((res["path"], res["error"]))
            all_wave.extend(res["wave_hits"])
            all_ridge.extend(res["ridge_hits"])
            if idx % 10 == 0 or idx == len(files):
                el = time.time() - t0
                rate = idx / max(el, 1e-6)
                eta = (len(files) - idx) / max(rate, 1e-6)
                print(f"[{idx:3d}/{len(files)}] elapsed={el:5.1f}s ({rate:.2f} files/s, ETA={eta:4.1f}s) errors={len(errors)}", flush=True)

    all_wave.sort(key=lambda h: (h["max_run"], h["run_sum"], h["sub_zncc"]), reverse=True)
    dedup_wave = []
    for h in all_wave:
        if not any(u["path"] == h["path"] and abs(u["time_sec"] - h["time_sec"]) <= 0.5 for u in dedup_wave):
            dedup_wave.append(h)

    all_ridge.sort(key=lambda h: (h["zscore"], h["score"]), reverse=True)
    dedup_ridge = []
    for h in all_ridge:
        if not any(u["path"] == h["path"] and abs(u["time_sec"] - h["time_sec"]) <= 0.8 for u in dedup_ridge):
            dedup_ridge.append(h)

    def is_new(h: dict) -> bool:
        p = h["path"]
        if any(dup in p for dup in DUPLICATE_EDITIONS):
            return False
        for t_ex in existing.get(p, []):
            if abs(t_ex - h["time_sec"]) <= 0.8:
                return False
        return True

    new_wave = [h for h in dedup_wave if is_new(h)]
    new_ridge = [h for h in dedup_ridge if is_new(h) and not any(w["path"] == h["path"] and abs(w["time_sec"] - h["time_sec"]) <= 0.8 for w in new_wave)]

    payload = {
        "elapsed_sec": round(time.time() - t0, 2),
        "total_files": len(files),
        "error_count": len(errors),
        "errors": errors,
        "all_wave_hits": dedup_wave,
        "all_ridge_hits": dedup_ridge,
        "new_wave_hits": new_wave,
        "new_ridge_hits": new_ridge,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"\nPartial scan finished in {time.time() - t0:.1f}s | Errors={len(errors)}", flush=True)
    print(f"Total wave hits: {len(dedup_wave)} (NEW non-duplicate: {len(new_wave)})", flush=True)
    print(f"Total 2D pitch-shifted half-hits: {len(dedup_ridge)} (NEW non-duplicate: {len(new_ridge)})", flush=True)

    print("\n=== NEW Waveform Partial Hits (sorted by max_run, run_sum) ===", flush=True)
    for i, h in enumerate(new_wave, 1):
        rel = h["path"].replace("P:\\Music\\Vocal\\", "")
        print(
            f"{i:3d} | run={h['max_run']} sum={h['run_sum']:.2f} [{h['span_start_ms']:3d}-{h['span_end_ms']:3d}ms] | "
            f"{fmt_ts(h['time_sec'])} | zncc={h['sub_zncc']:.3f} z={h['sub_z']:4.1f} | {h['channel']:4s} | {rel}",
            flush=True,
        )

    print("\n=== NEW 2D Pitch-Shifted Half-Template Hits ===", flush=True)
    for i, h in enumerate(new_ridge[:40], 1):
        rel = h["path"].replace("P:\\Music\\Vocal\\", "")
        print(
            f"{i:3d} | {h['slice']:7s} sc={h['score']:5.2f} z={h['zscore']:5.2f} p={h['pitch_st']:+5.1f}st s={h['time_stretch']:.2f}x | "
            f"{fmt_ts(h['time_sec'])} | {h['channel']:4s} | {rel}",
            flush=True,
        )


if __name__ == "__main__":
    main()
