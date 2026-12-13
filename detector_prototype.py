import subprocess
from dataclasses import dataclass
from typing import List, Tuple, Optional

import numpy as np
from scipy import fft as sp_fft, ndimage, signal

DEFAULT_SR = 22050
HOP_LENGTH = 256
N_PERSEG = 1024
N_FFT = 2048
F_MIN = 164.81377845643496  # E3 in Hz
BINS_PER_OCTAVE = 24
N_LOG_BINS = 137  # E3 (~164.8 Hz) to C9 (~8372 Hz)

Q_FMIN_HZ = 430.0
Q_FMAX_HZ = 3200.0
TIME_SCALES = [0.55, 0.64, 0.74, 0.86, 1.00, 1.15, 1.32, 1.52, 1.75]


@dataclass
class Hit:
    detector: str
    channel: str
    time_sec: float
    zncc: float
    zscore: float
    pitch_st: float = 0.0
    time_stretch: float = 1.0


def load_audio_ffmpeg(path: str, sr: int = DEFAULT_SR) -> Tuple[np.ndarray, np.ndarray]:
    """Decode any audio file to stereo float32 PCM via ffmpeg at target sample rate."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        path,
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "2",
        "-ar",
        str(sr),
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    audio = np.frombuffer(proc.stdout, dtype=np.float32)
    if audio.size == 0:
        raise RuntimeError(f"ffmpeg produced empty audio for {path}")
    n_frames = (audio.size // 2) * 2
    audio = audio[:n_frames].reshape(-1, 2)
    return audio[:, 0].copy(), audio[:, 1].copy()


def compute_mid_side(left: np.ndarray, right: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    return mid, side


def build_log_filterbank(
    sr: int = DEFAULT_SR,
    n_fft: int = N_FFT,
    fmin: float = F_MIN,
    bins_per_oct: int = BINS_PER_OCTAVE,
    n_bins: int = N_LOG_BINS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build triangular log-frequency filterbank matrix (n_bins, n_fft//2 + 1)."""
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    df = sr / n_fft
    center_freqs = fmin * (2.0 ** (np.arange(n_bins) / float(bins_per_oct)))
    W = np.zeros((n_bins, len(fft_freqs)), dtype=np.float32)

    for k in range(n_bins):
        fc = center_freqs[k]
        fl = fmin * (2.0 ** ((k - 1) / float(bins_per_oct)))
        fr = fmin * (2.0 ** ((k + 1) / float(bins_per_oct)))
        if fc - fl < df:
            fl = fc - df
        if fr - fc < df:
            fr = fc + df

        rising = (fft_freqs >= fl) & (fft_freqs <= fc)
        falling = (fft_freqs > fc) & (fft_freqs <= fr)
        if np.any(rising):
            W[k, rising] = (fft_freqs[rising] - fl) / max(fc - fl, 1e-9)
        if np.any(falling):
            W[k, falling] = (fr - fft_freqs[falling]) / max(fr - fc, 1e-9)

        row_sum = W[k].sum()
        if row_sum > 0:
            W[k] /= row_sum

    return W, center_freqs


_FILTERBANK_CACHE = {}


def get_filterbank(sr: int = DEFAULT_SR) -> Tuple[np.ndarray, np.ndarray]:
    if sr not in _FILTERBANK_CACHE:
        _FILTERBANK_CACHE[sr] = build_log_filterbank(sr=sr)
    return _FILTERBANK_CACHE[sr]


def compute_local_z_logspec(
    x: np.ndarray,
    sr: int = DEFAULT_SR,
    hop_length: int = HOP_LENGTH,
    n_perseg: int = N_PERSEG,
    n_fft: int = N_FFT,
) -> np.ndarray:
    """Compute clipped locally Z-normalized log-frequency spectrogram of shape (N_LOG_BINS, T)."""
    W, _ = get_filterbank(sr=sr)
    _, _, Zxx = signal.stft(
        x,
        fs=sr,
        window="hann",
        nperseg=n_perseg,
        noverlap=n_perseg - hop_length,
        nfft=n_fft,
        boundary="zeros",
        padded=True,
    )
    mag = np.abs(Zxx).astype(np.float32)
    S = np.log1p(200.0 * (W @ mag)).astype(np.float64)

    t_win = max(5, int(round(0.40 * sr / hop_length)) | 1)
    s1 = S - ndimage.uniform_filter1d(S, size=t_win, axis=1, mode="nearest")
    s2 = s1 - ndimage.uniform_filter1d(s1, size=15, axis=0, mode="nearest")
    var = np.maximum(ndimage.uniform_filter(s2 * s2, size=(15, t_win), mode="nearest"), 0.0)
    z = s2 / (np.sqrt(var) + 0.15)
    return np.clip(z, -2.5, 3.5).astype(np.float32)


compute_whitened_logspec = compute_local_z_logspec


def load_trimmed_query(
    query_path: str,
    sr: int = DEFAULT_SR,
    rms_thresh_frac: float = 0.08,
    margin_sec: float = 0.010,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Load query wav, compute full mono and active trimmed waveform.
    Returns (q_full_mono, q_active, trim_start_sec, active_dur_sec).
    """
    left, right = load_audio_ffmpeg(query_path, sr=sr)
    q_full = 0.5 * (left + right)
    win = max(1, int(round(sr * 0.010)))
    n_chunks = len(q_full) // win
    rms_vals = np.array(
        [np.sqrt(np.mean(q_full[i * win : (i + 1) * win] ** 2)) for i in range(n_chunks)],
        dtype=np.float32,
    )
    peak_rms = float(np.max(rms_vals))
    active_idx = np.where(rms_vals >= rms_thresh_frac * peak_rms)[0]
    if active_idx.size == 0:
        return q_full, q_full, 0.0, len(q_full) / sr

    margin_samples = int(round(margin_sec * sr))
    start_sample = max(0, int(active_idx[0] * win) - margin_samples)
    end_sample = min(len(q_full), int((active_idx[-1] + 1) * win) + margin_samples)
    q_active = q_full[start_sample:end_sample].copy()
    return q_full, q_active, start_sample / sr, len(q_active) / sr


def build_query_template(
    q_full: np.ndarray,
    trim_start_sec: float,
    active_dur_sec: float,
    sr: int = DEFAULT_SR,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Build ridge-masked guard-ring kernel K and raw local-Z patch Q for query.
    Returns (q_kernel, q_patch, q_fbin_start).
    """
    Fq = compute_local_z_logspec(q_full, sr=sr)
    f_start = max(0, int(round(BINS_PER_OCTAVE * np.log2(Q_FMIN_HZ / F_MIN))))
    f_end = min(Fq.shape[0] - 1, int(round(BINS_PER_OCTAVE * np.log2(Q_FMAX_HZ / F_MIN))))

    t_start = max(0, int(round(trim_start_sec * sr / HOP_LENGTH)))
    t_end = min(Fq.shape[1], int(round((trim_start_sec + active_dur_sec) * sr / HOP_LENGTH)))
    if t_end <= t_start:
        t_end = min(Fq.shape[1], t_start + 1)

    Q = Fq[f_start : f_end + 1, t_start:t_end].copy()
    Q_pos = np.maximum(Q, 0.0)
    ridge = np.where(Q_pos > 0.30 * float(Q_pos.max()), Q_pos, 0.0)
    dil = ndimage.binary_dilation(ridge > 0, iterations=2)
    guard = dil & (ridge == 0)
    K = ridge.copy()
    if guard.any():
        K[guard] = -0.5 * (float(ridge.sum()) / float(guard.sum()))
    K = (K / (np.linalg.norm(K) + 1e-9)).astype(np.float32)
    return K, Q, f_start


def nms_top_peaks(
    scores: np.ndarray,
    min_dist: int,
    top_k: int = 25,
) -> List[Tuple[int, float]]:
    """Greedy non-maximum suppression returning (index, score) pairs."""
    if scores.size == 0:
        return []
    work = scores.astype(np.float64, copy=True)
    peaks: List[Tuple[int, float]] = []
    n = work.size
    for _ in range(top_k):
        idx = int(np.argmax(work))
        val = float(work[idx])
        if val <= -1e8 or not np.isfinite(val):
            break
        peaks.append((idx, val))
        lo = max(0, idx - min_dist)
        hi = min(n, idx + min_dist + 1)
        work[lo:hi] = -np.inf
    return peaks


def robust_zscore(arr: np.ndarray) -> np.ndarray:
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    scale = 1.4826 * mad + 1e-9
    return (arr - med) / scale


def detect_waveform(
    sig: np.ndarray,
    q_active: np.ndarray,
    sr: int = DEFAULT_SR,
    channel: str = "mid",
    top_k: int = 25,
    min_sep_sec: float = 0.25,
    min_zscore: float = 6.0,
) -> List[Hit]:
    """Detector 1: Bandpass (500-4000 Hz) exact sliding abs(ZNCC)."""
    if len(sig) <= len(q_active) + 16:
        return []
    sos = signal.butter(4, [500.0, 4000.0], btype="bandpass", fs=sr, output="sos")
    sig_bp = signal.sosfiltfilt(sos, sig.astype(np.float64))
    q_bp = signal.sosfiltfilt(sos, q_active.astype(np.float64))

    q0 = q_bp - np.mean(q_bp)
    q_norm = float(np.linalg.norm(q0))
    if q_norm < 1e-9:
        return []
    N = len(q0)

    num = signal.fftconvolve(sig_bp, q0[::-1], mode="valid")
    cs1 = np.empty(len(sig_bp) + 1, dtype=np.float64)
    cs1[0] = 0.0
    np.cumsum(sig_bp, out=cs1[1:])

    cs2 = np.empty(len(sig_bp) + 1, dtype=np.float64)
    cs2[0] = 0.0
    np.cumsum(sig_bp * sig_bp, out=cs2[1:])

    win_sum = cs1[N:] - cs1[:-N]
    win_sq = cs2[N:] - cs2[:-N]
    win_var = win_sq - (win_sum * win_sum) / float(N)
    valid_energy = win_var > 1e-8
    denom = np.sqrt(np.maximum(win_var, 1e-12)) * q_norm
    zncc = np.where(valid_energy, np.abs(num) / denom, 0.0)

    zscores = robust_zscore(zncc)
    min_dist = max(1, int(round(min_sep_sec * sr)))
    peaks = nms_top_peaks(zncc, min_dist=min_dist, top_k=top_k)

    hits: List[Hit] = []
    for rank, (idx, val) in enumerate(peaks, 1):
        z = float(zscores[idx])
        if rank <= 3 or z >= min_zscore:
            hits.append(
                Hit(
                    detector="waveform",
                    channel=channel,
                    time_sec=float(idx / sr),
                    zncc=float(val),
                    zscore=z,
                    pitch_st=0.0,
                    time_stretch=1.0,
                )
            )
    return hits


def detect_2d_cqt(
    spec: np.ndarray,
    q_kernel: np.ndarray,
    q_fbin_start: int,
    sr: int = DEFAULT_SR,
    hop_length: int = HOP_LENGTH,
    channel: str = "mid",
    scales: Optional[List[float]] = None,
    pitch_range_st: Tuple[float, float] = (-12.0, 12.0),
    top_k: int = 25,
    min_sep_sec: float = 0.25,
    min_zscore: float = 5.5,
) -> List[Hit]:
    """Detector 2: Multi-scale ridge-masked 2D matched filter across pitch shifts & time stretches."""
    if scales is None:
        scales = TIME_SCALES

    F, T = spec.shape
    fq = q_kernel.shape[0]
    if F < fq:
        return []

    max_rows = F - fq + 1
    r_min = max(0, int(np.ceil(q_fbin_start + pitch_range_st[0] * (BINS_PER_OCTAVE / 12.0))))
    r_max = min(max_rows - 1, int(np.floor(q_fbin_start + pitch_range_st[1] * (BINS_PER_OCTAVE / 12.0))))
    if r_max < r_min:
        return []

    max_tq = max(
        (q_kernel.shape[1] if abs(s - 1.0) < 1e-6 else ndimage.zoom(q_kernel, (1.0, s), order=1).shape[1])
        for s in scales
    )
    fft_r = sp_fft.next_fast_len(F + fq - 1)
    fft_c = sp_fft.next_fast_len(T + max_tq - 1)
    S_fft = sp_fft.rfft2(spec.astype(np.float32), s=(fft_r, fft_c))

    best_score = np.full(T, -1e9, dtype=np.float32)
    best_r = np.zeros(T, dtype=np.int32)
    best_scale = np.ones(T, dtype=np.float32)

    for scale in scales:
        if abs(scale - 1.0) < 1e-6:
            Ks = q_kernel
        else:
            Ks = ndimage.zoom(q_kernel, (1.0, scale), order=1)
        fq_s, tq_s = Ks.shape
        if tq_s < 4 or T < tq_s:
            continue

        Ks_norm = float(np.linalg.norm(Ks))
        if Ks_norm < 1e-9:
            continue
        Ks = (Ks / Ks_norm).astype(np.float32)

        K_fft = sp_fft.rfft2(Ks[::-1, ::-1], s=(fft_r, fft_c))
        conv = sp_fft.irfft2(S_fft * K_fft, s=(fft_r, fft_c))
        corr = conv[fq_s - 1 : F, tq_s - 1 : T]
        out_t = corr.shape[1]

        sub = corr[r_min : r_max + 1, :]
        local_best_idx = np.argmax(sub, axis=0)
        local_best_val = sub[local_best_idx, np.arange(out_t)].astype(np.float32)

        improve = local_best_val > best_score[:out_t]
        best_score[:out_t] = np.where(improve, local_best_val, best_score[:out_t])
        best_r[:out_t] = np.where(improve, r_min + local_best_idx, best_r[:out_t])
        best_scale[:out_t] = np.where(improve, scale, best_scale[:out_t])

    valid_mask = best_score > -1e8
    if not np.any(valid_mask):
        return []
    valid_len = int(np.max(np.where(valid_mask)[0])) + 1
    scores = best_score[:valid_len]
    zscores = robust_zscore(scores)

    min_dist = max(1, int(round(min_sep_sec * sr / hop_length)))
    peaks = nms_top_peaks(scores, min_dist=min_dist, top_k=top_k)

    hits: List[Hit] = []
    for rank, (idx, val) in enumerate(peaks, 1):
        z = float(zscores[idx])
        if rank <= 3 or z >= min_zscore:
            pitch_st = (int(best_r[idx]) - q_fbin_start) * (12.0 / BINS_PER_OCTAVE)
            hits.append(
                Hit(
                    detector="2d_cqt",
                    channel=channel,
                    time_sec=float(idx * hop_length / sr),
                    zncc=float(val),
                    zscore=z,
                    pitch_st=float(pitch_st),
                    time_stretch=float(best_scale[idx]),
                )
            )
    return hits


def scan_single_file(
    path: str,
    q_active: np.ndarray,
    q_kernel: np.ndarray,
    q_fbin_start: int,
    sr: int = DEFAULT_SR,
) -> dict:
    """Run Detector 1 and Detector 2 on mid (and side if significant) of one audio file."""
    left, right = load_audio_ffmpeg(path, sr=sr)
    mid, side = compute_mid_side(left, right)
    dur_sec = len(mid) / float(sr)

    mid_rms = float(np.sqrt(np.mean(mid * mid)))
    side_rms = float(np.sqrt(np.mean(side * side)))
    channels = [("mid", mid)]
    if side_rms >= 0.02 * max(mid_rms, 1e-9):
        channels.append(("side", side))

    all_hits: List[dict] = []
    for ch_name, sig in channels:
        w_hits = detect_waveform(sig, q_active, sr=sr, channel=ch_name, top_k=80)
        spec = compute_local_z_logspec(sig, sr=sr)
        c_hits = detect_2d_cqt(
            spec,
            q_kernel,
            q_fbin_start,
            sr=sr,
            channel=ch_name,
            top_k=80,
        )
        for h in w_hits + c_hits:
            all_hits.append(
                {
                    "path": path,
                    "detector": h.detector,
                    "channel": h.channel,
                    "time_sec": round(h.time_sec, 4),
                    "zncc": round(h.zncc, 5),
                    "zscore": round(h.zscore, 3),
                    "pitch_st": round(h.pitch_st, 2),
                    "time_stretch": round(h.time_stretch, 3),
                }
            )

    return {
        "path": path,
        "duration_sec": round(dur_sec, 3),
        "channels_scanned": [c[0] for c in channels],
        "hits": all_hits,
    }

