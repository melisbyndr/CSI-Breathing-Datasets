"""CSI parsing and per-window feature extraction.

The offline dataset builder and the real-time monitor both call `window_features`,
so training and inference compute identical values. Every statistic, including
subcarrier selection, is computed inside the window. Computing them per recording
was the leak that inflated the first version of this project.
"""

import gzip
from pathlib import Path

import numpy as np
from scipy.fft import fft, fftfreq
from scipy.signal import butter, filtfilt, find_peaks
from scipy.stats import kurtosis as _kurtosis

LOW_FREQ = 0.1    # Hz, 6 breaths/min
HIGH_FREQ = 0.5   # Hz, 30 breaths/min
TOP_K_SUBCARRIERS = 10
MIN_CSI_VALUES = 100
MIN_WINDOW_PACKETS = 30
PEAK_FREQ_TOL = 0.03    # about 2 BPM
VOTE_PEAK_RATIO = 0.20  # minimum peak ratio for a subcarrier's frequency to count


# ---------------------------------------------------------------- parsing

def parse_csi_array(line):
    """Return the integer array in the last [...] block of a line, or None."""
    left = line.rfind("[")
    right = line.rfind("]")
    if left == -1 or right == -1 or right <= left:
        return None
    try:
        values = np.array(
            [int(x.strip()) for x in line[left + 1:right].split(",") if x.strip() != ""],
            dtype=float,
        )
    except ValueError:
        return None
    if len(values) < MIN_CSI_VALUES or len(values) % 2 != 0:
        return None
    return values


def csi_values_to_amp(values):
    """Convert interleaved [I, Q, I, Q, ...] values to per-subcarrier amplitude."""
    amp = np.sqrt(values[0::2] ** 2 + values[1::2] ** 2)
    return amp if np.all(np.isfinite(amp)) else None


def rows_to_matrix(csi_rows):
    """Stack the rows that have the most common length; return (matrix, keep_mask)."""
    lengths = [len(x) for x in csi_rows]
    if not lengths:
        return None, None
    common_len = max(set(lengths), key=lengths.count)
    mask = np.array([n == common_len for n in lengths])
    return np.array([x for x, keep in zip(csi_rows, mask) if keep], dtype=float), mask


def parse_line(line):
    """Parse one saved line `<unix_ts>,CSI_DATA,...`; return (timestamp, amplitude) or None."""
    if "CSI_DATA" not in line:
        return None
    try:
        ts = float(line.split(",")[0])
    except ValueError:
        return None
    values = parse_csi_array(line)
    amp = None if values is None else csi_values_to_amp(values)
    return None if amp is None else (ts, amp)


def open_recording(path):
    """Open a plain text or gzip-compressed CSI recording."""
    opener = gzip.open if Path(path).suffix == ".gz" else open
    return opener(path, "rt", encoding="utf-8", errors="ignore")


def parse_file(path):
    """Read a recording; return (timestamps, amplitude matrix) or (None, None)."""
    timestamps, rows = [], []
    with open_recording(path) as f:
        for line in f:
            parsed = parse_line(line)
            if parsed is not None:
                timestamps.append(parsed[0])
                rows.append(parsed[1])
    if not timestamps:
        return None, None
    matrix, keep = rows_to_matrix(rows)
    return np.array(timestamps, dtype=float)[keep], matrix


# ---------------------------------------------------------------- signal processing

def estimate_fs(timestamps):
    """Mean packet rate of a window, or None if it cannot be estimated."""
    dt = np.diff(np.asarray(timestamps, dtype=float))
    dt = dt[dt > 0]
    if len(dt) == 0:
        return None
    fs = 1.0 / np.mean(dt)
    return fs if np.isfinite(fs) and fs > 0 else None


def resample_uniform(timestamps, matrix, rate_hz):
    """Linearly interpolate every subcarrier onto a uniform time grid."""
    t = np.asarray(timestamps, dtype=float)
    t = t - t[0]
    grid = np.arange(0.0, t[-1], 1.0 / rate_hz)
    out = np.column_stack([np.interp(grid, t, matrix[:, i]) for i in range(matrix.shape[1])])
    return grid, out


def bandpass(x, fs, low=LOW_FREQ, high=HIGH_FREQ):
    """Zero-phase 4th-order Butterworth; falls back to mean removal on short signals."""
    x = np.asarray(x, dtype=float)
    if len(x) < 30:
        return x - np.mean(x)
    nyq = fs / 2.0
    if nyq <= low:
        return x - np.mean(x)
    if high >= nyq:
        high = nyq * 0.9
    try:
        b, a = butter(4, [low / nyq, high / nyq], btype="band")
        return filtfilt(b, a, x - np.mean(x))
    except ValueError:
        return x - np.mean(x)


_EMPTY_FFT = dict.fromkeys([
    "peak_freq", "estimated_bpm", "peak_power", "total_power", "peak_ratio", "peak_spread",
    "spectral_entropy", "band_energy_0_1_0_2", "band_energy_0_2_0_3", "band_energy_0_3_0_5",
    "low_freq_ratio", "mid_freq_ratio", "high_freq_ratio",
], np.nan)


def fft_band_features(filtered, fs):
    """Spectral features of a filtered signal inside the respiration band."""
    n = len(filtered)
    if n < 10 or fs is None or fs <= 0:
        return dict(_EMPTY_FFT)
    yf = np.abs(fft(filtered))
    xf = fftfreq(n, 1 / fs)
    pos = xf > 0
    xf, yf = xf[pos], yf[pos]

    mask = (xf >= LOW_FREQ) & (xf <= HIGH_FREQ)
    if np.sum(mask) == 0:
        return dict(_EMPTY_FFT)
    freqs, power = xf[mask], yf[mask]
    total = np.sum(power)
    if total <= 0:
        return dict(_EMPTY_FFT)

    idx = np.argmax(power)
    ordered = np.sort(power)
    spread = ordered[-1] / ordered[-2] if len(ordered) >= 2 and ordered[-2] > 0 else np.nan
    p = power / total

    def energy(lo, hi):
        return np.sum(power[(freqs >= lo) & (freqs < hi)])

    e_low, e_mid, e_high = energy(0.1, 0.2), energy(0.2, 0.3), energy(0.3, 0.5)
    return {
        "peak_freq": freqs[idx],
        "estimated_bpm": freqs[idx] * 60,
        "peak_power": power[idx],
        "total_power": total,
        "peak_ratio": power[idx] / total,
        "peak_spread": spread,
        "spectral_entropy": -np.sum(p * np.log(p + 1e-12)),
        "band_energy_0_1_0_2": e_low,
        "band_energy_0_2_0_3": e_mid,
        "band_energy_0_3_0_5": e_high,
        "low_freq_ratio": e_low / total,
        "mid_freq_ratio": e_mid / total,
        "high_freq_ratio": e_high / total,
    }


def time_domain_features(x):
    return {
        "mean": np.mean(x),
        "std": np.std(x),
        "var": np.var(x),
        "min": np.min(x),
        "max": np.max(x),
        "range": np.max(x) - np.min(x),
        "rms": np.sqrt(np.mean(x ** 2)),
        "signal_energy": np.sum(x ** 2),
        "zero_crossings": np.sum(np.diff(np.sign(x)) != 0),
        "abs_mean": np.mean(np.abs(x)),
        "median": np.median(x),
        "iqr": np.percentile(x, 75) - np.percentile(x, 25),
    }


def subcarrier_scores(matrix, fs):
    """Score = peak_ratio * log(1 + band power), per subcarrier."""
    scores = []
    for sc in range(matrix.shape[1]):
        f = fft_band_features(bandpass(matrix[:, sc], fs), fs)
        if np.isnan(f["peak_ratio"]) or np.isnan(f["total_power"]):
            scores.append(0.0)
        else:
            scores.append(f["peak_ratio"] * np.log1p(f["total_power"]))
    return np.array(scores)


def _active_subcarriers(matrix):
    """Indices of subcarriers that are not constant guard bands."""
    var = np.var(matrix, axis=0)
    if np.max(var) <= 0:
        return np.array([], dtype=int)
    return np.where(var > 1e-6 * np.max(var))[0]


def _top_variance(matrix, active):
    var = np.var(matrix, axis=0)
    return active[np.argsort(var[active])[-min(TOP_K_SUBCARRIERS, len(active)):]]


def _full_spectrum(x, fs):
    """Energy distribution of an unfiltered signal."""
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    n = len(x)
    if n < 10 or fs is None or fs <= 0:
        return None
    yf = np.abs(fft(x))
    xf = fftfreq(n, 1 / fs)
    pos = xf > 0
    xf, power = xf[pos], yf[pos] ** 2
    total = np.sum(power)
    if total <= 0:
        return None
    inband_mask = (xf >= LOW_FREQ) & (xf <= HIGH_FREQ)
    inband = np.sum(power[inband_mask])
    peak_freq, peak_ratio = np.nan, np.nan
    if np.sum(inband_mask) > 0:
        i = np.argmax(power[inband_mask])
        peak_freq = xf[inband_mask][i]
        peak_ratio = power[inband_mask][i] / (inband + 1e-12)
    return {
        "total": total,
        "inband": inband,
        "oob": np.sum(power[xf > HIGH_FREQ]),
        "peak_freq": peak_freq,
        "peak_ratio": peak_ratio,
    }


def _autocorr_breathing(filtered, fs):
    """Highest normalized autocorrelation over lags in the breathing range."""
    x = np.asarray(filtered, dtype=float)
    n = len(x)
    if n < 30 or fs <= 0:
        return np.nan
    x = x - np.mean(x)
    denom = np.sum(x ** 2)
    if denom <= 0:
        return np.nan
    ac = np.correlate(x, x, mode="full")[n - 1:] / denom
    lo, hi = int(fs / HIGH_FREQ), min(int(fs / LOW_FREQ), n - 1)
    return np.nan if hi <= lo else float(np.max(ac[lo:hi]))


def _nonstationarity(centered, n_sub=5):
    """Variance fluctuation across sub-windows: (coefficient of variation, max/median)."""
    x = np.asarray(centered, dtype=float)
    if len(x) < n_sub * 5:
        return np.nan, np.nan
    variances = np.array([np.var(c) for c in np.array_split(x, n_sub) if len(c) > 1])
    if len(variances) < 2:
        return np.nan, np.nan
    mean_v, med_v = np.mean(variances), np.median(variances)
    if mean_v <= 0 or med_v <= 0:
        return np.nan, np.nan
    return float(np.std(variances) / mean_v), float(np.max(variances) / med_v)


def multichannel_features(matrix, fs):
    """Energy distribution, frequency agreement and motion descriptors over active subcarriers."""
    out = dict.fromkeys([
        "inband_ratio_mean", "oob_ratio_mean", "log_total_power_mean", "frac_voting_sub",
        "peak_freq_agreement", "peak_freq_std", "acf_breathing", "motion_kurtosis",
        "motion_jump", "nonstat_var_cv", "nonstat_max_ratio",
    ], np.nan)
    active = _active_subcarriers(matrix)
    out["n_active_sub"] = int(len(active))
    if len(active) == 0 or fs is None or fs <= 0:
        return out

    inband, oob, totals, votes = [], [], [], []
    for sc in active:
        spec = _full_spectrum(matrix[:, sc], fs)
        if spec is None:
            continue
        inband.append(spec["inband"] / spec["total"])
        oob.append(spec["oob"] / spec["total"])
        totals.append(spec["total"])
        if not np.isnan(spec["peak_ratio"]) and spec["peak_ratio"] >= VOTE_PEAK_RATIO:
            votes.append(spec["peak_freq"])

    if inband:
        out["inband_ratio_mean"] = float(np.mean(inband))
        out["oob_ratio_mean"] = float(np.mean(oob))
        out["log_total_power_mean"] = float(np.log1p(np.mean(totals)))
        out["frac_voting_sub"] = len(votes) / len(active)

    if len(votes) >= 2:
        v = np.array(votes)
        out["peak_freq_agreement"] = float(np.mean(np.abs(v - np.median(v)) <= PEAK_FREQ_TOL))
        out["peak_freq_std"] = float(np.std(v))
    elif len(votes) == 1:
        out["peak_freq_agreement"] = 1.0
        out["peak_freq_std"] = 0.0

    combined = np.mean(matrix[:, _top_variance(matrix, active)], axis=1)
    out["acf_breathing"] = _autocorr_breathing(bandpass(combined - np.mean(combined), fs), fs)
    centered = combined - np.mean(combined)
    std = np.std(centered)
    if std > 0:
        out["motion_jump"] = float(np.percentile(np.abs(np.diff(centered)), 95) / std)
        out["motion_kurtosis"] = float(_kurtosis(centered, fisher=True, bias=False))
    out["nonstat_var_cv"], out["nonstat_max_ratio"] = _nonstationarity(centered)
    return out


def advanced_features(matrix, fs):
    """Coherence (PCA, correlation), breath-interval variability and spectral sharpness."""
    out = dict.fromkeys([
        "pca1_var_ratio", "pca1_pca2_ratio", "mean_subcarrier_corr", "num_breaths",
        "breaths_per_min", "bbi_mean", "bbi_std", "bbi_cv", "breath_amp_cv",
        "inband_snr", "inband_flatness",
    ], np.nan)
    active = _active_subcarriers(matrix)
    if len(active) == 0 or fs is None or fs <= 0:
        return out

    filtered = np.column_stack([bandpass(matrix[:, sc], fs) for sc in active])
    if filtered.shape[1] >= 2 and filtered.shape[0] >= 10:
        centered = filtered - filtered.mean(axis=0, keepdims=True)
        eig = np.linalg.svd(centered, full_matrices=False, compute_uv=False) ** 2
        total = np.sum(eig)
        if total > 0:
            out["pca1_var_ratio"] = float(eig[0] / total)
            if len(eig) >= 2 and eig[1] > 0:
                out["pca1_pca2_ratio"] = float(eig[0] / eig[1])
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.corrcoef(filtered, rowvar=False)
        vals = corr[np.triu_indices_from(corr, k=1)]
        vals = vals[np.isfinite(vals)]
        if len(vals) > 0:
            out["mean_subcarrier_corr"] = float(np.mean(vals))

    top = _top_variance(matrix, active)
    signal = np.mean(np.column_stack([bandpass(matrix[:, i], fs) for i in top]), axis=1)

    if len(signal) >= 30 and np.std(signal) > 0:
        peaks, _ = find_peaks(signal, distance=max(1, int(fs / HIGH_FREQ)), height=0.0)
        out["num_breaths"] = int(len(peaks))
        out["breaths_per_min"] = float(len(peaks) / (len(signal) / fs) * 60.0)
        if len(peaks) >= 3:
            bbi = np.diff(peaks) / fs
            m = np.mean(bbi)
            out["bbi_mean"] = float(m)
            out["bbi_std"] = float(np.std(bbi))
            if m > 0:
                out["bbi_cv"] = float(np.std(bbi) / m)
            heights = signal[peaks]
            if np.mean(heights) > 0:
                out["breath_amp_cv"] = float(np.std(heights) / np.mean(heights))

    if len(signal) >= 10:
        yf = np.abs(fft(signal - np.mean(signal)))
        xf = fftfreq(len(signal), 1 / fs)
        pos = xf > 0
        xf, yf = xf[pos], yf[pos]
        bp = yf[(xf >= LOW_FREQ) & (xf <= HIGH_FREQ)] ** 2
        if len(bp) > 0 and np.sum(bp) > 0:
            if np.median(bp) > 0:
                out["inband_snr"] = float(np.max(bp) / np.median(bp))
            if np.mean(bp) > 0:
                out["inband_flatness"] = float(np.exp(np.mean(np.log(bp + 1e-12))) / np.mean(bp))
    return out


def window_features(timestamps, matrix, top_k=TOP_K_SUBCARRIERS, resample_hz=None):
    """Compute all features for one window, or return None if it holds too little data.

    `matrix` has shape (n_packets, n_subcarriers) and holds amplitudes. With
    `resample_hz`, the window is first interpolated onto a uniform grid, which removes
    jitter and makes the sample count independent of the packet rate.
    """
    timestamps = np.asarray(timestamps, dtype=float)
    matrix = np.asarray(matrix, dtype=float)
    if len(timestamps) < MIN_WINDOW_PACKETS or matrix.ndim != 2:
        return None
    n_packets = len(timestamps)
    if resample_hz is not None:
        timestamps, matrix = resample_uniform(timestamps, matrix, resample_hz)
        if len(timestamps) < MIN_WINDOW_PACKETS:
            return None
    fs = estimate_fs(timestamps)
    if fs is None:
        return None

    scores = subcarrier_scores(matrix, fs)
    if np.all(scores == 0):
        top_idx = np.argsort(np.var(matrix, axis=0))[-top_k:]
    else:
        top_idx = np.argsort(scores)[-top_k:]
    combined = np.mean(matrix[:, top_idx], axis=1)
    filtered = bandpass(combined - np.mean(combined), fs)

    row = {
        "fs": fs,
        "num_packets": n_packets,
        "selected_subcarrier_count": len(top_idx),
        "selected_score_mean": float(np.mean(scores[top_idx])),
        "selected_score_std": float(np.std(scores[top_idx])),
    }
    row.update(time_domain_features(filtered))
    row.update(fft_band_features(filtered, fs))
    row.update(multichannel_features(matrix, fs))
    row.update(advanced_features(matrix, fs))
    return row
