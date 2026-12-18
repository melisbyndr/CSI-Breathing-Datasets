"""Build window-level feature tables from the raw recordings."""

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as c
from .features import parse_file, window_features


def recording_windows(file_name, label, timestamps, matrix, resample_hz=None):
    """Slide the analysis window over one recording and return feature rows."""
    rel_t = timestamps - timestamps[0]
    stride = c.STRIDE_BY_LABEL.get(label, c.STRIDE_SEC)
    rows, start = [], 0.0
    while start + c.WINDOW_SEC <= rel_t[-1]:
        end = start + c.WINDOW_SEC
        mask = (rel_t >= start) & (rel_t < end)
        feats = window_features(timestamps[mask], matrix[mask], resample_hz=resample_hz)
        if feats is not None:
            rows.append({
                "file_name": file_name,
                "window_start": start,
                "window_end": end,
                "label": label,
                "target_bpm": c.TARGET_BPM.get(file_name, np.nan),
                **feats,
            })
        start += stride
    return rows


def build_tables(data_dir):
    """Write the baseline and resampled window tables to data/processed."""
    data_dir = Path(data_dir)
    missing = [f for f in c.LABELS if not (data_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} recordings missing from {data_dir}: {missing[:3]}")
    baseline, resampled = [], []
    for name, label in c.LABELS.items():
        print("Processing", name, flush=True)
        ts, mat = parse_file(data_dir / name)
        baseline += recording_windows(name, label, ts, mat)
        resampled += recording_windows(name, label, ts, mat, resample_hz=c.RESAMPLE_HZ)
    c.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(baseline).to_csv(c.PROCESSED_DIR / "windows.csv", index=False)
    pd.DataFrame(resampled).to_csv(c.PROCESSED_DIR / "windows_resampled.csv", index=False)
    print(f"Saved {len(baseline)} baseline and {len(resampled)} resampled windows")


def load_table(name="windows.csv"):
    """Load a window table and return (dataframe, feature columns)."""
    df = pd.read_csv(c.PROCESSED_DIR / name)
    cols = [x for x in df.columns if x not in c.NON_FEATURE_COLUMNS]
    df[cols] = df[cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    df["respiration"] = df["label"].map(
        lambda x: "respiration" if x in ("regular", "irregular") else "non_respiration"
    )
    return df, cols
