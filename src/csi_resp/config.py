"""Experiment constants and the recording manifest."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
SAMPLE_FILE = REPO_ROOT / "data" / "sample" / "synthetic_12bpm.txt.gz"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODEL_PATH = REPO_ROOT / "models" / "two_stage_logreg.json"

WINDOW_SEC = 15
STRIDE_SEC = 5
# Under-represented classes get a smaller stride. This adds windows, not independent data.
STRIDE_BY_LABEL = {"irregular": 2, "motion": 3}

# Used by the preprocessing experiment. 25 Hz stays below the lowest packet rate observed.
RESAMPLE_HZ = 25.0

LABELS = {
    "paced8_120s.txt": "regular",
    "paced10_120s.txt": "regular",
    "paced12_120s.txt": "regular",
    "paced14_120s.txt": "regular",
    "paced16_120s.txt": "regular",
    "paced18_120s.txt": "regular",
    "paced20_120s.txt": "regular",
    "natural_120s.txt": "regular",
    "natural2_120s.txt": "regular",
    "deep_breathing_120s.txt": "regular",
    "irregular_120s.txt": "irregular",
    "panting_120s.txt": "irregular",
    "irregular2_60s.txt": "irregular",
    "irregular3_60s.txt": "irregular",
    "irregular4_60s.txt": "irregular",
    "irregular5_60s.txt": "irregular",
    "motion_120s.txt": "motion",
    "motion_300s.txt": "motion",
    "motion2_60s.txt": "motion",
    "motion3_60s.txt": "motion",
    "empty_room_120s.txt": "empty",
    "empty2_300s.txt": "empty",
    "empty3_300s.txt": "empty",
}

TARGET_BPM = {f"paced{b}_120s.txt": b for b in (8, 10, 12, 14, 16, 18, 20)}

# Metadata columns; every other column in the window table is a model feature.
NON_FEATURE_COLUMNS = [
    "file_name", "window_start", "window_end", "label", "target_bpm", "fs", "num_packets",
]

# Features whose scale depends on the number of packets in the window.
PACKET_COUNT_DEPENDENT = [
    "peak_power", "total_power", "band_energy_0_1_0_2", "band_energy_0_2_0_3",
    "band_energy_0_3_0_5", "signal_energy", "log_total_power_mean",
    "selected_score_mean", "selected_score_std",
]

# Decision thresholds carried over from the course project. They were chosen during
# live testing, so they are engineering settings and not validated operating points.
IRREGULAR_PROBA_HI = 0.62
IRREGULAR_PROBA_LO = 0.45
MIN_PEAK_RATIO_GOOD = 0.35
MAX_ENTROPY_GOOD = 1.60
BPM_WINDOW_SEC = 30
PREDICT_EVERY_SEC = 5
SMOOTH_HISTORY = 3
