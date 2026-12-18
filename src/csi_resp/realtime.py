"""Real-time monitor, plus its three packet sources: a saved file, a serial port, a recorder."""

import time
from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as c
from .features import MIN_WINDOW_PACKETS, open_recording, parse_line, rows_to_matrix, window_features
from .model_io import load_bundle


def pattern_from_probability(p_irregular):
    """Map P(irregular) to a label, keeping a neutral band instead of forcing a choice.

    The rule is stateless: it uses two thresholds and has no memory of the previous label.
    """
    if pd.isna(p_irregular):
        return None
    if p_irregular >= c.IRREGULAR_PROBA_HI:
        return "irregular"
    if p_irregular <= c.IRREGULAR_PROBA_LO:
        return "regular"
    return "uncertain"


@dataclass
class Status:
    timestamp: float
    respiration: bool
    pattern: str | None
    bpm: float
    bpm_quality: str

    def text(self):
        if not self.respiration:
            return "Sit still / no clear respiration detected"
        pattern = self.pattern or "pattern unknown"
        if pd.isna(self.bpm):
            return f"Respiration detected / {pattern} / BPM unavailable"
        name = "BPM" if self.bpm_quality == "good" else "BPM estimate"
        return f"Respiration detected / {pattern} / {name} {self.bpm:.1f}"


class RespirationMonitor:
    """Consume CSI packets; emit a smoothed `Status` every few seconds of data time."""

    def __init__(self, bundle):
        self.bundle = bundle
        self.timestamps, self.rows = deque(), deque()
        self.history = deque(maxlen=c.SMOOTH_HISTORY)
        self.last_prediction = None
        self.buffer_sec = max(c.WINDOW_SEC, c.BPM_WINDOW_SEC) + 2

    def _window(self, seconds):
        now = self.timestamps[-1]
        selected = [(t, r) for t, r in zip(self.timestamps, self.rows) if now - t <= seconds]
        if len(selected) < MIN_WINDOW_PACKETS:
            return None
        matrix, keep = rows_to_matrix([r for _, r in selected])
        ts = np.array([t for (t, _), k in zip(selected, keep) if k])
        if len(ts) < MIN_WINDOW_PACKETS or ts[-1] - ts[0] < seconds * 0.85:
            return None
        return ts, matrix

    @staticmethod
    def _inputs(features, names):
        frame = pd.DataFrame([features])
        return frame[names].replace([np.inf, -np.inf], np.nan).fillna(0)

    def push(self, timestamp, amplitude):
        """Add a packet. Returns a Status when a new prediction is due, otherwise None."""
        self.timestamps.append(timestamp)
        self.rows.append(amplitude)
        while timestamp - self.timestamps[0] > self.buffer_sec:
            self.timestamps.popleft()
            self.rows.popleft()
        if self.last_prediction is not None and timestamp - self.last_prediction < c.PREDICT_EVERY_SEC:
            return None
        window = self._window(c.WINDOW_SEC)
        if window is None:
            return None
        self.last_prediction = timestamp
        features = window_features(*window)
        if features is None:
            return None
        return self._decide(timestamp, features)

    def _decide(self, timestamp, features):
        b = self.bundle
        is_resp = b["stage1"].predict(self._inputs(features, b["stage1_features"]))[0] == "respiration"
        p_irr, bpm, quality = np.nan, np.nan, "unknown"
        if is_resp:
            stage2 = b["stage2"]
            proba = stage2.predict_proba(self._inputs(features, b["stage2_features"]))[0]
            p_irr = float(proba[list(stage2.classes_).index("irregular")])
            long_window = self._window(c.BPM_WINDOW_SEC)
            source = (window_features(*long_window) if long_window else None) or features
            bpm = source["estimated_bpm"]
            good = (source["peak_ratio"] >= c.MIN_PEAK_RATIO_GOOD
                    and source["spectral_entropy"] <= c.MAX_ENTROPY_GOOD)
            quality = "good" if good else "low"
        self.history.append({"resp": is_resp, "p_irr": p_irr, "bpm": bpm, "quality": quality})

        votes = [h["resp"] for h in self.history]
        smooth_resp = sum(votes) * 2 > len(votes)
        p_values = [h["p_irr"] for h in self.history if not pd.isna(h["p_irr"])]
        bpm_values = [h["bpm"] for h in self.history if not pd.isna(h["bpm"])]
        qualities = [h["quality"] for h in self.history]
        return Status(
            timestamp=timestamp,
            respiration=smooth_resp,
            pattern=pattern_from_probability(np.median(p_values) if p_values else np.nan)
            if smooth_resp else None,
            bpm=float(np.median(bpm_values)) if bpm_values else np.nan,
            bpm_quality=max(set(qualities), key=qualities.count),
        )


def replay(path, model_path=c.MODEL_PATH, speed=0.0):
    """Feed a saved recording through the monitor. speed=0 runs as fast as possible."""
    monitor = RespirationMonitor(load_bundle(model_path))
    start, wall_start, statuses = None, time.time(), []
    with open_recording(path) as f:
        for line in f:
            parsed = parse_line(line)
            if parsed is None:
                continue
            ts, amp = parsed
            start = ts if start is None else start
            if speed > 0:
                delay = (ts - start) / speed - (time.time() - wall_start)
                if delay > 0:
                    time.sleep(delay)
            status = monitor.push(ts, amp)
            if status is not None:
                statuses.append(status)
                print(f"[t+{ts - start:5.1f}s] {status.text()}", flush=True)
    if not statuses:
        print("The recording was too short to produce a prediction.")
    return statuses


def _open_serial(port, baud):
    try:
        import serial
    except ImportError as exc:
        raise SystemExit('pyserial is required: pip install -e ".[hardware]"') from exc
    return serial.Serial(port, baud, timeout=1)


def live(port, baud=115200, model_path=c.MODEL_PATH):
    """Run the monitor on packets from an ESP32 receiver."""
    monitor = RespirationMonitor(load_bundle(model_path))
    ser = _open_serial(port, baud)
    ser.reset_input_buffer()
    print(f"Reading {port} at {baud} baud. Press CTRL+C to stop.")
    try:
        while True:
            raw = ser.readline()
            if not raw:
                continue
            text = raw.decode("utf-8", errors="ignore").strip()
            parsed = parse_line(f"{time.time()},{text}")
            if parsed is None:
                continue
            status = monitor.push(*parsed)
            if status is not None:
                print(f"\r[{time.strftime('%H:%M:%S')}] {status.text()}".ljust(90), end="", flush=True)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        ser.close()


def record(port, out, seconds, baud=115200, countdown=5):
    """Save a timestamped serial capture in the format the rest of the pipeline reads."""
    ser = _open_serial(port, baud)
    print(f"Recording starts in {countdown} s...")
    time.sleep(countdown)
    ser.reset_input_buffer()
    start = time.time()
    try:
        with open(out, "w", encoding="utf-8") as f:
            while time.time() - start < seconds:
                line = ser.readline()
                if line:
                    f.write(f"{time.time()},{line.decode(errors='ignore').strip()}\n")
    finally:
        ser.close()
    print("Saved", out)
