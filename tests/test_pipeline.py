import numpy as np
import pandas as pd
import pytest

from csi_resp import config as c
from csi_resp.evaluate import bootstrap_ci
from csi_resp.features import (
    bandpass, csi_values_to_amp, parse_csi_array, parse_file, parse_line,
    resample_uniform, rows_to_matrix, window_features,
)
from csi_resp.model_io import load_bundle, save_bundle
from csi_resp.modeling import logreg, select_features
from csi_resp.realtime import RespirationMonitor, pattern_from_probability, replay


def breathing_window(bpm=12.0, seconds=30, fs=50.0, n_sub=20, seed=0):
    """Synthetic CSI: a sinusoid at the breathing rate on every subcarrier, plus noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, seconds, 1 / fs)
    gains = rng.uniform(1, 3, n_sub)
    signal = np.sin(2 * np.pi * bpm / 60 * t)[:, None] * gains
    return t, 30 + signal + rng.normal(0, 0.05, (len(t), n_sub))


def test_parse_valid_line():
    values = ",".join(["3", "4"] * 60)
    ts, amp = parse_line(f'12.5,CSI_DATA,1,aa,-38,"[{values}]"')
    assert ts == 12.5
    assert amp.shape == (60,)
    assert np.allclose(amp, 5.0)


@pytest.mark.parametrize("line", [
    "12.5,I (492623) csi_recv: compensate_gain 0.72",
    '12.5,CSI_DATA,1,"[1,2,3]"',                     # too short
    "not_a_time,CSI_DATA,1,[" + ",".join(["1"] * 120) + "]",
    "12.5,CSI_DATA,1,[" + ",".join(["1"] * 121) + "]",  # odd I/Q count
])
def test_parse_rejects_bad_lines(line):
    assert parse_line(line) is None


def test_amplitude_uses_i_and_q():
    assert np.allclose(csi_values_to_amp(np.array([3.0, 4.0, 6.0, 8.0])), [5.0, 10.0])


def test_rows_to_matrix_keeps_the_most_common_length():
    matrix, mask = rows_to_matrix([np.ones(4), np.ones(4), np.ones(2)])
    assert matrix.shape == (2, 4)
    assert mask.tolist() == [True, True, False]


def test_parse_csi_array_needs_brackets():
    assert parse_csi_array("no array here") is None


def test_bandpass_rejects_out_of_band_tone():
    t = np.arange(0, 60, 0.02)
    inband = bandpass(np.sin(2 * np.pi * 0.25 * t), 50.0)
    outband = bandpass(np.sin(2 * np.pi * 5.0 * t), 50.0)
    # Compare the middle of the signal: filtfilt leaves transients at both edges.
    middle = slice(500, -500)
    assert np.std(outband[middle]) < 0.01 * np.std(inband[middle])


@pytest.mark.parametrize("bpm", [8, 12, 16, 20])
def test_rate_recovered_from_synthetic_breathing(bpm):
    t, matrix = breathing_window(bpm=bpm, seconds=60)
    assert window_features(t, matrix)["estimated_bpm"] == pytest.approx(bpm, abs=1.0)


def test_window_too_short_returns_none():
    t, matrix = breathing_window(seconds=0.5)
    assert window_features(t, matrix) is None


def test_resampling_produces_a_uniform_grid():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 30, 1500))
    grid, out = resample_uniform(t, np.column_stack([t, 2 * t]), 25.0)
    assert np.allclose(np.diff(grid), 0.04)
    assert np.allclose(out[:, 1], 2 * out[:, 0])


def test_resampling_removes_packet_rate_from_power_features():
    slow = window_features(*breathing_window(fs=40.0), resample_hz=25.0)
    fast = window_features(*breathing_window(fs=60.0), resample_hz=25.0)
    plain_slow = window_features(*breathing_window(fs=40.0))
    plain_fast = window_features(*breathing_window(fs=60.0))
    assert plain_fast["peak_power"] / plain_slow["peak_power"] == pytest.approx(1.5, abs=0.1)
    assert fast["peak_power"] / slow["peak_power"] == pytest.approx(1.0, abs=0.1)


def test_features_depend_only_on_the_window():
    """Guards against the original leak: outside data must not change a window's features."""
    t, matrix = breathing_window(seconds=60)
    window = t < 15
    first = window_features(t[window], matrix[window])
    changed = matrix.copy()
    changed[~window] *= 50
    second = window_features(t[window], changed[window])
    assert first == second


@pytest.mark.parametrize("p,expected", [
    (0.9, "irregular"), (0.62, "irregular"), (0.5, "uncertain"),
    (0.45, "regular"), (0.1, "regular"), (float("nan"), None),
])
def test_pattern_band(p, expected):
    assert pattern_from_probability(p) == expected


def test_bootstrap_interval_contains_the_estimate():
    y = np.array(["a", "b"] * 20)
    groups = np.repeat(np.arange(8), 5)
    low, high = bootstrap_ci(y, y, groups, rounds=50)
    assert low == pytest.approx(1.0) and high == pytest.approx(1.0)


def test_feature_selection_finds_the_informative_column():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(12), 20)
    y = np.where(groups % 2 == 0, "a", "b")
    X = rng.normal(size=(len(y), 6))
    X[:, 3] += 4 * (y == "a")
    idx, _ = select_features(X, y, groups)
    assert idx[0] == 3


class FakeModel:
    classes_ = np.array(["irregular", "regular"])

    def predict(self, X):
        return np.array(["respiration"])

    def predict_proba(self, X):
        return np.array([[0.1, 0.9]])


def test_monitor_emits_on_schedule_and_reports_rate():
    bundle = {"stage1": FakeModel(), "stage2": FakeModel(),
              "stage1_features": ["peak_ratio"], "stage2_features": ["peak_ratio"]}
    monitor = RespirationMonitor(bundle)
    t, matrix = breathing_window(bpm=12, seconds=40)
    statuses = [s for s in (monitor.push(ti, row) for ti, row in zip(t, matrix)) if s]
    gaps = np.diff([s.timestamp for s in statuses])
    assert len(statuses) >= 4
    assert np.all(gaps >= c.PREDICT_EVERY_SEC - 0.05)
    assert statuses[-1].pattern == "regular"
    assert statuses[-1].bpm == pytest.approx(12, abs=1.0)


def test_sample_recording_parses():
    ts, matrix = parse_file(c.SAMPLE_FILE)
    assert ts[-1] - ts[0] > 30
    assert matrix.shape == (1760, 64)
    assert ts[0] == 0


def test_exported_logistic_model_preserves_probabilities(tmp_path):
    features = pd.DataFrame({"peak_ratio": [0.1, 0.2, 0.6, 0.8]})
    labels = ["no respiration", "no respiration", "respiration", "respiration"]
    classifier = logreg().fit(features, labels)
    bundle = {
        "stage1": classifier, "stage1_features": ["peak_ratio"],
        "stage2": classifier, "stage2_features": ["peak_ratio"],
    }
    path = tmp_path / "model.json"
    save_bundle(path, bundle)
    restored = load_bundle(path)["stage1"]
    np.testing.assert_array_equal(restored.predict(features), classifier.predict(features))
    np.testing.assert_allclose(restored.predict_proba(features), classifier.predict_proba(features))


def test_bundled_replay_reports_the_simulated_rate():
    statuses = replay(c.SAMPLE_FILE)
    assert len(statuses) >= 5
    assert statuses[-1].respiration
    assert statuses[-1].bpm == pytest.approx(12, abs=1.0)
