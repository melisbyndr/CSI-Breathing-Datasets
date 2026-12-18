"""Leakage-aware evaluation. Writes results/metrics.json and per-recording tables.

Primary protocol: leave-one-recording-out (LORO) with feature selection inside each
training fold. Confidence intervals come from a bootstrap over recordings, because
recordings rather than overlapping windows are the independent units.

Every recording comes from one participant in one room, so none of these numbers
measure generalization to new people or environments.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from . import config as c
from .dataset import load_table
from .features import parse_file, window_features
from .modeling import logreg, select_features

BOOTSTRAP_ROUNDS = 2000
SEED = 42

# The feature sets reported in the original course paper. They were chosen using all
# recordings, so scores for them are optimistic; kept only to quantify that effect.
PAPER_FEATURES = {
    "stage1": ["oob_ratio_mean", "motion_jump", "nonstat_var_cv", "range", "peak_power",
               "nonstat_max_ratio", "peak_freq_std", "log_total_power_mean"],
    "stage2": ["motion_kurtosis", "log_total_power_mean", "inband_ratio_mean",
               "selected_score_mean", "nonstat_var_cv", "peak_freq", "mid_freq_ratio",
               "estimated_bpm"],
}


def macro_f1(y, pred, labels=None):
    return float(f1_score(y, pred, average="macro", labels=labels, zero_division=0))


def bootstrap_ci(y, pred, groups, rounds=BOOTSTRAP_ROUNDS, seed=SEED):
    """95% percentile interval for macro-F1, resampling whole recordings."""
    rng = np.random.default_rng(seed)
    y, pred, groups = np.asarray(y), np.asarray(pred), np.asarray(groups)
    labels = sorted(set(y))
    by_group = {g: np.where(groups == g)[0] for g in np.unique(groups)}
    names = list(by_group)
    scores = []
    for _ in range(rounds):
        idx = np.concatenate([by_group[names[i]] for i in rng.integers(0, len(names), len(names))])
        scores.append(macro_f1(y[idx], pred[idx], labels))
    return [float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))]


def loro_predict(X, y, groups, fit_predict):
    """Pool out-of-fold predictions; each recording is predicted by a model that never saw it."""
    pred = np.empty(len(y), dtype=object)
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        pred[te] = fit_predict(X[tr], y[tr], groups[tr], X[te])
    return pred


def fit_fixed(model_factory):
    def run(X_tr, y_tr, _groups, X_te):
        return model_factory().fit(X_tr, y_tr).predict(X_te)
    return run


def fit_nested(X_tr, y_tr, groups_tr, X_te):
    idx, _ = select_features(X_tr, y_tr, groups_tr)
    return logreg().fit(X_tr[:, idx], y_tr).predict(X_te[:, idx])


def summarize(y, pred, groups):
    return {"macro_f1": macro_f1(y, pred, sorted(set(y))), "ci95": bootstrap_ci(y, pred, groups)}


def comparison_models():
    return {
        "logreg": logreg,
        "linear_svm": lambda: make_pipeline(
            StandardScaler(), LinearSVC(class_weight="balanced", C=1.0)),
        "rf_regularized": lambda: RandomForestClassifier(
            n_estimators=200, max_depth=6, min_samples_leaf=5, class_weight="balanced",
            random_state=SEED, n_jobs=-1),
        "decision_tree": lambda: DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=5, class_weight="balanced", random_state=SEED),
    }


def evaluate_stage(df, cols, y_col, stage):
    X, y, g = df[cols].values, df[y_col].values, df["file_name"].values
    out = {"n_windows": len(y), "n_recordings": int(df["file_name"].nunique())}

    # Random window split: reproduces the leak caused by overlapping windows.
    pred = np.empty(len(y), dtype=object)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        pred[te] = logreg().fit(X[tr], y[tr]).predict(X[te])
    out["random_split_all_features"] = {"macro_f1": macro_f1(y, pred, sorted(set(y)))}

    out["majority_baseline"] = summarize(
        y, loro_predict(X, y, g, fit_fixed(lambda: DummyClassifier(strategy="most_frequent"))), g)
    out["loro_all_features"] = summarize(y, loro_predict(X, y, g, fit_fixed(logreg)), g)

    paper = [cols.index(f) for f in PAPER_FEATURES[stage]]
    out["loro_paper_features_optimistic"] = summarize(
        y, loro_predict(X[:, paper], y, g, fit_fixed(logreg)), g)

    nested = loro_predict(X, y, g, fit_nested)
    out["loro_nested_selection"] = summarize(y, nested, g)
    labels = sorted(set(y))
    out["confusion_nested"] = {
        "labels": labels, "matrix": confusion_matrix(y, nested, labels=labels).tolist(),
    }
    def fit_top_n(n):
        def run(X_tr, y_tr, groups_tr, X_te):
            idx, _ = select_features(X_tr, y_tr, groups_tr, n=n)
            return logreg().fit(X_tr[:, idx], y_tr).predict(X_te[:, idx])
        return run

    out["nested_feature_count"] = {
        str(n): summarize(y, loro_predict(X, y, g, fit_top_n(n)), g) for n in (5, 8, 12)
    }
    out["model_comparison_all_features"] = {
        name: summarize(y, loro_predict(X, y, g, fit_fixed(mk)), g)
        for name, mk in comparison_models().items()
    }
    per_rec = pd.DataFrame({"stage": stage, "recording": g, "true_label": y, "correct": nested == y})
    per_rec = per_rec.groupby(["stage", "true_label", "recording"], as_index=False).agg(
        accuracy=("correct", "mean"), n_windows=("correct", "size"))
    return out, per_rec


def evaluate_end_to_end(df, cols):
    """Run both stages for every held-out recording and score the final three-way decision."""
    X = df[cols].values
    g = df["file_name"].values
    resp = df["respiration"].values
    label = df["label"].values
    truth = np.where(resp == "respiration", label, "non_respiration")
    pred = np.empty(len(X), dtype=object)
    for tr, te in LeaveOneGroupOut().split(X, resp, g):
        idx1, _ = select_features(X[tr], resp[tr], g[tr])
        stage1 = logreg().fit(X[tr][:, idx1], resp[tr])
        breathing = resp[tr] == "respiration"
        idx2, _ = select_features(X[tr][breathing], label[tr][breathing], g[tr][breathing])
        stage2 = logreg().fit(X[tr][breathing][:, idx2], label[tr][breathing])
        is_resp = stage1.predict(X[te][:, idx1]) == "respiration"
        pattern = stage2.predict(X[te][:, idx2])
        pred[te] = np.where(is_resp, pattern, "non_respiration")
    labels = sorted(set(truth))
    return {
        **summarize(truth, pred, g),
        "labels": labels,
        "confusion": confusion_matrix(truth, pred, labels=labels).tolist(),
    }


def evaluate_bpm(data_dir):
    """FFT breathing-rate error against the paced target, for several window lengths.

    The target is the rate the participant was pacing to, not a reference sensor.
    """
    rows, full_record = [], {}
    for name, target in c.TARGET_BPM.items():
        ts, mat = parse_file(Path(data_dir) / name)
        rel = ts - ts[0]
        full_record[name] = float(window_features(ts, mat)["estimated_bpm"])
        for w in (15, 30, 60):
            start = 0.0
            while start + w <= rel[-1]:
                m = (rel >= start) & (rel < start + w)
                f = window_features(ts[m], mat[m])
                if f is not None:
                    rows.append({"recording": name, "target": target, "window_sec": w,
                                 "estimate": f["estimated_bpm"],
                                 "abs_error": abs(f["estimated_bpm"] - target)})
                start += c.STRIDE_SEC
    df = pd.DataFrame(rows)
    rng = np.random.default_rng(SEED)
    summary = {}
    for w, part in df.groupby("window_sec"):
        per_rec = part.groupby("recording")["abs_error"].mean().values
        boots = [np.mean(rng.choice(per_rec, len(per_rec))) for _ in range(BOOTSTRAP_ROUNDS)]
        summary[str(w)] = {
            "mae": float(part["abs_error"].mean()),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "within_2_bpm": float((part["abs_error"] <= 2).mean()),
            "n_windows": int(len(part)),
        }
    return {"by_window": summary, "full_120s_record_estimates": full_record}, df


def run(data_dir):
    warnings.filterwarnings("ignore", category=UserWarning)
    c.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df, cols = load_table()
    breathing = df[df["label"].isin(["regular", "irregular"])]

    print("Evaluating Stage 1...", flush=True)
    s1, rec1 = evaluate_stage(df, cols, "respiration", "stage1")
    print("Evaluating Stage 2...", flush=True)
    s2, rec2 = evaluate_stage(breathing, cols, "label", "stage2")
    print("Evaluating the full pipeline...", flush=True)
    e2e = evaluate_end_to_end(df, cols)

    print("Running the preprocessing experiment...", flush=True)
    resampled, rcols = load_table("windows_resampled.csv")
    r_breathing = resampled[resampled["label"].isin(["regular", "irregular"])]
    keep = [x for x in cols if x not in c.PACKET_COUNT_DEPENDENT]
    prep = {}
    for stage, base, res, y_col in (("stage1", df, resampled, "respiration"),
                                    ("stage2", breathing, r_breathing, "label")):
        variants = {"baseline": (base, cols), "resampled_25hz": (res, rcols),
                    "no_packet_dependent_features": (base, keep)}
        prep[stage] = {}
        for name, (d, k) in variants.items():
            X, y, g = d[k].values, d[y_col].values, d["file_name"].values
            prep[stage][name] = summarize(y, loro_predict(X, y, g, fit_nested), g)

    print("Evaluating breathing rate...", flush=True)
    bpm, bpm_rows = evaluate_bpm(data_dir)

    metrics = {
        "dataset": {
            "recordings": int(df["file_name"].nunique()),
            "windows": len(df),
            "windows_per_label": df["label"].value_counts().to_dict(),
            "recordings_per_label": df.groupby("label")["file_name"].nunique().to_dict(),
            "packet_rate_hz": [float(df["fs"].min()), float(df["fs"].max())],
        },
        "stage1": s1, "stage2": s2, "end_to_end": e2e,
        "preprocessing_experiment": prep, "breathing_rate": bpm,
    }
    with open(c.RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    pd.concat([rec1, rec2]).to_csv(c.RESULTS_DIR / "per_recording_accuracy.csv", index=False)
    bpm_rows.to_csv(c.RESULTS_DIR / "bpm_windows.csv", index=False)
    print("Saved results to", c.RESULTS_DIR)
