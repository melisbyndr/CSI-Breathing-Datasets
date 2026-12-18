"""Fit the final two-stage model on all recordings."""

import json

import sklearn

from . import config as c
from .dataset import load_table
from .model_io import save_bundle
from .modeling import l1_coefficients, logreg, select_features


def fit_bundle(df, cols):
    bundle = {"sklearn_version": sklearn.__version__, "model_type": "two_stage_logreg"}
    breathing = df[df["label"].isin(["regular", "irregular"])]
    for stage, d, y_col in (("stage1", df, "respiration"), ("stage2", breathing, "label")):
        X, y, g = d[cols].values, d[y_col].values, d["file_name"].values
        idx, best_c = select_features(X, y, g)
        names = [cols[i] for i in idx]
        bundle[stage] = logreg().fit(d[names], y)
        bundle[f"{stage}_features"] = names
        bundle[f"{stage}_l1_c"] = best_c
        coefs = l1_coefficients(X, y, best_c)
        bundle[f"{stage}_l1_coefficients"] = {cols[i]: float(coefs[i]) for i in idx}
    return bundle


def run():
    df, cols = load_table()
    bundle = fit_bundle(df, cols)
    c.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_bundle(c.MODEL_PATH, bundle)
    summary = {k: v for k, v in bundle.items() if k not in ("stage1", "stage2")}
    print("Saved", c.MODEL_PATH)
    print(json.dumps(summary, indent=2))
