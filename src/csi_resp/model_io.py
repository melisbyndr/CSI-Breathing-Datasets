"""Serialize the fitted binary logistic classifiers as numerical parameters."""

import json

import numpy as np
from scipy.special import expit


class BinaryLogisticModel:
    def __init__(self, parameters):
        self.classes_ = np.asarray(parameters["classes"])
        self.mean = np.asarray(parameters["mean"], dtype=float)
        self.scale = np.asarray(parameters["scale"], dtype=float)
        self.weights = np.asarray(parameters["weights"], dtype=float)
        self.intercept = float(parameters["intercept"])

    def _scores(self, features):
        standardized = (np.asarray(features, dtype=float) - self.mean) / self.scale
        return standardized @ self.weights + self.intercept

    def predict(self, features):
        return self.classes_[(self._scores(features) > 0).astype(int)]

    def predict_proba(self, features):
        positive = expit(self._scores(features))
        return np.column_stack((1 - positive, positive))


def save_bundle(path, bundle):
    parameters = {
        key: value for key, value in bundle.items() if key not in ("stage1", "stage2")
    }
    for stage in ("stage1", "stage2"):
        scaler = bundle[stage].named_steps["scaler"]
        classifier = bundle[stage].named_steps["clf"]
        parameters[stage] = {
            "classes": classifier.classes_.tolist(),
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "weights": classifier.coef_[0].tolist(),
            "intercept": float(classifier.intercept_[0]),
        }
    path.write_text(json.dumps(parameters, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_bundle(path):
    with open(path, encoding="utf-8") as file:
        bundle = json.load(file)
    for stage in ("stage1", "stage2"):
        bundle[stage] = BinaryLogisticModel(bundle[stage])
    return bundle
