"""Model construction and leak-free feature selection."""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

C_GRID = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
N_SELECTED = 8


def logreg():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=5000)),
    ])


def _l1_fit(X, y, C):
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(
        penalty="l1", solver="liblinear", C=C, class_weight="balanced", max_iter=5000,
        random_state=0,  # liblinear's L1 solver is randomized
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf.fit(scaler.transform(X), y)
    return scaler, clf


def _top_features(X, y, C, n=N_SELECTED):
    _, clf = _l1_fit(X, y, C)
    order = np.argsort(-np.abs(clf.coef_[0]))[:n]
    return order[np.abs(clf.coef_[0][order]) > 1e-8]


def l1_coefficients(X, y, C):
    """Standardized L1 coefficients, for reporting."""
    return _l1_fit(X, y, C)[1].coef_[0]


def select_features(X, y, groups, c_grid=C_GRID, n=N_SELECTED):
    """Pick the L1 strength by inner grouped CV, then rank features on the same data.

    Call this on training data only. Evaluation code calls it inside each outer fold,
    so the held-out recording influences neither C nor the chosen features.
    """
    n_splits = min(3, len(set(groups)))
    best_score, best_c = -1.0, c_grid[0]
    for C in c_grid:
        scores = []
        for tr, va in GroupKFold(n_splits).split(X, y, groups):
            if len(set(y[tr])) < 2:
                continue
            idx = _top_features(X[tr], y[tr], C, n)
            if len(idx) == 0:
                continue
            model = logreg().fit(X[tr][:, idx], y[tr])
            scores.append(f1_score(y[va], model.predict(X[va][:, idx]), average="macro"))
        score = float(np.mean(scores)) if scores else -1.0
        if score > best_score:
            best_score, best_c = score, C
    idx = _top_features(X, y, best_c, n)
    if len(idx) == 0:  # a very strong penalty can zero everything
        idx = _top_features(X, y, max(c_grid), n)
    return idx, best_c
