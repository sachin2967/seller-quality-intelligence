"""Platt (sigmoid) calibration stored as two plain floats.

Storing parameters instead of a fitted estimator keeps the serving artifact small
and avoids version-coupled pickles. A nonnegative slope prevents score-order reversals.
"""

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

_EPS = 1e-12


def to_logit(scores) -> np.ndarray:
    s = np.clip(np.asarray(scores, dtype=float), _EPS, 1 - _EPS)
    return np.log(s / (1 - s))


def fit_platt(raw_scores, y_true) -> dict[str, float]:
    y = np.asarray(y_true)
    raw = np.asarray(raw_scores, dtype=float)
    if y.ndim != 1 or raw.shape != y.shape or set(y) != {0, 1}:
        raise ValueError("Calibration requires aligned scores and both binary classes.")
    if not np.isfinite(raw).all() or ((raw < 0) | (raw > 1)).any():
        raise ValueError("Calibration scores must be probabilities in [0, 1].")
    logits = to_logit(raw)
    model = LogisticRegression(C=1e6, max_iter=1000)
    model.fit(logits.reshape(-1, 1), y)
    slope = float(model.coef_[0, 0])
    intercept = float(model.intercept_[0])
    if slope < 0 or np.ptp(logits) == 0:
        # The constrained optimum is the cohort prevalence when the scores
        # are constant or the unconstrained sigmoid would reverse ranking.
        slope, intercept = 0.0, float(to_logit(y.mean()))
    return {"method": "platt_sigmoid_on_logit", "slope": slope, "intercept": intercept}


def apply_platt(raw_scores, params: dict) -> np.ndarray:
    z = params["slope"] * to_logit(raw_scores) + params["intercept"]
    return expit(z)
