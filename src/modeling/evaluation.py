"""Stratified uncertainty, paired model comparisons and seller review budgets."""

from collections.abc import Callable

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

Metric = Callable[[np.ndarray, np.ndarray], float]


def _validate(y_true, scores) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=float)
    if y.ndim != 1 or s.shape != y.shape or not len(y):
        raise ValueError("Expected aligned, nonempty 1-D labels and scores.")
    if not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
        raise ValueError("Labels must be binary and contain both classes.")
    if not np.isfinite(s).all():
        raise ValueError("Scores must be finite.")
    return y.astype(int), s


def _stratified_indices(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Resample positives and negatives separately so each replicate has both."""
    positives = np.flatnonzero(y == 1)
    negatives = np.flatnonzero(y == 0)
    return np.concatenate(
        (
            rng.choice(positives, size=len(positives), replace=True),
            rng.choice(negatives, size=len(negatives), replace=True),
        )
    )


def bootstrap_ci(
    y_true,
    scores,
    metric: Metric = average_precision_score,
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Percentile bootstrap interval for a ranking metric (stratified by class)."""
    y, s = _validate(y_true, scores)
    if not 0 < confidence < 1 or n_resamples < 10:
        raise ValueError("Use 0 < confidence < 1 and at least 10 resamples.")
    rng = np.random.default_rng(seed)
    values = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = _stratified_indices(y, rng)
        values[i] = metric(y[idx], s[idx])
    alpha = (1 - confidence) / 2
    return {
        "estimate": float(metric(y, s)),
        "lower": float(np.quantile(values, alpha)),
        "upper": float(np.quantile(values, 1 - alpha)),
        "confidence": confidence,
        "n_resamples": n_resamples,
    }


def paired_bootstrap_difference(
    y_true,
    challenger_scores,
    champion_scores,
    metric: Metric = average_precision_score,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap the metric difference (challenger - champion) on the same rows."""
    y, a = _validate(y_true, challenger_scores)
    _, b = _validate(y, champion_scores)
    if n_resamples < 10:
        raise ValueError("Use at least 10 resamples.")
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = _stratified_indices(y, rng)
        diffs[i] = metric(y[idx], a[idx]) - metric(y[idx], b[idx])
    return {
        "difference": float(metric(y, a) - metric(y, b)),
        "lower_95": float(np.quantile(diffs, 0.025)),
        "upper_95": float(np.quantile(diffs, 0.975)),
        "probability_challenger_better": float(np.mean(diffs > 0)),
        "n_resamples": n_resamples,
    }


def review_budget_metrics(
    y_true, scores, sellers, budgets=(50, 100, 200)
) -> list[dict]:
    """Review each seller once, ranked by their maximum snapshot score.

    A seller is positive when any retained snapshot is positive.
    """
    y, s = _validate(y_true, scores)
    sellers = np.asarray(sellers)
    if y.shape != sellers.shape:
        raise ValueError("Expected one seller ID per snapshot.")
    _, groups = np.unique(sellers, return_inverse=True)
    positive = np.zeros(groups.max() + 1, dtype=int)
    highest = np.full(len(positive), -np.inf)
    np.maximum.at(positive, groups, y)
    np.maximum.at(highest, groups, s)
    order = np.argsort(-highest, kind="stable")
    hits = np.cumsum(positive[order])
    rows = []
    for budget in budgets:
        if budget < 1:
            raise ValueError("Review budgets must be positive.")
        k = min(budget, len(positive))
        caught = int(hits[k - 1])
        rows.append(
            {
                "budget": budget,
                "sellers_reviewed": k,
                "positive_sellers_caught": caught,
                "precision_at_k": caught / k,
                "recall_at_k": caught / int(positive.sum()),
            }
        )
    return rows


def ranking_metrics(y_true, scores) -> dict[str, float]:
    y, s = _validate(y_true, scores)
    return {
        "average_precision": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
        "prevalence": float(y.mean()),
    }
