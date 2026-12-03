"""Monthly review-budget policies, frozen budget thresholds and seller bootstrap.

Each window holds one row per eligible seller at a cutoff. Sellers recur across
windows, so uncertainty for a cross-window average must resample sellers once
per replicate and reuse that draw in every window. Independent draws per window
treat repeated sellers as new evidence and give intervals that are too narrow.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Window:
    """Seller-level labels and policy scores at one cutoff (one row per seller)."""

    sellers: np.ndarray
    labels: np.ndarray
    scores: dict[str, np.ndarray]

    def __post_init__(self):
        n = len(self.sellers)
        if len(np.unique(self.sellers)) != n or len(self.labels) != n:
            raise ValueError("Expected one labelled row per unique seller.")
        if not np.isin(self.labels, [0, 1]).all():
            raise ValueError("Labels must be binary.")
        for values in self.scores.values():
            if len(values) != n or not np.isfinite(values).all():
                raise ValueError("Scores must be finite and aligned with sellers.")


def review_order(sellers: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Rank by descending score with seller ID as the tie-break."""
    by_id = np.argsort(sellers, kind="stable")
    return by_id[np.argsort(-scores[by_id], kind="stable")]


def ranked(window: Window, policy: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the review ordering and aligned retrospective labels."""
    order = review_order(window.sellers, window.scores[policy])
    return order, window.labels[order]


def weighted_top_k(labels_ranked, weights_ranked, budgets) -> list[tuple]:
    """Precision and recall of top-k when each ranked row has a multiplicity."""
    weights = np.asarray(weights_ranked, dtype=float)
    labels = np.asarray(labels_ranked, dtype=float)
    before = np.cumsum(weights) - weights
    total, positives = weights.sum(), (weights * labels).sum()
    rows = []
    for budget in budgets:
        k = min(float(budget), total)
        if k <= 0:
            rows.append((np.nan, np.nan))
            continue
        take = np.clip(k - before, 0, weights)
        caught = (take * labels).sum()
        rows.append((caught / k, caught / positives if positives else np.nan))
    return rows


def budget_thresholds(windows: list[Window], policy: str, budgets) -> dict[int, float]:
    """Score cutoff per budget: median over windows of the k-th highest score.

    Uses scores only, no labels. With fewer than k sellers, the lowest score is
    used so the whole window would be reviewed.
    """
    if not windows:
        raise ValueError("Budget thresholds need at least one validation window.")
    thresholds = {}
    for budget in budgets:
        kth = [
            np.sort(w.scores[policy])[::-1][min(budget, len(w.sellers)) - 1]
            for w in windows
        ]
        thresholds[int(budget)] = float(np.median(kth))
    return thresholds


def apply_threshold(window: Window, policy: str, threshold: float) -> dict:
    """Review every seller whose score reaches the frozen threshold."""
    flagged = window.scores[policy] >= threshold
    reviews = int(flagged.sum())
    caught = int(window.labels[flagged].sum())
    positives = int(window.labels.sum())
    return {
        "reviews": reviews,
        "positive_sellers_caught": caught,
        "precision": caught / reviews if reviews else None,
        "recall": caught / positives if positives else None,
    }


def _interval(values) -> list[float] | None:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return None
    return [float(v) for v in np.quantile(values, [0.025, 0.975])]


def seller_bootstrap(
    windows: list[Window],
    policies,
    budgets,
    *,
    replicates: int = 1000,
    seed: int = 42,
    shared_across_windows: bool = True,
    reference: str | None = None,
) -> dict:
    """Percentile intervals for per-window and equal-weight mean top-k metrics.

    Each replicate draws sellers with replacement from the union of sellers
    across windows. When ``shared_across_windows`` is true, the draw is reused
    in every window, so a seller's multiplicity is shared wherever it appears.
    Within a single window this is ordinary seller resampling. When false, each
    window draws independently (the naive comparison).

    Paired differences use ``reference`` minus each other policy on the same draw.
    """
    if replicates < 2 or not windows:
        raise ValueError("Use at least two replicates and one window.")
    universe = np.unique(np.concatenate([w.sellers for w in windows]))
    prepared = []
    for w in windows:
        index = np.searchsorted(universe, w.sellers)
        ranks = {}
        for p in policies:
            order, labels = ranked(w, p)
            ranks[p] = (index[order], labels)
        prepared.append(ranks)
    rng = np.random.default_rng(seed)
    n_w, n_b = len(windows), len(budgets)
    precision = {p: np.empty((replicates, n_w, n_b)) for p in policies}
    recall = {p: np.empty((replicates, n_w, n_b)) for p in policies}
    for r in range(replicates):
        shared = np.bincount(
            rng.integers(len(universe), size=len(universe)), minlength=len(universe)
        )
        for j, ranks in enumerate(prepared):
            counts = shared
            if not shared_across_windows:
                counts = np.bincount(
                    rng.integers(len(universe), size=len(universe)),
                    minlength=len(universe),
                )
            for p, (index, labels) in ranks.items():
                rows = weighted_top_k(labels, counts[index], budgets)
                precision[p][r, j], recall[p][r, j] = zip(*rows, strict=True)

    out = {"per_window": [], "equal_weight_mean": {}}
    for j in range(n_w):
        out["per_window"].append(
            {
                p: [
                    {
                        "budget": int(b),
                        "precision_95": _interval(precision[p][:, j, i]),
                        "recall_95": _interval(recall[p][:, j, i]),
                    }
                    for i, b in enumerate(budgets)
                ]
                for p in policies
            }
        )
    for i, b in enumerate(budgets):
        entry = {}
        for p in policies:
            entry[p] = {
                "mean_precision_95": _interval(np.nanmean(precision[p][:, :, i], 1)),
                "mean_recall_95": _interval(np.nanmean(recall[p][:, :, i], 1)),
            }
        if reference is not None:
            ref = np.nanmean(precision[reference][:, :, i], 1)
            for p in policies:
                if p == reference:
                    continue
                diff = ref - np.nanmean(precision[p][:, :, i], 1)
                entry[p][f"{reference}_minus_policy_mean_precision_95"] = _interval(
                    diff
                )
                entry[p][f"share_of_replicates_{reference}_higher"] = float(
                    np.mean(diff > 0)
                )
        out["equal_weight_mean"][str(b)] = entry
    multi = np.bincount(
        np.searchsorted(universe, np.concatenate([w.sellers for w in windows]))
    )
    out["resampling"] = {
        "unit": "seller",
        "shared_across_windows": shared_across_windows,
        "replicates": replicates,
        "seed": seed,
        "unique_sellers": len(universe),
        "sellers_in_more_than_one_window": int((multi > 1).sum()),
        "mean_windows_per_seller": float(multi.mean()),
    }
    return out
