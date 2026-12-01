"""Exact additive explanations and reason codes for the supported model families.

* LightGBM: TreeSHAP contributions from ``pred_contrib=True`` (no extra dependency).
* StandardScaler + LogisticRegression: coefficient x standardized value.

Both are expressed in log-odds space, and for every row
``contributions.sum() + base_value == model logit``."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def contributions(model, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (per-feature log-odds contributions, base value per row)."""
    if isinstance(model, LGBMClassifier):
        raw = np.asarray(model.predict(features, pred_contrib=True), dtype=float)
        return raw[:, :-1], raw[:, -1]
    if (
        isinstance(model, Pipeline)
        and len(model.steps) in (2, 3)
        and isinstance(model.steps[-2][1], StandardScaler)
        and isinstance(model.steps[-1][1], LogisticRegression)
        and (
            len(model.steps) == 2
            or (len(model.steps) == 3 and isinstance(model.steps[0][1], SimpleImputer))
        )
    ):
        linear = model.steps[-1][1]
        standardized = model[:-1].transform(features)
        contrib = standardized * linear.coef_[0]
        return contrib, np.full(len(features), float(linear.intercept_[0]))
    raise TypeError(f"No exact explainer for {type(model).__name__}.")


def model_logit(model, features: pd.DataFrame) -> np.ndarray:
    """Model log-odds, used to verify additivity of explanations."""
    if isinstance(model, LGBMClassifier):
        return np.asarray(model.predict(features, raw_score=True), dtype=float)
    return np.asarray(model.decision_function(features), dtype=float)


def reason_codes(
    feature_names: list[str],
    feature_values: np.ndarray,
    row_contributions: np.ndarray,
    top_k: int = 3,
) -> list[dict]:
    """Top features pushing this seller toward the adverse outcome (positive contributions)."""
    if not np.isfinite(row_contributions).all():
        raise ValueError("Nonfinite model contributions.")
    order = np.argsort(-row_contributions, kind="stable")
    codes = []
    for idx in order[:top_k]:
        if row_contributions[idx] <= 0:
            break
        codes.append(
            {
                "feature": feature_names[idx],
                "feature_label": feature_label(feature_names[idx]),
                "value": float(feature_values[idx])
                if np.isfinite(feature_values[idx])
                else None,
                "log_odds_contribution": round(float(row_contributions[idx]), 4),
            }
        )
    return codes


def global_importance(
    model, features: pd.DataFrame, feature_names: list[str]
) -> list[dict]:
    """Mean absolute contribution per feature, sorted descending."""
    contrib, _ = contributions(model, features)
    mean_abs = np.abs(contrib).mean(axis=0)
    order = np.argsort(-mean_abs)
    return [
        {"feature": feature_names[i], "mean_abs_log_odds": float(mean_abs[i])}
        for i in order
    ]


FEATURE_LABELS = {
    "orders_lookback": "Historical order count",
    "items_lookback": "Historical item count",
    "gmv_lookback": "Historical gross merchandise value",
    "avg_price_lookback": "Average item price",
    "late_rate_lookback": "Share of late deliveries",
    "mean_review_lookback": "Average review score",
    "transit_days_lookback": "Average transit days",
    "tenure_days_lookback": "Seller tenure in days",
    "total_gmv": "Total gross merchandise value",
    "avg_delivery_delay": "Average delivery delay",
    "avg_carrier_handoff": "Average carrier handoff delay",
}


def feature_label(name: str) -> str:
    return FEATURE_LABELS.get(name, name.replace("_", " ").capitalize())


def explain_row(model, row: pd.DataFrame) -> list[dict]:
    values, _ = contributions(model, row)
    return reason_codes(row.columns.tolist(), row.iloc[0].to_numpy(), values[0])
