"""Review-capacity eligibility and aggregation checks."""

import pandas as pd

from scripts.evaluate_review_capacity import (
    BUDGETS,
    LATE_RATE,
    LIGHTGBM,
    LOGISTIC,
    eligibility_counts,
    summarize,
)


def test_coverage_separates_missing_outcomes_from_unavailable_snapshots():
    cutoff = pd.Timestamp("2018-01-01")
    items = pd.DataFrame(
        {
            "seller_id": [
                "eligible",
                "eligible",
                "no_history",
                "late",
                "missing",
                "outside",
            ],
            "order_purchase_timestamp": [cutoff] * 5 + [cutoff - pd.Timedelta(days=1)],
            "order_delivered_customer_date": [
                cutoff + pd.Timedelta(days=120),
                cutoff + pd.Timedelta(days=2),
                cutoff + pd.Timedelta(days=100),
                cutoff + pd.Timedelta(days=121),
                pd.NaT,
                cutoff + pd.Timedelta(days=12),
            ],
        }
    )
    counts = eligibility_counts(
        items, cutoff, pd.DataFrame({"seller_id": ["eligible"]})
    )
    assert counts == {
        "joined_future_purchase_sellers": 4,
        "without_observed_delivery_by_grace_end": 2,
        "observed_delivery_but_no_eligible_snapshot": 1,
        "evaluated_sellers": 1,
    }


def test_monthly_summary_counts_paired_budget_outcomes():
    def results(caught):
        return [
            {
                "positive_sellers_caught": caught,
                "precision_at_k": caught / budget,
                "recall_at_k": caught / 300,
            }
            for budget in BUDGETS
        ]

    summary = summarize(
        [
            {
                "policies": {
                    LOGISTIC: results(15),
                    LIGHTGBM: results(17),
                    LATE_RATE: results(12),
                }
            },
            {
                "policies": {
                    LOGISTIC: results(15),
                    LIGHTGBM: results(15),
                    LATE_RATE: results(19),
                }
            },
        ]
    )["50"]
    assert summary[LIGHTGBM]["more_positives_than_v1_months"] == 1
    assert summary[LIGHTGBM]["tied_v1_months"] == 1
    assert summary[LATE_RATE]["fewer_positives_than_v1_months"] == 1
    assert summary[LOGISTIC]["mean_precision"] == 0.3
