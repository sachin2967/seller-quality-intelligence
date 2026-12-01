"""Compare fixed-size seller review policies on maturity-purged monthly windows."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_rolling import rolling_cohorts, rolling_cutoffs
from scripts.evaluate_temporal import OUTCOME_GRACE_DAYS, PURCHASE_WINDOW_DAYS
from scripts.train_v2 import BASELINE, DEFAULT, SEED, TARGET, fit, raw_scores
from src.data.loader import DataLoader, RawDataConfig
from src.evaluation.temporal import build_temporal_snapshots
from src.modeling.evaluation import review_budget_metrics

BUDGETS = (50, 100, 200)
LOGISTIC = "v1_logistic"
LIGHTGBM = "default_lightgbm"
LATE_RATE = "historical_late_rate"


def eligibility_counts(items, cutoff, test):
    """Partition joined future-purchase sellers by the existing snapshot coverage."""
    purchase_end = cutoff + pd.Timedelta(days=PURCHASE_WINDOW_DAYS)
    observation_end = purchase_end + pd.Timedelta(days=OUTCOME_GRACE_DAYS)
    future = items[
        (items.order_purchase_timestamp >= cutoff)
        & (items.order_purchase_timestamp < purchase_end)
    ]
    purchase_sellers = set(future.seller_id)
    observed_sellers = set(
        future.loc[future.order_delivered_customer_date <= observation_end, "seller_id"]
    )
    evaluated = set(test.seller_id)
    if not evaluated.issubset(observed_sellers) or len(evaluated) != len(test):
        raise ValueError(
            "Snapshots must contain one row per observed seller at each cutoff."
        )
    return {
        "joined_future_purchase_sellers": len(purchase_sellers),
        "without_observed_delivery_by_grace_end": len(
            purchase_sellers - observed_sellers
        ),
        "observed_delivery_but_no_eligible_snapshot": len(observed_sellers - evaluated),
        "evaluated_sellers": len(evaluated),
    }


def summarize(windows):
    summary = {}
    for index, budget in enumerate(BUDGETS):
        rows = {
            name: [window["policies"][name][index] for window in windows]
            for name in (LOGISTIC, LIGHTGBM, LATE_RATE)
        }
        baseline = [row["positive_sellers_caught"] for row in rows[LOGISTIC]]
        summary[str(budget)] = {
            name: {
                "mean_precision": mean(row["precision_at_k"] for row in results),
                "mean_recall": mean(row["recall_at_k"] for row in results),
                "more_positives_than_v1_months": sum(
                    row["positive_sellers_caught"] > v1
                    for row, v1 in zip(results, baseline, strict=True)
                ),
                "tied_v1_months": sum(
                    row["positive_sellers_caught"] == v1
                    for row, v1 in zip(results, baseline, strict=True)
                ),
                "fewer_positives_than_v1_months": sum(
                    row["positive_sellers_caught"] < v1
                    for row, v1 in zip(results, baseline, strict=True)
                ),
            }
            for name, results in rows.items()
        }
    return summary


def evaluate_capacity(items):
    cutoffs = rolling_cutoffs()
    snapshots = build_temporal_snapshots(items, cutoffs)
    windows, skipped = [], []
    for cutoff, train, test, eligible in rolling_cohorts(snapshots, cutoffs):
        date = str(cutoff.date())
        if not eligible or test[TARGET].nunique() < 2:
            skipped.append(
                {"cutoff": date, "train_rows": len(train), "test_rows": len(test)}
            )
            continue
        scores = {
            LOGISTIC: raw_scores(fit(BASELINE, {}, SEED, train), test),
            LIGHTGBM: raw_scores(fit(DEFAULT, {}, SEED, train), test),
            LATE_RATE: test.late_rate_lookback,
        }
        windows.append(
            {
                "cutoff": date,
                "train_rows": len(train),
                "latest_training_label_date": str(
                    train.outcome_observation_end.max().date()
                ),
                "eligibility": eligibility_counts(items, cutoff, test),
                "positive_sellers": int(test[TARGET].sum()),
                "policies": {
                    name: review_budget_metrics(
                        test[TARGET], values, test.seller_id, BUDGETS
                    )
                    for name, values in scores.items()
                },
            }
        )
    if not windows:
        raise ValueError(
            "No monthly cutoffs have mature training labels and both test classes."
        )
    return {
        "scope": "exploratory retrospective Olist study; reused windows and repeated sellers",
        "protocol": "Fixed model configurations, refitted with mature training labels before each cutoff; no tuning or threshold fitting; deterministic seller-ID tie order.",
        "seed": SEED,
        "fixed_review_budgets": BUDGETS,
        "windows": windows,
        "skipped_windows": skipped,
        "equal_weight_monthly_summary": summarize(windows),
        "limitations": [
            "Equal weight per window is descriptive. Windows overlap, sellers repeat, and these are not independent replications.",
            "The joined source includes only order statuses retained by the existing loader. Sellers without a delivery by grace end have no observed outcome in this evaluation.",
            "At a budget above the number of eligible sellers, the policy reviews the full eligible window.",
            "This study does not validate prospective ranking, estimate causal intervention effects or savings, or promote a serving model.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw/official_v2")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports/rolling_review_capacity.json"
    )
    args = parser.parse_args()
    config = RawDataConfig.from_directory(args.raw_dir)
    items = DataLoader(config).build_joined_item_level_dataset()
    report = evaluate_capacity(items)
    report["raw_sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in vars(config).values()
    }
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
