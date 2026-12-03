"""Compare fixed-size seller review policies on maturity-purged monthly windows."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_rolling import rolling_cohorts, rolling_cutoffs
from scripts.evaluate_temporal import OUTCOME_GRACE_DAYS, PURCHASE_WINDOW_DAYS
from scripts.train_v2 import BASELINE, DEFAULT, SEED, TARGET, fit, raw_scores
from src.data.loader import DataLoader, RawDataConfig
from src.evaluation.temporal import build_temporal_snapshots
from src.modeling.capacity import (
    Window,
    apply_threshold,
    budget_thresholds,
    review_order,
    seller_bootstrap,
)
from src.modeling.evaluation import review_budget_metrics

BUDGETS = (50, 100, 200)
LOGISTIC = "v1_logistic"
LIGHTGBM = "default_lightgbm"
LATE_RATE = "historical_late_rate"
POLICIES = (LOGISTIC, LIGHTGBM, LATE_RATE)
# Fixed benchmark holdout (scripts/evaluate_temporal.py): the 2018-03-27 cutoff.
HOLDOUT_CUTOFF = pd.Timestamp("2018-03-27")
# Budget thresholds are set on windows up to this cutoff and frozen afterwards.
LAST_VALIDATION_CUTOFF = pd.Timestamp("2017-10-01")
BOOTSTRAP_REPLICATES = 1000


def split_windows(cutoffs):
    """Label each cutoff as validation or test and check the holdout is untouched.

    Validation windows must finish observing outcomes before the March holdout
    cutoff, so nothing chosen on them can depend on the holdout period.
    """
    split = {}
    for cutoff in map(pd.Timestamp, cutoffs):
        observation_end = cutoff + pd.Timedelta(
            days=PURCHASE_WINDOW_DAYS + OUTCOME_GRACE_DAYS
        )
        if cutoff <= LAST_VALIDATION_CUTOFF:
            if observation_end > HOLDOUT_CUTOFF:
                raise ValueError(
                    f"Validation window {cutoff.date()} reaches the holdout."
                )
            split[cutoff] = "validation"
        else:
            split[cutoff] = "test"
    return split


def overlaps_holdout(cutoff):
    """Whether this window's purchase period overlaps the holdout's purchase period."""
    cutoff = pd.Timestamp(cutoff)
    window = pd.Timedelta(days=PURCHASE_WINDOW_DAYS)
    return bool(cutoff < HOLDOUT_CUTOFF + window and cutoff + window > HOLDOUT_CUTOFF)


def eligibility_counts(items, cutoff, test, all_purchases=None):
    """Partition joined future-purchase sellers by the existing snapshot coverage.

    ``all_purchases`` (items joined to orders of every status) additionally counts
    sellers whose only purchases in the window were removed by the loader's
    order-status filter. Those sellers never reach the joined table.
    """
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
    counts = {
        "joined_future_purchase_sellers": len(purchase_sellers),
        "without_observed_delivery_by_grace_end": len(
            purchase_sellers - observed_sellers
        ),
        "observed_delivery_but_no_eligible_snapshot": len(observed_sellers - evaluated),
        "evaluated_sellers": len(evaluated),
    }
    if all_purchases is not None:
        window = all_purchases[
            (all_purchases.order_purchase_timestamp >= cutoff)
            & (all_purchases.order_purchase_timestamp < purchase_end)
        ]
        every = set(window.seller_id)
        if not purchase_sellers.issubset(every):
            raise ValueError("The joined table has sellers missing from all purchases.")
        counts["future_purchase_sellers_all_order_statuses"] = len(every)
        counts["only_orders_removed_by_status_filter"] = len(every - purchase_sellers)
    return counts


def summarize(windows):
    summary = {}
    for index, budget in enumerate(BUDGETS):
        rows = {
            name: [window["policies"][name][index] for window in windows]
            for name in POLICIES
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


def _spread(values):
    return {"min": min(values), "median": float(np.median(values)), "max": max(values)}


def uncertainty_summary(windows, clustered, naive):
    """Equal-weight means with seller-bootstrap intervals and per-window spread."""
    summary = {
        "method": "Percentile bootstrap that resamples sellers. Each replicate's seller draw is shared by every window, so a seller repeated across months keeps one multiplicity. Intervals are for the equal-weight monthly mean.",
        "resampling": clustered["resampling"],
        "naive_comparison": "Independent seller draws per window. This treats repeated sellers as new evidence, and is shown only to compare interval widths.",
        "by_budget": {},
    }
    for index, budget in enumerate(BUDGETS):
        key = str(budget)
        entry = {}
        for name in POLICIES:
            rows = [window["policies"][name][index] for window in windows]
            entry[name] = {
                "mean_precision": mean(r["precision_at_k"] for r in rows),
                "mean_recall": mean(r["recall_at_k"] for r in rows),
                **clustered["equal_weight_mean"][key][name],
                "naive_mean_precision_95": naive["equal_weight_mean"][key][name][
                    "mean_precision_95"
                ],
                "per_window_precision": _spread([r["precision_at_k"] for r in rows]),
                "per_window_recall": _spread([r["recall_at_k"] for r in rows]),
            }
        summary["by_budget"][key] = entry
    return summary


def frozen_threshold_policy(windows, seller_windows):
    """Set a score cutoff per budget on validation windows; apply it unchanged later."""
    pairs = list(zip(seller_windows, windows, strict=True))
    validation = [w for w, row in pairs if row["split"] == "validation"]
    test = [(w, row) for w, row in pairs if row["split"] == "test"]
    result = {
        "rule": "For each policy and budget k, the cutoff is the median over validation windows of the k-th highest seller score. It uses scores only, never labels, and is applied unchanged to every test window.",
        "thresholds": {},
        "test_windows": {},
    }
    for name in POLICIES:
        thresholds = budget_thresholds(validation, name, BUDGETS)
        result["thresholds"][name] = {str(k): v for k, v in thresholds.items()}
        result["test_windows"][name] = {}
        for index, budget in enumerate(BUDGETS):
            per_window = [
                {
                    "cutoff": row["cutoff"],
                    **apply_threshold(w, name, thresholds[budget]),
                }
                for w, row in test
            ]
            top_k = [row["policies"][name][index] for _, row in test]
            reviews = [r["reviews"] for r in per_window]
            precisions = [
                r["precision"] for r in per_window if r["precision"] is not None
            ]
            result["test_windows"][name][str(budget)] = {
                "per_window": per_window,
                "mean_reviews": mean(reviews),
                "min_reviews": min(reviews),
                "max_reviews": max(reviews),
                "windows_over_budget": sum(r > budget for r in reviews),
                "mean_precision": mean(precisions) if precisions else None,
                "mean_recall": mean(r["recall"] for r in per_window),
                "top_k_mean_precision_same_windows": mean(
                    r["precision_at_k"] for r in top_k
                ),
                "top_k_mean_recall_same_windows": mean(r["recall_at_k"] for r in top_k),
            }
    return result


def evaluate_capacity(
    items, all_purchases=None, replicates=BOOTSTRAP_REPLICATES, *, demo_queues=None
):
    cutoffs = rolling_cutoffs()
    split = split_windows(cutoffs)
    snapshots = build_temporal_snapshots(items, cutoffs)
    windows, skipped, seller_windows = [], [], []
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
        seller_windows.append(
            Window(
                sellers=test.seller_id.to_numpy(),
                labels=test[TARGET].to_numpy().astype(int),
                scores={k: np.asarray(v, dtype=float) for k, v in scores.items()},
            )
        )
        if demo_queues is not None:
            order = review_order(test.seller_id.to_numpy(), scores[LOGISTIC])
            demo_queues.extend(
                {
                    "cutoff": date,
                    "seller_id": test.seller_id.iloc[i],
                    "score": scores[LOGISTIC][i],
                }
                for i in order
            )
        windows.append(
            {
                "cutoff": date,
                "split": split[cutoff],
                "purchase_window_overlaps_march_holdout": overlaps_holdout(cutoff),
                "train_rows": len(train),
                "latest_training_label_date": str(
                    train.outcome_observation_end.max().date()
                ),
                "eligibility": eligibility_counts(items, cutoff, test, all_purchases),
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
    clustered = seller_bootstrap(
        seller_windows,
        POLICIES,
        BUDGETS,
        replicates=replicates,
        seed=SEED,
        reference=LOGISTIC,
    )
    naive = seller_bootstrap(
        seller_windows,
        POLICIES,
        BUDGETS,
        replicates=replicates,
        seed=SEED,
        shared_across_windows=False,
    )
    for window, intervals in zip(windows, clustered["per_window"], strict=True):
        window["intervals_95"] = intervals
    return {
        "scope": "exploratory retrospective Olist study; reused windows and repeated sellers",
        "protocol": "Fixed model configurations, refitted with mature training labels before each cutoff. No tuning. The main policy reviews the top k sellers at each cutoff, with deterministic seller-ID tie order. Frozen budget thresholds are set on validation windows only.",
        "seed": SEED,
        "fixed_review_budgets": BUDGETS,
        "windows": windows,
        "skipped_windows": skipped,
        "equal_weight_monthly_summary": summarize(windows),
        "window_split": {
            "rule": "Validation windows have cutoffs up to 2017-10-01 and observe all outcomes before the 2018-03-27 holdout cutoff. Later windows are test windows.",
            "validation_cutoffs": [
                w["cutoff"] for w in windows if w["split"] == "validation"
            ],
            "test_cutoffs": [w["cutoff"] for w in windows if w["split"] == "test"],
        },
        "uncertainty": uncertainty_summary(windows, clustered, naive),
        "frozen_budget_thresholds": frozen_threshold_policy(windows, seller_windows),
        "limitations": [
            "Equal weight per window is descriptive. Windows overlap, sellers repeat, and these are not independent replications.",
            "The joined source includes only order statuses retained by the existing loader. Sellers without a delivery by grace end have no observed outcome in this evaluation.",
            "At a budget above the number of eligible sellers, the policy reviews the full eligible window.",
            "This study does not validate prospective ranking, estimate causal intervention effects or savings, or promote a serving model.",
            "The loader keeps delivered, shipped and canceled orders by their end-of-extract status. Sellers whose only window purchases had another status are counted separately and never evaluated.",
            "Test windows from 2018-01-01 onward overlap the March holdout purchase period, which earlier reports had already inspected. The model configurations are fixed and were not tuned on these windows.",
            "Seller-bootstrap intervals are conditional on these historical windows. They do not cover new periods, marketplace drift or censored outcomes.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw/official_v2")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports/rolling_review_capacity.json"
    )
    parser.add_argument("--replicates", type=int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument(
        "--demo-queues", type=Path, help="Export label-free dashboard queues."
    )
    args = parser.parse_args()
    config = RawDataConfig.from_directory(args.raw_dir)
    loader = DataLoader(config)
    items = loader.build_joined_item_level_dataset()
    orders, order_items, _, _ = loader.load_raw()
    all_purchases = order_items.merge(orders, on="order_id")[
        ["seller_id", "order_purchase_timestamp", "order_status"]
    ]
    demo_queues = [] if args.demo_queues else None
    report = evaluate_capacity(
        items, all_purchases, args.replicates, demo_queues=demo_queues
    )
    if args.demo_queues:
        args.demo_queues.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(demo_queues).to_csv(args.demo_queues, index=False)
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
