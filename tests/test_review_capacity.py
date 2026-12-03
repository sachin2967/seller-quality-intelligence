"""Review-capacity eligibility and aggregation checks."""

import numpy as np
import pandas as pd
import pytest

import scripts.evaluate_review_capacity as capacity
from scripts.evaluate_review_capacity import (
    BUDGETS,
    LATE_RATE,
    LIGHTGBM,
    LOGISTIC,
    eligibility_counts,
    summarize,
)
from scripts.evaluate_rolling import rolling_cutoffs
from src.modeling.capacity import (
    Window,
    apply_threshold,
    budget_thresholds,
    ranked,
    seller_bootstrap,
    weighted_top_k,
)
from src.modeling.evaluation import review_budget_metrics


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


# --- Window split, exclusion accounting, budget thresholds and seller bootstrap ---


def test_status_filtered_sellers_are_counted_not_silently_dropped():
    # The loader keeps delivered/shipped/canceled orders only. A seller whose only
    # window purchase is "unavailable" never reaches the joined table and was
    # missing from every exclusion count.
    cutoff = pd.Timestamp("2018-01-01")
    joined = pd.DataFrame(
        {
            "seller_id": ["eligible"],
            "order_purchase_timestamp": [cutoff],
            "order_delivered_customer_date": [cutoff + pd.Timedelta(days=3)],
        }
    )
    all_purchases = pd.DataFrame(
        {
            "seller_id": ["eligible", "unavailable_only", "earlier"],
            "order_purchase_timestamp": [cutoff, cutoff, cutoff - pd.Timedelta(days=1)],
            "order_status": ["delivered", "unavailable", "unavailable"],
        }
    )
    test = pd.DataFrame({"seller_id": ["eligible"]})
    counts = eligibility_counts(joined, cutoff, test, all_purchases)
    assert counts["future_purchase_sellers_all_order_statuses"] == 2
    assert counts["only_orders_removed_by_status_filter"] == 1
    assert counts["future_purchase_sellers_all_order_statuses"] == (
        counts["only_orders_removed_by_status_filter"]
        + counts["without_observed_delivery_by_grace_end"]
        + counts["observed_delivery_but_no_eligible_snapshot"]
        + counts["evaluated_sellers"]
    )
    assert "only_orders_removed_by_status_filter" not in eligibility_counts(
        joined, cutoff, test
    )


def test_validation_windows_close_before_the_march_holdout():
    split = capacity.split_windows(rolling_cutoffs())
    validation = [c for c, role in split.items() if role == "validation"]
    assert max(validation) == pd.Timestamp("2017-10-01")
    for cutoff in validation:
        assert cutoff + pd.Timedelta(days=120) <= capacity.HOLDOUT_CUTOFF
    assert all(split[c] == "test" for c in split if c > max(validation))


def test_split_refuses_validation_that_reaches_the_holdout(monkeypatch):
    monkeypatch.setattr(capacity, "LAST_VALIDATION_CUTOFF", pd.Timestamp("2018-01-01"))
    with pytest.raises(ValueError, match="reaches the holdout"):
        capacity.split_windows(rolling_cutoffs())


@pytest.mark.parametrize(
    ("cutoff", "expected"),
    [("2017-12-27", False), ("2017-12-28", True), ("2018-06-24", True), ("2018-06-25", False)],
)
def test_holdout_purchase_overlap_boundaries(cutoff, expected):
    assert capacity.overlaps_holdout(cutoff) is expected


def _window(sellers, labels, score):
    return Window(
        sellers=np.asarray(sellers),
        labels=np.asarray(labels),
        scores={"m": np.asarray(score, dtype=float)},
    )


def test_unit_weights_reproduce_review_budget_metrics_including_ties():
    rng = np.random.default_rng(0)
    sellers = np.array([f"s{i:03d}" for i in rng.permutation(120)])
    labels = rng.integers(0, 2, size=120)
    score = rng.integers(0, 6, size=120).astype(float)  # Many ties.
    window = _window(sellers, labels, score)
    _, ranked_labels = ranked(window, "m")
    got = weighted_top_k(ranked_labels, np.ones(120), (1, 25, 50, 500))
    expected = review_budget_metrics(labels, score, sellers, (1, 25, 50, 500))
    for (precision, recall), row in zip(got, expected, strict=True):
        assert precision == pytest.approx(row["precision_at_k"])
        assert recall == pytest.approx(row["recall_at_k"])


def test_weighted_top_k_splits_a_repeated_seller_at_the_budget_edge():
    # Ranked rows: positive x3 copies, negative x2, positive x1.
    (p2, r2), (p4, r4) = weighted_top_k([1, 0, 1], [3, 2, 1], (2, 4))
    assert (p2, r2) == (1.0, 0.5)
    assert p4 == 0.75 and r4 == 0.75


def test_budget_thresholds_use_scores_only_and_take_the_median_kth_score():
    a = _window(["a", "b", "c", "d"], [1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1])
    b = _window(["a", "b", "c"], [0, 0, 0], [0.6, 0.5, 0.4])
    c = _window(["x", "y"], [1, 1], [0.95, 0.3])
    thresholds = budget_thresholds([a, b, c], "m", (2, 5))
    assert thresholds[2] == pytest.approx(0.5)  # median of 0.8, 0.5, 0.3
    assert thresholds[5] == pytest.approx(0.3)  # fewer sellers: lowest score
    flipped = _window(["a", "b", "c", "d"], [0, 1, 0, 1], [0.9, 0.8, 0.7, 0.1])
    assert budget_thresholds([flipped, b, c], "m", (2, 5)) == thresholds
    assert apply_threshold(a, "m", thresholds[2]) == {
        "reviews": 3,
        "positive_sellers_caught": 2,
        "precision": 2 / 3,
        "recall": 1.0,
    }


def test_shared_seller_draws_widen_intervals_for_repeated_sellers():
    # The same 40 sellers appear in 8 windows with identical outcomes, so the
    # windows carry no independent evidence; shared draws must reflect that.
    rng = np.random.default_rng(1)
    sellers = [f"s{i}" for i in range(40)]
    labels = rng.integers(0, 2, size=40)
    score = labels + rng.normal(scale=1.0, size=40)
    windows = [_window(sellers, labels, score) for _ in range(8)]
    kwargs = {"replicates": 400, "seed": 7}
    shared = seller_bootstrap(windows, ["m"], (10,), **kwargs)
    naive = seller_bootstrap(windows, ["m"], (10,), shared_across_windows=False, **kwargs)

    def width(result):
        return np.diff(result["equal_weight_mean"]["10"]["m"]["mean_precision_95"])[0]

    assert width(shared) > 1.8 * width(naive)
    assert shared == seller_bootstrap(windows, ["m"], (10,), **kwargs)
    assert shared["resampling"]["sellers_in_more_than_one_window"] == 40


def test_paired_difference_favours_the_better_reference_policy():
    rng = np.random.default_rng(3)
    labels = rng.integers(0, 2, size=200)
    good = labels + rng.normal(scale=0.3, size=200)
    window = Window(
        sellers=np.array([f"s{i}" for i in range(200)]),
        labels=labels,
        scores={"good": good, "noise": rng.normal(size=200)},
    )
    result = seller_bootstrap(
        [window], ["good", "noise"], (40,), replicates=200, reference="good"
    )
    entry = result["equal_weight_mean"]["40"]["noise"]
    assert entry["good_minus_policy_mean_precision_95"][0] > 0
    assert entry["share_of_replicates_good_higher"] == 1.0


def test_window_rejects_duplicate_sellers():
    with pytest.raises(ValueError, match="one labelled row per unique seller"):
        _window(["a", "a"], [0, 1], [0.1, 0.2])


def test_precision_chart_renders_from_report_fields(tmp_path):
    from scripts.plot_review_capacity import plot

    names = (LOGISTIC, LIGHTGBM, LATE_RATE)
    row = [{"precision_at_k": 0.9} for _ in BUDGETS]
    report = {
        "fixed_review_budgets": list(BUDGETS),
        "windows": [{"policies": {n: row for n in names}}] * 2,
        "uncertainty": {
            "by_budget": {
                str(b): {
                    n: {"mean_precision": 0.9, "mean_precision_95": [0.85, 0.95]}
                    for n in names
                }
                for b in BUDGETS
            }
        },
    }
    output = tmp_path / "chart.png"
    plot(report, output)
    assert output.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
