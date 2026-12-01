"""Contract tests for temporal model development, without Olist or saved artifacts."""

import hashlib
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from scripts.train_v2 import (
    BASELINE,
    DEFAULT,
    development_windows,
    model_for,
    select_threshold,
)
from src.evaluation.temporal import FEATURES
from src.evaluation.validation import matured_training_rows
from src.modeling.calibration import apply_platt, fit_platt
from src.modeling.evaluation import (
    bootstrap_ci,
    paired_bootstrap_difference,
    review_budget_metrics,
)
from src.modeling.explain import contributions, model_logit
from src.modeling.registry import ModelRegistry, promote_artifact, promotion_gate
from src.modeling.tracking import ExperimentTracker


@pytest.fixture
def synthetic():
    rng = np.random.default_rng(42)
    features = pd.DataFrame(rng.normal(size=(400, len(FEATURES))), columns=FEATURES)
    logit = features.iloc[:, 0] - features.iloc[:, 1] + rng.normal(size=len(features))
    return features, (logit > 0).to_numpy().astype(int)


def test_stratified_and_paired_bootstraps_are_reproducible(synthetic):
    x, y = synthetic
    scores = x.iloc[:, 0] - x.iloc[:, 1]
    interval = bootstrap_ci(y, scores, n_resamples=200)
    assert interval == bootstrap_ci(y, scores, n_resamples=200)
    assert interval["estimate"] == pytest.approx(average_precision_score(y, scores))
    assert interval["lower"] < interval["estimate"] < interval["upper"]
    comparison = paired_bootstrap_difference(y, scores, -scores, n_resamples=200)
    assert comparison["probability_challenger_better"] == 1
    assert comparison["lower_95"] > 0


def test_review_budget_counts_unique_sellers():
    rows = review_budget_metrics(
        [0, 1, 0, 1], [0.9, 0.1, 0.8, 0.7], ["a", "a", "b", "c"], budgets=(1, 2, 50)
    )
    assert rows[0]["precision_at_k"] == 1
    assert rows[0]["recall_at_k"] == 0.5
    assert rows[1]["precision_at_k"] == 0.5
    assert rows[2]["sellers_reviewed"] == 3


def test_platt_calibration_improves_brier_and_respects_order():
    raw = np.repeat([0.1, 0.9], 10)
    y = np.array([1, 1] + [0] * 8 + [0, 0] + [1] * 8)
    calibrated = apply_platt(raw, fit_platt(raw, y))
    assert np.all(np.diff(calibrated) >= 0)
    assert np.mean((calibrated - y) ** 2) < np.mean((raw - y) ** 2)
    reverse = np.array([1, 1] + [0] * 18)
    np.testing.assert_allclose(
        apply_platt(raw, fit_platt(raw, reverse)), reverse.mean()
    )


@pytest.mark.parametrize("family", [BASELINE, DEFAULT])
def test_exact_contributions_sum_to_model_logit(synthetic, family):
    x, y = synthetic
    x.iloc[0, 0] = (
        np.nan
    )  # Exercise the benchmark logistic imputer as well as tree missing-value routing.
    model = model_for(family, {}, 42).fit(x, y)
    test = x.iloc[:32]
    values, base = contributions(model, test)
    assert values.shape == test.shape
    np.testing.assert_allclose(
        values.sum(axis=1) + base, model_logit(model, test), atol=1e-9
    )


def test_gate_requires_validation_evidence_and_latency(synthetic):
    x, y = synthetic
    scores = x.iloc[:, 0] - x.iloc[:, 1]

    def decision(challenger, champion, latency):
        return promotion_gate(
            y, challenger, champion, challenger_latency_p95_ms=latency, n_resamples=50
        )

    assert decision(scores, -scores, 10.0)["promote"]
    assert not decision(scores, scores, 1.0)["promote"]
    slow = decision(scores, -scores, 10.01)
    assert not slow["promote"] and not slow["checks"]["latency_within_budget"]


def test_registry_checks_paths_gate_hash_and_champion(tmp_path):
    registry = ModelRegistry(tmp_path / "experiments/registry.json")
    serving = tmp_path / "models/serving.joblib"
    serving.parent.mkdir()
    serving.write_bytes(b"original")
    candidate = tmp_path / "candidate.joblib"
    candidate.write_bytes(b"candidate")
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="relative"):
        registry.register({"artifact_path": str(candidate)})

    incumbent = registry.register({})
    registry.promote(incumbent, {})
    common = {"artifact_path": "candidate.joblib", "artifact_sha256": digest}
    rejected = registry.register(common | {"validation_gate": {"promote": False}})
    with pytest.raises(PermissionError):
        promote_artifact(registry, rejected, candidate, serving)
    approved = {
        "validation_gate": {"promote": True, "checks": {}},
        "compared_champion_version": incumbent,
    }
    stale = registry.register(common | approved | {"compared_champion_version": 99})
    with pytest.raises(PermissionError, match="different champion"):
        promote_artifact(registry, stale, candidate, serving)
    wrong = registry.register(common | approved | {"artifact_sha256": "invalid"})
    with pytest.raises(ValueError, match="SHA-256"):
        promote_artifact(registry, wrong, candidate, serving)
    assert serving.read_bytes() == b"original"

    winner = registry.register(common | approved)
    archived = promote_artifact(registry, winner, candidate, serving)
    assert archived.read_bytes() == b"original"
    assert registry.get(incumbent)["stage"] == "archived"
    assert registry.champion()["version"] == winner
    assert serving.read_bytes() == b"candidate"


def test_tracker_appends_successful_and_failed_runs(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    tracker = ExperimentTracker(tmp_path, "test-model")
    with tracker.start_run("good") as run:
        run.log_params({"seed": 42})
        run.log_metrics({"ap": np.float64(0.5)})
        run.set_tags({"selected": True})
    with pytest.raises(RuntimeError), tracker.start_run("bad"):
        raise RuntimeError("test failure")
    records = tracker.runs()
    assert [run["status"] for run in records] == ["FINISHED", "FAILED"]
    assert records[0]["metrics"] == {"ap": 0.5}
    assert tracker.log_path == tmp_path / "test-model/runs.jsonl"


def test_development_windows_have_mature_and_seller_disjoint_evaluation():
    cutoffs = pd.date_range("2017-01-01", periods=4, freq="90D")
    train = pd.DataFrame(
        [
            {
                "seller_id": f"seller-{seller}",
                "cutoff": cutoff,
                "outcome_observation_end": cutoff + pd.Timedelta(days=120),
                "future_at_risk": seller % 2,
            }
            for cutoff in cutoffs
            for seller in range(200)
        ]
    )
    windows = development_windows(train)
    all_cohorts = []
    for (earlier, cohorts), cutoff in zip(windows, cutoffs[-2:], strict=True):
        assert (earlier.outcome_observation_end <= cutoff).all()
        assert (earlier.cutoff < cutoff).all()
        for rows in cohorts.values():
            assert rows.cutoff.eq(cutoff).all()
            assert set(earlier.seller_id).isdisjoint(rows.seller_id)
            all_cohorts.append(set(rows.seller_id))
    assert len(windows[0][0]) < len(windows[1][0])
    assert all(a.isdisjoint(b) for a, b in combinations(all_cohorts, 2))
    gate_sellers = windows[-1][1]["gate"].seller_id
    assert all(
        set(earlier.seller_id).isdisjoint(gate_sellers) for earlier, _ in windows
    )


def test_no_development_row_comes_from_or_matures_after_the_holdout():
    # Same 90-day schedule as the benchmark: the 2017-12-27 labels are still open
    # at the 2018-03-27 holdout and must not reach tuning, calibration or the gate.
    cutoffs = pd.date_range("2017-01-01", "2018-05-01", freq="90D")
    holdout = pd.Timestamp("2018-03-27")
    snapshot = pd.DataFrame(
        [
            {
                "seller_id": f"seller-{seller}",
                "cutoff": cutoff,
                "outcome_observation_end": cutoff + pd.Timedelta(days=120),
                "future_at_risk": (seller + i) % 2,
            }
            for i, cutoff in enumerate(cutoffs)
            for seller in range(200)
        ]
    )
    train = matured_training_rows(snapshot, holdout)
    assert pd.Timestamp("2017-12-27") not in set(train.cutoff)
    for earlier, cohorts in development_windows(train):
        for rows in (earlier, *cohorts.values()):
            assert (rows.cutoff < holdout).all()
            assert (rows.outcome_observation_end <= holdout).all()


def test_threshold_is_selected_in_calibrated_probability_space():
    assert select_threshold([0, 1, 0, 1], [0.1, 0.7, 0.2, 0.9]) == 0.7
