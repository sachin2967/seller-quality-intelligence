"""Train the point-in-time seller challenger and evaluate the fixed holdout."""

import argparse
import hashlib
import json
import shutil
import sys
import time
from importlib.metadata import version as package_version
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_temporal import temporal_baseline, temporal_benchmark_data
from src.data.loader import RawDataConfig
from src.evaluation.temporal import FEATURES
from src.evaluation.validation import matured_training_rows
from src.modeling.calibration import apply_platt, fit_platt
from src.modeling.evaluation import bootstrap_ci, review_budget_metrics
from src.modeling.explain import (
    contributions,
    explain_row,
    feature_label,
    global_importance,
    model_logit,
)
from src.modeling.registry import ModelRegistry, promote_artifact, promotion_gate
from src.modeling.tracking import ExperimentTracker

SEED = 42
REGISTRY_PATH = ROOT / "experiments/model_registry.json"
SERVING_PATH = ROOT / "models/seller_temporal_serving.joblib"
BASELINE = "logistic_regression"
DEFAULT = "lightgbm_default"
TUNED = "lightgbm_optuna"
TARGET = "future_at_risk"


def model_for(name, params, seed):
    if name == BASELINE:
        return temporal_baseline()
    return LGBMClassifier(**params, random_state=seed, n_jobs=1, verbosity=-1)


def development_windows(train):
    """Build expanding, maturity-purged windows from eligible training cutoffs."""
    dates = sorted(train.cutoff.unique())[-2:]
    if len(dates) != 2:
        raise ValueError(
            "Two training cutoffs are needed for chronological policy fitting."
        )
    # Keep each seller in one evaluation cohort across both cutoffs. The gate
    # sellers are reserved from both development fits and both policy cohorts.
    groups = train.seller_id.map(
        lambda seller: int.from_bytes(hashlib.sha256(seller.encode()).digest()[:8]) % 10
    )
    windows = []
    for cutoff, dev, roles in (
        (dates[0], (5, 6), {"calibration": (3,)}),
        (dates[1], (7, 8, 9), {"threshold": (4,), "gate": (0, 1, 2)}),
    ):
        cohorts = {
            role: train[train.cutoff.eq(cutoff) & groups.isin(buckets)]
            for role, buckets in {"development": dev, **roles}.items()
        }
        excluded = groups.isin((0, 1, 2)) | train.seller_id.isin(
            pd.concat(cohorts.values()).seller_id
        )
        earlier = matured_training_rows(train[~excluded], cutoff)
        if any(frame[TARGET].nunique() != 2 for frame in (earlier, *cohorts.values())):
            raise ValueError(f"Missing an outcome class in a window at {cutoff}.")
        windows.append((earlier, cohorts))
    return windows


def raw_scores(model, frame):
    return model.predict_proba(frame[FEATURES])[:, 1]


def fit(name, params, seed, train):
    return model_for(name, params, seed).fit(train[FEATURES], train[TARGET])


def fold_scores(name, params, seed, windows, trial=None):
    scores = []
    for step, (earlier, cohorts) in enumerate(windows):
        model = fit(name, params, seed, earlier)
        dev = cohorts["development"]
        scores.append(
            float(average_precision_score(dev[TARGET], raw_scores(model, dev)))
        )
        if trial is not None:
            trial.report(float(np.mean(scores)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return scores


def tune(windows, trials, seed, tracker):
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300, step=25),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 4, 32, log=True),
            "min_child_samples": trial.suggest_int(
                "min_child_samples", 2, 25, log=True
            ),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.01, 20.0, log=True),
            "scale_pos_weight": trial.suggest_float(
                "scale_pos_weight", 0.5, 2, log=True
            ),
        }
        with tracker.start_run(f"optuna-trial-{trial.number}") as run:
            run.log_params({"seed": seed, **params})
            try:
                scores = fold_scores(TUNED, params, seed, windows, trial)
            except optuna.TrialPruned:
                run.set_tags({"optuna_state": "PRUNED"})
                pruned = True
            else:
                run.set_tags({"optuna_state": "COMPLETE"})
                run.log_metrics(fold_metrics(scores))
                pruned = False
        if pruned:
            raise optuna.TrialPruned()
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
    )
    study.optimize(objective, n_trials=trials)
    return {"subsample_freq": 1, **study.best_params}, {
        state: sum(trial.state.name == state for trial in study.trials)
        for state in ("COMPLETE", "PRUNED")
    }


def fold_metrics(scores):
    return {f"fold_{i}_ap": ap for i, ap in enumerate(scores, 1)} | {
        "mean_ap": float(np.mean(scores))
    }


def select_threshold(y, probabilities):
    """Maximize F1 on the policy cohort, breaking ties toward higher thresholds."""
    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    return float(thresholds[len(f1) - 1 - np.argmax(f1[::-1])])


def fit_policy(name, params, seed, windows):
    (earlier, june), (later, september) = windows
    calibration_rows = june["calibration"]
    threshold_rows = september["threshold"]
    calibration_model = fit(name, params, seed, earlier)
    validation_model = fit(name, params, seed, later)
    calibration = fit_platt(
        raw_scores(calibration_model, calibration_rows), calibration_rows[TARGET]
    )
    threshold = select_threshold(
        threshold_rows[TARGET],
        apply_platt(raw_scores(validation_model, threshold_rows), calibration),
    )
    return calibration, threshold, raw_scores(validation_model, september["gate"])


def latency_p95_ms(model, rows, calibration, n=200):
    samples = [rows.iloc[[i % len(rows)]][FEATURES] for i in range(n)]

    def score(row):
        raw = model.predict_proba(row)[:, 1]
        apply_platt(raw, calibration)
        explain_row(model, row)

    score(samples[0])
    timings = []
    for row in samples:
        started = time.perf_counter()
        score(row)
        timings.append((time.perf_counter() - started) * 1000)
    return float(np.percentile(timings, 95))


def evaluate(holdout, raw, calibrated, n_resamples, seed):
    y = holdout[TARGET]
    return {
        "rows": len(holdout),
        "prevalence": float(y.mean()),
        "average_precision": bootstrap_ci(y, raw, n_resamples=n_resamples, seed=seed),
        "roc_auc": float(roc_auc_score(y, raw)),
        "brier_before_calibration": float(brier_score_loss(y, raw)),
        "brier_after_calibration": float(brier_score_loss(y, calibrated)),
        "review_budgets": review_budget_metrics(y, raw, holdout.seller_id),
    }


def make_plots(holdout, scores, counts, importance, winner):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = ROOT / "docs/images"
    directory.mkdir(exist_ok=True)

    def finish(fig, name):
        fig.savefig(directory / f"v2_{name}.png", dpi=150)
        plt.close(fig)

    y = holdout[TARGET]
    fig, ax = plt.subplots(figsize=(7.4, 4.6), layout="constrained")
    for key, color in (("v1", "#64748b"), ("v2", "#2563eb")):
        p, r, _ = precision_recall_curve(y, scores[key])
        ap = average_precision_score(y, scores[key])
        ax.step(r, p, where="post", label=f"{key} (AP {ap:.3f})", color=color, lw=1.8)
    ax.axhline(
        y.mean(), color="#b45309", linestyle="--", label=f"Prevalence {y.mean():.3f}"
    )
    ax.set(
        xlabel="Recall",
        ylabel="Precision",
        title="Precision–recall on the March 2018 holdout",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    ax.grid(alpha=0.2)
    ax.legend(loc="lower left")
    finish(fig, "precision_recall")

    fig, ax = plt.subplots(figsize=(7.4, 3.8), layout="constrained")
    bars = ax.bar(
        ["True positives", "False positives"], counts, color=["#047857", "#c2410c"]
    )
    ax.bar_label(bars, padding=5)
    ax.set(
        ylabel="Holdout snapshots",
        title="v2 outcomes at the validation-selected threshold",
        ylim=(0, max(1, max(counts)) * 1.16),
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    finish(fig, "operating_point")

    fig, ax = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
    rows = importance[::-1]
    ax.barh(
        [feature_label(row["feature"]) for row in rows],
        [row["mean_abs_log_odds"] for row in rows],
        color="#2563eb",
    )
    label = "Logistic regression" if winner == BASELINE else "LightGBM TreeSHAP"
    ax.set(
        xlabel="Mean absolute contribution (log-odds)",
        title=f"Global feature importance · {label}",
    )
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.2)
    finish(fig, "feature_importance")


def save_artifact(name, model, calibration, threshold):
    artifact = {
        "schema_version": "seller-temporal-v2",
        "model_name": name,
        "model": model,
        "feature_names": FEATURES,
        "calibration": calibration,
        "threshold": threshold,
    }
    directory = ROOT / "models/candidates"
    directory.mkdir(parents=True, exist_ok=True)
    pending = directory / f"{name}.joblib"
    joblib.dump(artifact, pending, compress=3)
    digest = hashlib.sha256(pending.read_bytes()).hexdigest()
    path = directory / f"{name}-{digest}.joblib"
    pending.replace(path)
    return {
        "artifact_path": path.relative_to(ROOT).as_posix(),
        "artifact_sha256": digest,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw/official_v2")
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument(
        "--promote", action="store_true", help="Deploy only if the gate passes."
    )
    args = parser.parse_args()
    if args.trials < 1 or args.bootstrap < 10:
        parser.error("Use at least one trial and ten bootstrap replicates.")

    _, train, holdout, cutoffs = temporal_benchmark_data(args.raw_dir)
    windows = development_windows(train)
    raw_config = RawDataConfig.from_directory(args.raw_dir)
    checksums = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in vars(raw_config).values()
    }
    tracker = ExperimentTracker(REGISTRY_PATH.parent, "seller-model-v2")
    registry = ModelRegistry(REGISTRY_PATH)
    champion = registry.champion()
    gate_rows = windows[1][1]["gate"]

    with tracker.start_run("training") as run:
        run.log_params(
            {"seed": SEED, "trials": args.trials, "bootstrap": args.bootstrap}
        )
        params, trial_counts = tune(windows, args.trials, SEED, tracker)
        candidates = {}
        models = {}
        for name, config in ((BASELINE, {}), (DEFAULT, {}), (TUNED, params)):
            with tracker.start_run(name) as candidate_run:
                candidate_run.log_params({"seed": SEED, **config})
                scores = fold_scores(name, config, SEED, windows)
                metrics = fold_metrics(scores)
                candidate_run.log_metrics(metrics)
                candidates[name] = {
                    "params": config,
                    "fold_ap": scores,
                    "mean_ap": metrics["mean_ap"],
                }
                models[name] = fit(name, config, SEED, train)

        winner = max(candidates, key=lambda name: candidates[name]["mean_ap"])
        calibrations = {}
        thresholds = {}
        validation = {}
        for name in dict.fromkeys((BASELINE, winner)):
            calibrations[name], thresholds[name], validation[name] = fit_policy(
                name, candidates[name]["params"], SEED, windows
            )
        baseline_artifact = save_artifact(
            "temporal_v1",
            models[BASELINE],
            calibrations[BASELINE],
            thresholds[BASELINE],
        )
        if champion is None:
            version = registry.register(
                {
                    "name": "v1-temporal-logistic-regression",
                    "family": BASELINE,
                    "params": {},
                    "seed": SEED,
                    "raw_sha256": checksums,
                    **baseline_artifact,
                }
            )
            registry.promote(
                version, {"reason": "Existing fixed temporal benchmark baseline"}
            )
            champion = registry.get(version)

        champion_path = ROOT / champion["artifact_path"]
        if not SERVING_PATH.exists() and champion_path.exists():
            if (
                hashlib.sha256(champion_path.read_bytes()).hexdigest()
                != champion["artifact_sha256"]
            ):
                raise ValueError(
                    "Champion artifact does not match the registered SHA-256."
                )
            pending = SERVING_PATH.with_suffix(".initializing")
            shutil.copy2(champion_path, pending)
            pending.replace(SERVING_PATH)

        current = fit(
            champion["family"], champion["params"], champion["seed"], windows[1][0]
        )
        latency = latency_p95_ms(models[winner], gate_rows, calibrations[winner])
        gate = promotion_gate(
            gate_rows[TARGET],
            validation[winner],
            raw_scores(current, gate_rows),
            challenger_latency_p95_ms=latency,
            n_resamples=args.bootstrap,
            seed=SEED,
        )
        gate["latency_p95_ms_predict_calibrate_explain"] = latency
        gate["validation_rows"] = len(gate_rows)
        gate["compared_champion"] = champion["name"]
        gate["v1_validation_ap"] = float(
            average_precision_score(gate_rows[TARGET], validation[BASELINE])
        )
        gate["v2_validation_ap"] = float(
            average_precision_score(gate_rows[TARGET], validation[winner])
        )
        gate["checks"]["beats_v1_validation_ap"] = (
            gate["v2_validation_ap"] > gate["v1_validation_ap"]
        )
        gate["promote"] = all(gate["checks"].values())

        winner_version = None
        for name, candidate in candidates.items():
            artifact = save_artifact(
                name, models[name], calibrations.get(name), thresholds.get(name)
            )
            entry = {
                "name": f"v2-{name}",
                "family": name,
                "seed": SEED,
                "raw_sha256": checksums,
                **candidate,
                **artifact,
            }
            if name == winner:
                entry.update(
                    validation_gate=gate, compared_champion_version=champion["version"]
                )
            version = registry.register(entry)
            if name == winner:
                winner_version = version
        promoted = args.promote and gate["promote"]
        if promoted:
            entry = registry.get(winner_version)
            promote_artifact(
                registry, winner_version, ROOT / entry["artifact_path"], SERVING_PATH
            )

        by_version = {"v1": BASELINE, "v2": winner}
        scores = {
            version: raw_scores(models[name], holdout)
            for version, name in by_version.items()
        }
        calibrated = {
            version: apply_platt(scores[version], calibrations[name])
            for version, name in by_version.items()
        }
        unseen = ~holdout.seller_id.isin(train.seller_id)
        held_out = {
            population: {
                version: evaluate(
                    holdout[mask],
                    scores[version][mask],
                    calibrated[version][mask],
                    args.bootstrap,
                    SEED,
                )
                for version in by_version
            }
            for population, mask in (
                ("all", np.ones(len(holdout), dtype=bool)),
                ("unseen_sellers", unseen),
            )
        }
        threshold = thresholds[winner]
        tn, fp, fn, tp = map(
            int,
            confusion_matrix(
                holdout[TARGET], calibrated["v2"] >= threshold, labels=[0, 1]
            ).ravel(),
        )
        sample = gate_rows[FEATURES]
        values, base = contributions(models[winner], sample)
        additivity_error = float(
            np.max(
                np.abs(values.sum(axis=1) + base - model_logit(models[winner], sample))
            )
        )
        importance = global_importance(models[winner], sample, FEATURES)
        report = {
            "seed": SEED,
            "package_versions": {
                package: package_version(package)
                for package in (
                    "numpy",
                    "pandas",
                    "scikit-learn",
                    "lightgbm",
                    "optuna",
                    "joblib",
                )
            },
            "raw_sha256": checksums,
            "cutoff_schedule": [str(c.date()) for c in cutoffs],
            "feature_columns": FEATURES,
            "training_rows": len(train),
            "windows": [
                {
                    "validation_cutoff": str(
                        cohorts["development"].cutoff.iloc[0].date()
                    ),
                    "mature_fit_rows": len(earlier),
                    **{f"{role}_rows": len(rows) for role, rows in cohorts.items()},
                }
                for earlier, cohorts in windows
            ],
            "trials": trial_counts,
            "development": candidates,
            "selected": winner,
            "calibration": {
                version: calibrations[name] for version, name in by_version.items()
            },
            "v2_threshold": threshold,
            "promotion_gate": gate,
            "promoted": promoted,
            "holdout": held_out,
            "v2_holdout_at_threshold": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "max_explanation_additivity_error": additivity_error,
            "global_importance": importance,
        }
        (ROOT / "reports" / "model_v2_report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        make_plots(holdout, scores, (tp, fp), importance, winner)
        run.log_metrics(
            {
                "holdout_v1_ap": held_out["all"]["v1"]["average_precision"]["estimate"],
                "holdout_v2_ap": held_out["all"]["v2"]["average_precision"]["estimate"],
                "validation_probability_better": gate["comparison"][
                    "probability_challenger_better"
                ],
                "latency_p95_ms": latency,
            }
        )
        run.set_tags({"selected": winner, "promoted": promoted})
        print(
            json.dumps(
                {"selected": winner, "gate": gate, "promoted": promoted}, indent=2
            )
        )


if __name__ == "__main__":
    main()
