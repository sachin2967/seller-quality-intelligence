
# Model development v2

Tuned LightGBM won development cross-validation. It fell short of v1 on the
September validation gate and the full March holdout. The registry retained
class-weighted logistic regression as temporal champion.

## Snapshot and validation protocol

Both versions call the same snapshot builder, cutoff schedule, and split as
the fixed temporal benchmark. The complete Olist release yields 1,604 eligible
training snapshots and a March 27, 2018 holdout of 961 snapshots. The December
2017 cutoff predates March by 90 days, so its 120-day label window was still
open at the holdout cutoff. The unseen-seller subset contains 450 sellers
absent from the entire eligible training set.

The June 30 and September 28 cutoffs are the two latest eligible training
cutoffs and form the two chronological halves of the latest training period.
They are also the two cutoffs with any prior labels that had fully matured.
Each fold fits on earlier, mature labels and removes the earlier snapshots
of every seller evaluated in that fold. A fixed seller-ID hash assigns each
seller to one evaluation cohort across both dates. The September gate
seller group is reserved from all development and policy model fits.

| Date | Mature fit rows | Development | Calibration | Threshold | Gate |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2017-06-30 | 20 | 112 | 45 | | |
| 2017-09-28 | 148 | 206 | | 80 | 195 |

Mean development AP weights the two folds equally. Default LightGBM retains
the library defaults except for the fixed seed, one thread, and quiet
logging. Seeded Optuna TPE with median pruning completed 27 of 40 trials and
pruned 13. All three final configurations were fitted on all eligible
training rows for registration.

| Candidate | June AP | September AP | Mean AP |
| --- | ---: | ---: | ---: |
| Class-weighted logistic regression | 0.4159 | 0.8877 | 0.6518 |
| Default LightGBM | 0.5179 | 0.7689 | 0.6434 |
| Optuna-tuned LightGBM | 0.5670 | 0.8554 | 0.7112 |

Platt scaling uses out-of-fold predictions from the June calibration cohort.
The disjoint September policy cohort selects the calibrated threshold that
maximizes F1, with ties going to the higher threshold. The fitted mapping
and threshold are attached to the model refitted on all training rows.
The v1 June scores produced a negative unconstrained Platt slope. The
nonnegative-slope fit then returns the cohort prevalence, 0.6667, for every
score. v1 AP and review metrics use its original raw model scores.

## Promotion gate

Both model configurations scored the same 195 September gate sellers with
fits that excluded those sellers and respected label maturity. The
stratified paired bootstrap used 1,000 replicates. Latency is the p95 of
200 warmed single-row calls covering prediction, calibration, and exact
explanation, measured on the final challenger. It excludes HTTP overhead.

| Check | Result | Criterion |
| --- | --- | --- |
| Validation AP | v1 0.8384, v2 0.7854 | Positive difference |
| v2 − v1 AP (95% paired interval) | −0.0530 (−0.0910 to −0.0141) | |
| Bootstrap probability of higher AP | 0.001 | ≥ 0.80 |
| p95 latency | See the [run report](../model_v2_report.json) | ≤ 10 ms |
| Decision | **Retain v1** | All checks must pass |

## March holdout

| Population | Prevalence | v1 AP (95% CI) | v2 AP (95% CI) | v1 / v2 ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| All 961 sellers | 0.6035 | 0.8119 (0.7853–0.8375) | 0.7901 (0.7612–0.8216) | 0.7370 / 0.7188 |
| 450 unseen sellers | 0.5711 | 0.7866 (0.7501–0.8217) | 0.7957 (0.7614–0.8341) | 0.7017 / 0.7162 |

| Population | v1 Brier, raw → Platt | v2 Brier, raw → Platt |
| --- | ---: | ---: |
| All | 0.2079 → 0.2433 | 0.2288 → 0.2132 |
| Unseen sellers | 0.2213 → 0.2541 | 0.2173 → 0.2158 |

The [full report](../model_v2_report.json) includes precision and recall for
review budgets of 50, 100, and 200 unique sellers. In the full holdout, the
first 50 reviews found 48 adverse outcomes for v1 and 44 for v2. The
v2 F1 threshold of 0.3432 flagged all 961 snapshots, with 580 true
positives and 381 false positives.

![Precision–recall curves for v1 and v2](images/v2_precision_recall.png)

![True positives and false positives at the v2 threshold](images/v2_operating_point.png)

## Explanations and API

LightGBM uses exact TreeSHAP via `pred_contrib=True`. Logistic regression
reports coefficients times imputed, standardized values. The contributions
plus the base value reconstruct the raw model logit. For tuned LightGBM,
the maximum absolute error on the validation sample was less than 4 × 10⁻¹⁵.

Temporal requests to `POST /api/score` use the eight `*_lookback` features
listed in the report. The response adds `calibrated_probability` and up to
three `reason_codes` with a feature key, readable label, observed value,
and positive log-odds contribution. The legacy payload and seller lookup
also expose reason codes and return null for the calibration field when
their artifact has no calibration. A failed explanation returns empty
reason codes while the score remains available.

![Mean absolute TreeSHAP contributions on the September gate features](images/v2_feature_importance.png)

## Reproduce and inspect

Place the complete Olist CSVs in `data/raw/official_v2/` or select their
directory with `--raw-dir`. The report records the seed, dependency versions,
and the input hashes. Latency is hardware-dependent.

```bash
python scripts/train_v2.py --trials 40
python scripts/promote_model.py --list
python scripts/promote_model.py --version 7
```

The last command illustrates the gate's refusal for the recorded challenger.
Each fit and tuning trial is logged in
[`experiments/seller-model-v2/runs.jsonl`](../experiments/seller-model-v2/runs.jsonl).
The [registry](../experiments/model_registry.json) records the fitted
configurations, relative artifact paths, hashes, and gate evidence. Candidate
and serving joblib files are generated locally. A gate-approved deployment
checks the registered SHA-256 and champion version, archives the previous
serving artifact, and atomically swaps the temporal serving file. Restart
the API after a deployment.

## Limitations

- Olist is retrospective. Prior reports already inspected the March holdout.
  The intervals resample by class within one historical cutoff and do not
  capture performance across future periods or marketplace drift.
- Sellers and orders can be dependent. Sellers repeat across eligible
  training cutoffs, and the original fixed holdout includes seen sellers.
  The first two development fits have very few mature rows. June's
  calibration also transfers from an early model to the September and
  final refits with more training data.
- Outcomes cover only observed deliveries by the end of the grace period.
  Incomplete or undelivered orders are censored, and sellers with no
  delivered future orders are omitted. Missing review timestamps make the
  reviews unavailable for point-in-time features.
- Thresholds and probabilities describe the historical label. The data
  supports no causal, intervention, prospective ranking, or savings claims.
