# Seller Quality Intelligence

[![CI](https://github.com/sachin2967/seller-quality-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/sachin2967/seller-quality-intelligence/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Seller-level analytics on the public Olist Brazilian e-commerce data: validated joins,
a point-in-time temporal benchmark, retrospective classification, Cox survival
associations, and a diagnostic FastAPI/Streamlit demo.

**At a glance**

| | |
| --- | --- |
| **Problem** | Flag marketplace sellers likely to cause late deliveries, cancellations or poor reviews, using only data available at each cutoff |
| **Result** | **0.812 average precision** against a 0.604 base rate on 961 seller snapshots in a later holdout. With a fixed budget of 100 reviews a month, the model's queue was **95% precise** vs 60% for a late-delivery-rate rule, across 11 rolling windows |
| **Engineering** | Point-in-time features with an outcome grace period, temporal and rolling validation, unseen-seller evaluation, seller-bootstrap intervals, Cox survival analysis, FastAPI and Streamlit |
| **Stack** | Python · pandas · scikit-learn · LightGBM · lifelines · FastAPI · Streamlit · Docker |

> **Evaluation boundary.** This is a retrospective, observational research prototype.
> It does not establish prospective seller-risk prediction, early warning, causal
> intervention benefit or realized savings. Scores are uncalibrated and the API
> recommendations are demonstration playbooks, not operational decisions.
>
> **Try it locally:** follow the [Quickstart](#quickstart) for the FastAPI/Streamlit
> demo and view the [retrospective dashboard preview](docs/images/retrospective-marketplace.png).
> **Live demo:** [seller-quality-demo.onrender.com](https://seller-quality-demo.onrender.com) runs the retrospective dashboard (see [Hosted demo](#hosted-demo)).

![Aggregate Streamlit dashboard for retrospective seller-condition scores](docs/images/retrospective-marketplace.png)

*The marketplace overview shows the retrospective Olist demo with the evaluation caveat visible.*

## Start here: the notebook

[**`notebooks/seller_risk_walkthrough.ipynb`**](notebooks/seller_risk_walkthrough.ipynb) builds the method step by step, in plain language:

safe joins → defining the outcome → features as of a date → labels that had matured →
logistic regression → a top-*k* review list → why the tuned LightGBM was rejected.

Outputs are saved, so it reads on GitHub without running anything. Its last cell checks
every key number against the recorded results. The rest of this repository is the
production version of the same logic: tested modules, an API and a dashboard.

<details><summary>Run it yourself</summary>

```bash
pip install -r requirements.txt jupyter matplotlib
python scripts/download_olist.py              # downloads the public Olist data
jupyter lab notebooks/seller_risk_walkthrough.ipynb
```

</details>

## Highlights

- **Point-in-time snapshots:** retain orders delivered by the cutoff, and mask reviews
  with missing or later answer timestamps. Train only on snapshots whose purchase and
  outcome-observation windows have closed by the evaluation cutoff.
- **Temporal holdout and rolling validation:** the single holdout uses 2018-03-27,
  with an additional breakdown for sellers absent from training. The rolling study uses
  monthly cutoffs and a fixed review capacity.
- **Honest comparison:** average precision is reported against prevalence, and the older
  random-seller CV and in-sample Cox results are labeled as non-predictive.
- **Failure-aware serving:** artifacts are published together, missing or invalid
  state returns `503`, responses carry their evaluation scope, and production mode
  requires an operator key.

## Results

### Model development v2

**v1 (class-weighted logistic regression) remains champion.** The Optuna-tuned
LightGBM challenger won development cross-validation but lost the September
promotion gate by 0.0530 AP (paired 95% interval −0.0910 to −0.0141), and it
also scored lower on the full March holdout. The unseen-seller subset showed a
small v2 gain with overlapping intervals.

| March holdout | Sellers | Prevalence | v1 AP (95% CI) | v2 AP (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| All | 961 | 0.6035 | 0.8119 (0.7853–0.8375) | 0.7901 (0.7612–0.8216) |
| Unseen in training | 450 | 0.5711 | 0.7866 (0.7501–0.8217) | 0.7957 (0.7614–0.8341) |

*Negative finding:* v2's validation-selected F1 threshold flagged all 961 holdout
sellers, so precision equalled prevalence. The reported decision rule is instead a
monthly top-*k* review budget. At *k* = 50/100/200, v1 caught 48/92/178 adverse
outcomes on the March holdout, against 44/88/175 for v2.

See the [development protocol](docs/MODEL_DEVELOPMENT.md) and [full report](reports/model_v2_report.json)
for ROC-AUC, Brier scores, the validation gate, and a from-scratch reproduction check.

### Temporal observational benchmark (`reports/temporal_benchmark_report.json`)

The full-release rerun uses the same 6 scheduled cutoffs
as the original benchmark and holds out 2018-03-27. The class-weighted logistic
regression uses 8 lookback features. Labels cover purchases over the next
90 days and outcomes observed through an additional 30-day grace period.

| Metric | Previously published extract | Original code, full release | Fixed code, full release |
| --- | ---: | ---: | ---: |
| Seller snapshots | 1,215 | 3,388 | 3,432 |
| Unique sellers across snapshots | 552 | 1,323 | 1,340 |
| Training rows | 836 | 2,435 | 1,604 |
| Holdout rows | 379 | 953 | 961 |
| Holdout prevalence | 0.4195 | 0.6034 | 0.6035 |
| Holdout ROC-AUC | 0.6687 | 0.7376 | 0.7370 |
| Holdout average precision | 0.6321 | 0.8123 | 0.8119 |
| Holdout Brier score | 0.2268 | 0.2058 | 0.2079 |
| Unseen-seller holdout rows | 133 | 221 | 450 |
| Unseen-seller prevalence | 0.3459 | 0.5385 | 0.5711 |
| Unseen-seller ROC-AUC | 0.6349 | 0.6817 | 0.7017 |
| Unseen-seller average precision | 0.4683 | 0.7467 | 0.7866 |

The published extract differs in coverage and prevalence from the full Olist release.
The two full-release columns use identical CSVs. Retaining delivered orders with
unavailable reviews changes eligible snapshots. Requiring mature training labels
reduces the training set and changes which sellers count as unseen.
The [comparison report](reports/temporal_migration_comparison.json) records the
source hashes, commands, and original-code rerun.

Rows repeat sellers across periods, and excluded incomplete future deliveries can
bias observed risk. The single holdout has no uncertainty interval, calibration,
tuned decision threshold, or intervention result.

### Retrospective full-history benchmark (`reports/benchmark_report.json`)

1,104 → 2,462 sellers and
401 → 843 labeled at-risk
(36.3% → 34.2%) from the published
extract to the full release. Stratified 5-fold seller CV uses the same rule-derived
label (mean review < 3.8, late-delivery rate > 15%, or cancellation rate > 5%).

| Model | ROC-AUC, old → new | PR-AUC, old → new | F1, old → new | Brier, old → new |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.784 → 0.793 | 0.708 → 0.699 | 0.651 → 0.637 | 0.186 → 0.182 |
| LightGBM | 0.833 → 0.826 | 0.821 → 0.769 | 0.714 → 0.659 | 0.146 → 0.156 |

The retrospective training code is unchanged by the temporal fix. These results
measure reconstruction of a contemporaneous rule from related operational features
over overlapping histories and establish no early-warning effect. Cox concordance
(0.706 → 0.666,
526 → 1,613 events) is apparent
in-sample and descriptive only.

### Rolling validation

The [rolling report](reports/full_rolling_benchmark_report.json) records 11
eligible monthly windows. On the latest cutoff (2018-04-01),
974 sellers were evaluated. Training labels matured by
each cutoff, and review capacity was fixed at 10%.

| Method | Average precision | Precision at capacity | Recall at capacity |
| --- | ---: | ---: | ---: |
| Fixed logistic regression | 0.8065 | 0.9490 | 0.1623 |
| Historical late-delivery rate | 0.5900 | 0.4388 | 0.0750 |
| Historical low review score | 0.5967 | 0.5000 | 0.0855 |
| Constant training-prevalence score | 0.5883 | 0.5000 | 0.0855 |

The latest logistic-regression AP seller-cluster bootstrap interval is
0.7736–0.8377 at 95%. It describes uncertainty within that window. Overlapping
periods and repeated sellers preclude a pooled significance claim or inference to new
periods. The historical data has already been inspected.

```bash
make train
make temporal
python scripts/evaluate_rolling.py
```

### Fixed-size seller review queues (retrospective ranking quality)

To use these cohorts in Streamlit, generate the dashboard export from the official
Olist CSVs and launch the app:

```bash
python scripts/evaluate_review_capacity.py --demo-queues data/processed/review_queues.csv
python -m streamlit run streamlit_app/app.py
```

The default view shows up to 50, 100, or 200 sellers at a selected cutoff using
the logistic regression ranking. The export includes the historical cohort,
seller IDs and model scores. Its cohort membership follows the retrospective
benchmark's observed-outcome eligibility rule. The full-history diagnostics
remain available from the dashboard view selector.

The [capacity study](reports/rolling_review_capacity.json) asks a narrow question.
If a team can review *k* sellers a month, how many of the *k* highest-ranked sellers
had an adverse outcome (a late delivery or a review of 2 or lower) in the next 90 days?
It compares three rankings over 11 overlapping monthly windows (2017-06 to 2018-04,
477–974 evaluated sellers per window). Each month refits fixed-configuration v1
logistic regression and default LightGBM on labels matured by that cutoff. The
heuristic ranks sellers by their point-in-time late-delivery rate. Nothing was
tuned on these windows.

![Precision at each monthly review budget with 95% seller-bootstrap intervals](docs/images/capacity_precision_at_budget.png)

| Budget *k* | Policy | Precision (95% CI) | Recall (95% CI) | Per-window precision, min–max | Windows vs v1 (more / tied / fewer positives) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 50 | v1 logistic | 0.984 (0.956–0.996) | 0.109 (0.103–0.115) | 0.94–1.00 | — |
| 50 | Default LightGBM | 0.920 (0.887–0.944) | 0.100 (0.095–0.106) | 0.72–1.00 | 2 / 0 / 9 |
| 50 | Late-rate heuristic | 0.525 (0.458–0.589) | 0.058 (0.051–0.066) | 0.36–0.64 | 0 / 0 / 11 |
| 100 | v1 logistic | 0.950 (0.918–0.967) | 0.210 (0.199–0.220) | 0.92–0.98 | — |
| 100 | Default LightGBM | 0.900 (0.870–0.920) | 0.195 (0.185–0.205) | 0.69–0.97 | 1 / 0 / 10 |
| 100 | Late-rate heuristic | 0.603 (0.553–0.654) | 0.135 (0.122–0.147) | 0.45–0.71 | 0 / 0 / 11 |
| 200 | v1 logistic | 0.881 (0.853–0.908) | 0.384 (0.370–0.401) | 0.745–0.955 | — |
| 200 | Default LightGBM | 0.862 (0.836–0.883) | 0.373 (0.357–0.389) | 0.665–0.950 | 3 / 0 / 8 |
| 200 | Late-rate heuristic | 0.707 (0.671–0.738) | 0.315 (0.296–0.333) | 0.53–0.795 | 0 / 0 / 11 |

Estimates are equal-weight means over the 11 windows. Per-window prevalence is
0.58–0.73, so every policy beats random review, and the heuristic only modestly.
The intervals come from a percentile bootstrap (1,000 replicates, seed 42) that
resamples **sellers**. Each replicate reuses one seller draw in every window,
because 1,220 of the 1,367 sellers appear in more than one window (6.0 windows on
average). Drawing independently per window treats those repeats as new evidence
and narrows the interval, for example 0.929–0.959 instead of 0.918–0.967 for v1
at *k* = 100. The paired v1 − LightGBM precision difference is 0.027–0.071 at
*k* = 100 and 0.005–0.038 at *k* = 200.

**Decision rule.** Review the top *k* sellers at each cutoff. This needs no fitted
threshold. As a check, score thresholds were set for each budget on the five
validation windows (2017-06 to 2017-10, all outcomes observed before the March
holdout) and frozen for the six test windows. Seller populations grew, so the
frozen v1 thresholds overshot the budget. At *k* = 50 they flagged 54–70 sellers
a month and exceeded the budget in all six test windows. The late-rate threshold
flagged 69–197. A fixed score cutoff does not hold a capacity, so the reported
policy is the ranking.

**Exclusions per window** (all in the report): 7–26 sellers whose only purchases
had an order status the loader drops, 15–28 with no delivery observed by the end
of the grace period, and 396–672 with an observed delivery but no eligible snapshot
(fewer than two completed prior orders).

**Scope.** This measures retrospective ranking quality on the historical label. It
does not measure what reviewing a seller would change. The data supports no causal
claim and no savings figure (Olist GMV is in BRL, and no intervention was observed).
Limitations: sellers repeat across windows, the 90-day purchase windows of
consecutive months overlap, and the windows from 2018-01 onward overlap the
previously inspected March holdout. Outcomes are right-censored: undelivered and
status-filtered orders have no observed outcome, which can bias observed risk.

```bash
python scripts/evaluate_review_capacity.py --raw-dir data/raw/official_v2
python scripts/plot_review_capacity.py
```

## Architecture

```mermaid
flowchart LR
    A[Orders / items / reviews / sellers CSVs] --> B[Validated joins at item grain]
    B --> C[Full-history aggregates + rule label]
    B --> T[Point-in-time seller snapshots]
    C --> D[Stratified CV + apparent Cox fit]
    T --> V[Temporal holdout evaluation]
    D --> F[FastAPI diagnostic API]
    F --> G[Streamlit demo]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and the [model card](docs/MODEL_CARD.md).

## Quickstart

Requires Python 3.11 and the four Olist CSVs from the
[Kaggle dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), obtained
under its terms and placed in `data/raw/` (not downloaded automatically, never committed):
`olist_orders_dataset.csv`, `olist_order_items_dataset.csv`,
`olist_order_reviews_dataset.csv`, `olist_sellers_dataset.csv`.

```bash
git clone https://github.com/sachin2967/seller-quality-intelligence.git
cd seller-quality-intelligence
python -m venv .venv && source .venv/bin/activate     # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
make train       # retrospective CV, Cox fit, model artifacts, reports/benchmark_report.json
make temporal    # point-in-time benchmark, reports/temporal_benchmark_report.json
make api         # http://127.0.0.1:8000/docs
make dashboard   # Streamlit demo
make test        # lint and offline tests
```

The tests create their own temporary fixtures and need no Olist files; `make train`
and `make temporal` do. Docker: put the CSVs in `data/raw/` and run
`docker compose up --build` (API on `8020`, dashboard on `8520`, loopback only).

## Hosted demo

`Dockerfile.demo` builds a self-contained dashboard image. Its build stage runs
`scripts/download_olist.py` (row counts and SHA-256 checksums verified), trains the
retrospective artifacts, then discards the raw CSVs. The final image contains only
the processed seller table, model artifacts and benchmark reports, so no Olist data is
committed. `render.yaml` deploys it as a free Render web service at
[seller-quality-demo.onrender.com](https://seller-quality-demo.onrender.com). The dashboard credits the dataset under its CC BY-NC-SA 4.0
terms.

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/sachin2967/seller-quality-intelligence)

CI builds the same image, runs it under the free plan's 512 MB limit and renders the
dashboard in headless Chromium ([workflow](.github/workflows/demo-image.yml)). A
scheduled workflow requests the health endpoint every 10 minutes so the free
service does not idle out; one always-on service fits in the free plan's monthly hours.

```bash
docker build -f Dockerfile.demo -t seller-demo .
docker run --rm -p 8501:8501 seller-demo   # http://localhost:8501
```

## API

| Route | Purpose |
| --- | --- |
| `GET /live` | Process liveness |
| `GET /ready`, `/health` | Artifact readiness |
| `GET /api/summary` | Marketplace-level seller distribution |
| `GET /api/sellers/{seller_id}` | Diagnostic score, drivers and playbook (`404` if unknown) |
| `POST /api/score` | Score a hypothetical seller profile |

Every scoring response includes `evaluation_scope`, `score_interpretation`,
`action_scope`, and up to three model `reason_codes`. The compatibility field
`risk_probability` contains the raw score. POST `/api/score` also accepts the
eight point-in-time features described in the [model card](docs/MODEL_CARD.md).
That payload uses the temporal artifact and returns `calibrated_probability`.
The full-history model returns null for `calibrated_probability`. Production mode
(`APP_ENV=production`) requires a
32+ character `SELLER_API_KEY` sent as `X-API-Key`. Bodies are capped at 64 KiB.
Operator authentication is not multi-user authorization; remote use needs TLS and
access controls. See [docs/OPERATIONS.md](docs/OPERATIONS.md).

## Repository layout

| Path | Responsibility |
| --- | --- |
| `notebooks/` | The method, step by step |
| `reports/` | Recorded results as JSON |
| `src/data/loader.py` | CSV loading, validation, item-grain joins, review deduplication |
| `src/features/builder.py` | Seller aggregates and retrospective label |
| `src/evaluation/temporal.py` | Point-in-time snapshot construction |
| `src/models/` | Logistic regression, LightGBM, Cox model, explanations |
| `scripts/` | Retrospective, single-holdout, and rolling evaluation |
| `api/`, `streamlit_app/` | Local demonstration interfaces |
| `tests/` | Offline tests for loader, features, temporal gating, validation, models, and API |

## Limitations

- One finite historical marketplace release. The single holdout and overlapping
  rolling windows cannot establish generalization to future periods.
- The rule-based label is contemporaneous and partly encoded by related features.
- Random seller folds do not test temporal or marketplace-shift generalization.
- Cox hazard ratios are descriptive associations, not held-out performance or causal effects.
- Recommendations are heuristic playbooks; no intervention was measured, so there is
  no ROI claim.
- Broader independent time periods, censoring treatment, calibration, survival
  diagnostics and intervention evidence remain outstanding.

## Related projects

[Fraud scoring](https://github.com/sachin2967/fraud-risk-scoring-pipeline) ·
[Model monitoring](https://github.com/sachin2967/model-monitoring-drift-platform) ·
[ADK commerce analyst](https://github.com/sachin2967/google-adk-multi-agent-analyst) ·
[LeetCode mentor](https://github.com/sachin2967/leetcode-knowledge-system) ·
[Portfolio guide](https://sachinyadav.me/)

## License

MIT. The Olist dataset keeps its own terms; do not redistribute it.
