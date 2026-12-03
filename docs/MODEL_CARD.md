# Model card: seller risk models

## Models

| Track | Model | Purpose |
| --- | --- | --- |
| Temporal | Class-weighted logistic regression, 8 lookback features | **Champion (v1).** Point-in-time retrospective benchmark |
| Temporal | Optuna-tuned LightGBM challenger (v2), same 8 lookback features | Failed the promotion gate; registered, not served |
| Retrospective | Logistic regression baseline and LightGBM champion | Reconstruct a rule-derived label; served by the API |
| Retrospective | Cox proportional hazards | In-sample association exploration |

Temporal features use values available as of the cutoff. The API accepts
`orders_lookback`, `items_lookback`, `gmv_lookback`, `avg_price_lookback`,
`late_rate_lookback`, `mean_review_lookback`, `transit_days_lookback`, and
`tenure_days_lookback`.

## Intended use

Studying point-in-time feature construction and honest retrospective evaluation on a
public marketplace dataset, and demonstrating a diagnostic scoring service.

## Out-of-scope use

Ranking or sanctioning real sellers, forecasting churn, estimating savings or ROI, or
choosing interventions. No intervention or counterfactual data exists.

## Data

Olist Brazilian E-Commerce Public Dataset (Kaggle). The rerun uses the
complete cached historical release and checks it against the source manifest. Orders and sellers are not independent, and snapshots repeat sellers.

## Evaluation

The fixed point-in-time benchmark uses the full Olist release. Delivered orders stay
in the history when reviews are unavailable. Training uses only mature outcomes.

| Holdout at 2018-03-27 | Rows | Prevalence | ROC-AUC | Average precision |
| --- | ---: | ---: | ---: | ---: |
| All holdout sellers | 961 | 0.6035 | 0.7370 | 0.8119 |
| Sellers absent from eligible training snapshots | 450 | 0.5711 | 0.7017 | 0.7866 |

Holdout Brier score is 0.2079.
The README's old-vs-new table includes [the matched original-code rerun](../reports/temporal_migration_comparison.json).

The v2 challenger reached AP **0.7901** (95% interval **0.7612–0.8216**) on all
961 holdout sellers and **0.7957** (**0.7614–0.8341**) on the 450 unseen sellers.
Logistic regression reached **0.8119** (**0.7853–0.8375**) and **0.7866**
(**0.7501–0.8217**), respectively. September validation favored v1 by 0.0530 AP,
(paired 95% interval −0.0910 to −0.0141), so v2 was not promoted and **v1 remains
champion**. Platt calibration reduced v2's full-holdout Brier score from 0.2288 to
0.2132.

**Decision rule.** The F1 threshold chosen on validation (0.3432) flagged all 961
holdout sellers (580 TP, 381 FP), i.e. precision equal to prevalence. It is kept as a
negative finding and is not the reported policy. The reported policy reviews the top
*k* sellers by v1 score each month. On the March holdout, v1's top 50/100/200
contained 48/92/178 adverse outcomes. See [model development v2](MODEL_DEVELOPMENT.md).

The rolling evaluation covers 11 eligible cutoffs. At 2018-04-01,
fixed logistic regression achieved AP 0.8065 versus
prevalence 0.5883. Its 95% seller-cluster interval was
0.7736–0.8377, conditional on that period.

A separate fixed-capacity rolling comparison measures **retrospective ranking
quality** over 11 overlapping monthly windows. At a budget of 100 reviews per
month, v1 averaged precision 0.950 (95% seller-bootstrap interval 0.918–0.967)
and recall 0.210 (0.199–0.220). Default LightGBM reached 0.900 (0.870–0.920) and
0.195, and the late-delivery-rate heuristic 0.603 (0.553–0.654). v1 caught more
adverse-outcome sellers than LightGBM in 10 of 11 windows and more than the
heuristic in all 11. The intervals resample sellers with draws shared across
windows, because sellers repeat. Score thresholds frozen on validation windows
overshot the budget as seller counts grew, so the reported policy is top-*k*
ranking at each cutoff. Exclusions are counted per window: status-filtered
orders, no observed delivery, and no eligible snapshot. There is no causal or
savings claim. See the [review-capacity report](../reports/rolling_review_capacity.json).

Retrospective 5-fold random-seller CV on 2,462 sellers
(34.2% labeled at-risk) gives LightGBM ROC-AUC
0.826 and PR-AUC 0.769,
with logistic regression at 0.793 and
0.699, respectively. These results measure
reconstruction of a contemporaneous rule. Cox concordance 0.666
is apparent in-sample.

## Limitations

- Outcomes exclude incomplete or undelivered future orders, which can bias risk.
- The fixed-holdout intervals are conditional on March 2018 and the observed
  class counts. Rolling intervals describe within-window seller sampling and the
  rolling windows overlap.
- Full-history scores are uncalibrated. The temporal API exposes historical Platt
  probabilities separately from the raw `risk_probability` field. The v1 calibration
  cohort produced a constant 0.6667 probability.
- The original retrospective workflow has no threshold selection, proportional-hazards
  diagnostics or censoring treatment. The recorded v1 and v2 F1 thresholds are degenerate
  (they flag every seller), and the temporal API's `is_at_risk` field inherits that.
- Repeated sellers can appear across fixed training and holdout windows. The
  unseen-seller subset provides a separate estimate for sellers absent from training.
- Cancellation rate is not a temporal feature because the point-in-time history holds
  completed deliveries only.
- Capacity-study windows overlap in time, repeat sellers (1,220 of 1,367 appear
  in more than one window), and from 2018-01 overlap the inspected March holdout.
  Outcomes are right-censored for undelivered and status-filtered orders.
- Recommended actions are heuristic and untested as interventions.
