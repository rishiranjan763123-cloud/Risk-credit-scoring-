# Model card: credit risk scoring (research prototype)

Fill the bracketed fields from `reports/results.md` after a run on real data.

## Intended use
Ranking and pricing-support research for consumer-loan default risk, and a worked example of
explainable, calibrated and audited credit modeling. **Not** validated for real lending decisions.

## Models
- **WoE scorecard:** logistic regression on WoE-binned features, scaled to points
  (base 600 at 50:1 good:bad odds, 20 points to double the odds).
- **LightGBM:** gradient-boosted trees, Optuna-tuned, followed by Platt or isotonic calibration
  (whichever has the lower out-of-fold Brier score).
- **Decision rule:** approve when calibrated PD <= break-even PD `margin / (margin + LGD)`.

## Data
Home Credit Default Risk (application, bureau, previous applications, installments). Target = default.
Stratified split into train / validation / calibration / test; test is used once for reporting.

## Performance (test split)  [fill in]
| Model | AUC | Gini | KS | Brier | ECE |
|---|---|---|---|---|---|
| WoE scorecard | | | | | |
| LightGBM calibrated | | | | | |

Profit per applicant at the chosen cutoff: [ ] vs approve-all: [ ] vs F1-optimal cutoff: [ ]
(under the margin / LGD assumptions in `configs/business.yaml`).

## Explainability
Top-4 TreeSHAP reasons per decline, mapped to reason codes R01 to R99 (`explain.REASON_DICT`).
Global drivers: [list top features from `reports/global_importance.csv`].

## Fairness  [fill in]
Attributes audited: gender, age band, family status (never model inputs).
Adverse impact ratio per attribute: [ ]. TPR/FPR gaps: [ ]. Proxy-check AUCs: [ ].
Mitigation experiment (group thresholds): fairness change [ ], profit change [ ].
Interpretation and any follow-up: [ ].

## Limitations
- No out-of-time validation (no dates in the data); expect performance to drop under drift.
- Training labels exist only for previously approved applicants (selection bias, no reject inference).
- Flat margin / LGD per loan; real pricing, term and recovery vary.
- Excluding protected attributes does not guarantee fair outcomes; proxies may remain.
- Calibration is assessed on one data source and one period.

## Monitoring (recommended)
PSI on the score and top features (`metrics.psi`; demo in the evaluation report), calibration
drift on matured loans, approval-rate and adverse-impact tracking by group.
