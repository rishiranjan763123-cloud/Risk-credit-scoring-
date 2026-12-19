# PRD: Explainable Credit Risk Scoring with Fairness Audit

Version 1.0 · Status: Implemented (v1) · Type: Research prototype (not for real lending decisions)

## 1. Overview
Banks must justify every credit decision, and the probability of default (PD) must be a trustworthy
probability, not just a ranking score. This project predicts PD, explains each decision with reason
codes, audits fairness across groups, and chooses the approval cutoff by expected profit instead of F1.

## 2. Goals and non-goals
**Goals**
- Compare an interpretable WoE logistic-regression scorecard with LightGBM on identical data and splits.
- Produce calibrated PDs, verified with reliability curves, Brier score and ECE.
- Generate SHAP-based reason codes for every declined applicant.
- Audit approval and error rates across groups, and test one mitigation.
- Select the decision threshold from cost of default vs lost interest.
- Serve through an API with reproducible, tracked training.

**Non-goals**
- No legal or regulatory compliance claims; no real lending use.
- No reject inference in v1 (documented limitation).
- No deep learning, no real-time feature store, no frontend.

## 3. Users
| Persona | Need | Served by |
|---|---|---|
| Credit analyst | Fast, consistent decision with rationale | `/score`, decision + reason codes |
| Applicant | Understand a decline | Plain-language reason codes |
| Model risk / compliance | Evidence of calibration, stability, fairness | Model card, `reports/results.md` |
| ML engineer | Reproducible training, safe deployment | Config-driven pipeline, MLflow, CI |

## 4. Data
Home Credit Default Risk: ~307k applications, ~8% default, plus bureau, previous_application and
installments_payments. Stratified train / validation / calibration / test split with a fixed seed
(no reliable timestamp exists). Test is evaluated once. Gender, family status and age are excluded
from model features and used only in the fairness audit.

## 5. Functional requirements
| ID | Requirement | Priority | Module |
|---|---|---|---|
| FR-1 | Ingestion with schema and range validation | P0 | `data.py` |
| FR-2 | Leakage-safe splitting; transforms fitted on train only | P0 | `data.py`, `train.py` |
| FR-3 | Applicant-level aggregation of child tables; income/credit ratios | P0 | `features.py` |
| FR-4 | WoE/IV scorecard scaled to points | P0 | `scorecard.py` |
| FR-5 | LightGBM with Optuna and early stopping | P0 | `gbm.py` |
| FR-6 | Calibration on a held-out split; reliability, Brier, ECE | P0 | `calibration.py`, `metrics.py` |
| FR-7 | TreeSHAP reason codes (top 4) per decline | P0 | `explain.py` |
| FR-8 | Fairness audit, proxy check, one mitigation experiment with cost | P0 | `fairness.py` |
| FR-9 | Profit-based threshold with sensitivity grid | P0 | `profit.py` |
| FR-10 | FastAPI `/score`, `/health`, `/model-info` | P0 | `api.py` |
| FR-11 | MLflow tracking | P1 | `train.py` |
| FR-12 | PSI drift report | P2 | `metrics.py`, `evaluate.py` |
| FR-13 | Model card and decisions document | P0 | `docs/` |

## 6. Success metrics
Targets are starting hypotheses; record the reason for any change.
| Area | Metric | Target |
|---|---|---|
| Discrimination | AUC, Gini, KS (test) | LightGBM AUC >= 0.76; scorecard AUC >= 0.74 |
| Calibration | ECE, Brier | ECE <= 0.02; Brier better than uncalibrated |
| Interpretability | Declines with reason codes | 100%, at most 4 each |
| Fairness | Adverse impact ratio | >= 0.8 or a documented explanation |
| Business | Profit/applicant vs approve-all and F1 cutoff | Positive uplift, with sensitivity analysis |
| Engineering | API latency, coverage | p95 < 100 ms CPU; >= 80% on core modules |

## 7. Profit-based threshold
Expected profit of a loan of amount A: `(1 - PD) * m * A - PD * LGD * A`. Approve when
`PD <= m / (m + LGD)`. Margin and LGD live in `configs/business.yaml` as labelled assumptions;
a sensitivity grid shows how the cutoff moves. The chosen cutoff is compared with the F1-optimal
cutoff and approve-all.

## 8. Fairness and compliance considerations
- Protected attributes excluded from features, used only for auditing.
- Proxy check: can allowed features predict the excluded attributes?
- Reason codes follow the adverse-action style used in lending, as an engineering exercise.
- Document the fairness / accuracy / profit trade-off of the mitigation.
- Document the survivorship limitation (only approved applicants are labelled).

## 9. Architecture
```
Raw data -> validation -> features -> split
  -> [WoE scorecard | LightGBM] -> calibration
  -> profit-based threshold -> ScoringBundle (joblib / MLflow)
  -> FastAPI (same feature code as training) -> drift monitoring
```

## 10. Milestones (about 3 weeks)
| Week | Deliverables |
|---|---|
| 1 | Validation, EDA, features, scorecard baseline, tests |
| 2 | LightGBM tuning, calibration, reason codes, fairness audit and mitigation |
| 3 | Threshold, API, Docker, CI, model card, README results |

## 11. Risks
| Risk | Mitigation |
|---|---|
| Target leakage in aggregates | Fit transforms on train only; leakage test in `tests/` |
| Overfitting the test set | Test touched once; tuning on validation |
| Miscalibration | Separate calibration split; reliability plots |
| Unstable reasons | Compare against scorecard points; check across folds |
| Slow iteration on large tables | `--nrows` dev runs; filtered chunked reads |

## 12. Definition of done
- One command reproduces training and evaluation.
- Results table compares scorecard, LightGBM and calibrated LightGBM.
- Calibration, SHAP, fairness and profit figures present.
- API runs in Docker and passes tests in CI.
- Model card and decisions document complete, including limitations.
