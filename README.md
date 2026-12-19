# Explainable Credit Risk Scoring with Fairness Audit

End-to-end credit-default model for the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk)
data. It is built the way a bank model team would build it, not just to maximize AUC:

- **Two models, same splits:** an interpretable WoE/logistic **scorecard** (points-based) vs **LightGBM**.
- **Calibrated PDs:** probabilities you can price with, checked with reliability curves, Brier and ECE.
- **Reason codes:** TreeSHAP-based adverse-action reasons for every declined applicant.
- **Fairness audit:** approval rates, TPR/FPR gaps, adverse-impact ratio and a proxy check across
  gender, age band and family status, plus a mitigation experiment with its profit cost.
- **Profit-based cutoff:** the threshold comes from cost of default vs lost interest, not F1.
- **Serving:** FastAPI service, Docker image, MLflow tracking (optional), tests and CI.

> Research prototype. Not validated for real lending decisions. Profit assumptions in
> `configs/business.yaml` are illustrative placeholders.

## Quick start

```bash
pip install -e ".[dev]"            # add ",tracking" for MLflow

# Option A: try the whole pipeline on generated demo data (no download)
python scripts/train.py --synthetic
python scripts/evaluate.py

# Option B: real data. Put application_train.csv, bureau.csv, previous_application.csv and
# installments_payments.csv from Kaggle into data/raw/, then:
python scripts/train.py            # ~minutes; set gbm.n_trials: 0 in configs/config.yaml for a fast run
python scripts/evaluate.py         # writes reports/results.md and reports/figures/*

make serve                         # API on http://localhost:8000/docs
make test
```

`python scripts/train.py --nrows 50000 --n-trials 0` is a good quick development run on real data.

## Results

Run `python scripts/evaluate.py`; the full report lands in `reports/results.md`. Copy your real
numbers into this table (do not quote synthetic-data numbers as results):

| Model | AUC | Gini | KS | Brier | ECE |
|---|---|---|---|---|---|
| WoE scorecard | _fill in_ | | | | |
| LightGBM (raw) | | | | | |
| LightGBM (calibrated) | | | | | |

Also report: profit per applicant at the chosen cutoff vs approve-all and vs the F1-optimal
cutoff (`reports/profit_policies.csv`), the adverse impact ratio per attribute
(`reports/fairness_summary.csv`) and the mitigation trade-off (`reports/fairness_mitigation.csv`).

## API

```bash
curl -s localhost:8000/score -H 'content-type: application/json' -d '{
  "applicant_id": "A-1",
  "features": {"AMT_INCOME_TOTAL": 90000, "AMT_CREDIT": 600000, "AMT_ANNUITY": 40000,
               "EXT_SOURCE_2": 0.15, "EXT_SOURCE_3": 0.2, "NAME_INCOME_TYPE": "Working"}
}'
```

Response: `probability_of_default`, scorecard `score`, `decision`, the `threshold`, `reason_codes`
(only for declines) and `model_version`. Missing fields are treated as unknown; fields the model
does not use are echoed in `unknown_features`. Endpoints: `GET /health`, `GET /model-info`, `POST /score`.

Docker: `make train && make docker-build && make docker-run`.

## Project layout

```
configs/    config.yaml (data, models, fairness) and business.yaml (margin, LGD)
src/credit_risk/
  data.py         load, validate, stratified split, synthetic data generator
  features.py     feature engineering shared by training and serving
  scorecard.py    WoE binning, IV, logistic scorecard, points scaling
  gbm.py          LightGBM + Optuna
  calibration.py  Platt / isotonic selection, reliability plots
  explain.py      TreeSHAP contributions and reason codes
  fairness.py     audit, proxy check, mitigation experiment
  profit.py       expected/realized profit, break-even PD, policy comparison
  metrics.py      AUC, Gini, KS, Brier, ECE, PSI
  bundle.py       one artifact with everything needed to score
  api.py          FastAPI app
scripts/    train.py (pipeline), evaluate.py (report)
tests/      pytest suite
docs/       PRD.md, model_card.md, decisions.md
```

## Design choices worth reading

See `docs/decisions.md`. Short version: no class weights (they break probabilities), calibration
on its own split, sensitive attributes excluded from features but audited, the break-even PD as
the default cutoff, and the same feature code in training and serving.

## Limitations

- Home Credit has no application date, so the split is stratified-random, not out-of-time.
- Labels exist only for approved applicants (no reject inference), so the model is evaluated on a
  population selected by a past policy.
- Fairness metrics here are descriptive; group-specific thresholds would be disparate treatment
  in many jurisdictions and are included only to quantify a trade-off.
- Profit uses a flat margin and LGD per loan, a deliberate simplification.
