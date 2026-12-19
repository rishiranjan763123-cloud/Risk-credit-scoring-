# Decisions and trade-offs

Each entry: what we chose, why, and what it costs.

**1. Scorecard and GBM on identical splits.**
The scorecard is the interpretable baseline and the regulatory-friendly option; LightGBM is the
accuracy ceiling. Reporting both makes the accuracy-vs-interpretability cost explicit instead of
assumed. Cost: two models to maintain.

**2. No class weights / `scale_pos_weight`.**
They improve recall-style metrics but distort the predicted probabilities, and PD must be a
probability. We keep the natural class balance and fix calibration explicitly.

**3. Calibration on its own split, method chosen by out-of-fold Brier.**
Fitting the calibrator on training data or on the test set would flatter the result. `none` is
always a candidate, so we only calibrate when it helps. Cost: 15% of data not used for fitting.

**4. Threshold: break-even PD by default.**
For a calibrated PD the profit-maximizing rule is `PD <= margin / (margin + LGD)`. We also search
the cutoff on the validation split ("empirical") and report both. In our synthetic smoke runs the
searched cutoff often did no better on the test split than the break-even rule (it fits noise in a
flat profit curve), so break-even is the default. Re-check this on real data via the sensitivity
table in `reports/results.md`; switch with `decision.threshold_method`.

**5. Realized profit, with explicit assumptions.**
Profit is `(1-y)*margin*A - y*LGD*A` per approved loan, with A = AMT_CREDIT. Margin and LGD are
placeholders in `configs/business.yaml`; the sensitivity grid shows how conclusions move.

**6. Sensitive attributes excluded from features, kept for the audit.**
Gender, family status and age are never model inputs. A proxy check (can the allowed features
predict them?) shows what exclusion does and does not achieve; features such as region rating or
number of children may still act as proxies. Excluding age also costs some accuracy.

**7. Monotonic WoE bins.**
Merging bins until bad-rate is monotonic keeps the scorecard explainable ("more X, more risk")
but cannot capture U-shaped effects. GBM covers those.

**8. TreeSHAP through LightGBM's `pred_contrib`, `shap` only for plots.**
Same algorithm as `shap.TreeExplainer`, no extra serving dependency and no dependence on the
`shap` package's changing output shapes. Reasons are reported only when a feature pushes risk
up; several features with the same reason code collapse into one; a missing value is reported as
"insufficient information" instead of "unfavorable value".

**9. Stratified random split.**
Home Credit has no application date, so an out-of-time split is impossible. On data with dates,
replace `data.split_data` with a time-based split; this is the first thing to change.

**10. Manual validation instead of pandera / Great Expectations.**
`data.validate_application` covers the checks that matter here with no extra dependency.
Swap in a schema library if the pipeline grows.

**11. Group thresholds as the mitigation experiment.**
Easy to understand and to measure (fairness gap vs profit cost), but group-specific cutoffs are
disparate treatment in many jurisdictions. Treat it as analysis, not a deployment option. The
Fairlearn equalized-odds optimizer is attempted when installed and skipped otherwise.

**12. One artifact (`ScoringBundle`) and shared feature code.**
Feature list, category levels, both models, calibrator, threshold and business assumptions are
saved together, and the API runs the same `features.py` as training, so there is no train/serve skew.
