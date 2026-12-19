# Evaluation report (test split)

## 1. Model comparison

| model | auc | gini | ks | brier | logloss | ece | mean_pd | observed_rate |
|---|---|---|---|---|---|---|---|---|
| WoE scorecard | 0.7503 | 0.5006 | 0.3740 | 0.0684 | 0.2486 | 0.0028 | 0.0804 | 0.0807 |
| LightGBM (raw) | 0.7742 | 0.5483 | 0.4115 | 0.0665 | 0.2406 | 0.0021 | 0.0800 | 0.0807 |
| LightGBM (calibrated) | 0.7742 | 0.5483 | 0.4115 | 0.0665 | 0.2406 | 0.0021 | 0.0800 | 0.0807 |

![ROC](figures/roc.png) ![Reliability](figures/reliability.png)

Calibration method selection (out-of-fold, calibration split):

| method | brier_oof | ece_oof | auc_oof |
|---|---|---|---|
| none | 0.0669 | 0.0022 | 0.7715 |
| platt | 0.0669 | 0.0022 | 0.7715 |
| isotonic | 0.0670 | 0.0018 | 0.7693 |

## 2. Profit-based decisioning

Assumptions: margin 12%, LGD 65%, break-even PD 0.156. These are placeholders, see `configs/business.yaml`. Chosen threshold (selected on the validation split): **0.1558**.

| policy | threshold | approval_rate | default_rate_approved | realized_profit | profit_per_applicant | uplift_vs_approve_all |
|---|---|---|---|---|---|---|
| approve_all | inf | 1.0000 | 0.0807 | 2,274,784,176 | 36986.5564 | 0.0000 |
| breakeven | 0.1558 | 0.8666 | 0.0529 | 2,627,753,725 | 42725.6187 | 352,969,549 |
| empirical | 0.1512 | 0.8602 | 0.0521 | 2,625,795,624 | 42693.7812 | 351,011,448 |
| f1_optimal | 0.1519 | 0.8613 | 0.0523 | 2,624,612,707 | 42674.5477 | 349,828,531 |

![Profit curve](figures/profit_curve.png)

Sensitivity of the cutoff to the profit assumptions (thresholds fitted on validation, profit measured on test):

| margin | lgd | breakeven_pd | best_threshold | profit_best | profit_breakeven | profit_approve_all | approval_rate_best |
|---|---|---|---|---|---|---|---|
| 0.0600 | 0.4500 | 0.1176 | 0.1210 | 1,127,680,218 | 1,126,877,507 | 790,472,374 | 0.8053 |
| 0.0600 | 0.5500 | 0.0984 | 0.0903 | 1,016,162,416 | 1,011,862,244 | 512,936,602 | 0.7205 |
| 0.0600 | 0.6500 | 0.0845 | 0.0903 | 912,853,796 | 909,836,593 | 235,400,831 | 0.7205 |
| 0.0600 | 0.7500 | 0.0741 | 0.0787 | 815,407,400 | 818,120,046 | -42,134,941 | 0.6745 |
| 0.0600 | 0.8500 | 0.0659 | 0.0636 | 731,435,537 | 730,754,005 | -319,670,712 | 0.5982 |
| 0.0900 | 0.4500 | 0.1667 | 0.1533 | 2,029,882,757 | 2,032,631,070 | 1,810,164,047 | 0.8631 |
| 0.0900 | 0.5500 | 0.1406 | 0.1380 | 1,869,474,272 | 1,870,746,865 | 1,532,628,275 | 0.8383 |
| 0.0900 | 0.6500 | 0.1216 | 0.1210 | 1,725,711,632 | 1,725,455,379 | 1,255,092,504 | 0.8053 |
| 0.0900 | 0.7500 | 0.1071 | 0.1166 | 1,586,698,904 | 1,609,103,451 | 977,556,732 | 0.7958 |
| 0.0900 | 0.8500 | 0.0957 | 0.0903 | 1,498,416,468 | 1,499,177,741 | 700,020,960 | 0.7205 |
| 0.1200 | 0.4500 | 0.2105 | 0.2250 | 2,981,363,891 | 2,985,919,308 | 2,829,855,720 | 0.9316 |
| 0.1200 | 0.5500 | 0.1791 | 0.1533 | 2,788,240,192 | 2,790,892,048 | 2,552,319,948 | 0.8631 |
| 0.1200 | 0.6500 | 0.1558 | 0.1502 | 2,627,658,094 | 2,627,753,725 | 2,274,784,176 | 0.8586 |
| 0.1200 | 0.7500 | 0.1379 | 0.1380 | 2,467,401,023 | 2,467,819,048 | 1,997,248,405 | 0.8383 |
| 0.1200 | 0.8500 | 0.1237 | 0.1210 | 2,323,743,046 | 2,326,092,916 | 1,719,712,633 | 0.8053 |
| 0.1500 | 0.4500 | 0.2500 | 0.2869 | 3,950,706,012 | 3,959,780,893 | 3,849,547,392 | 0.9619 |
| 0.1500 | 0.5500 | 0.2143 | 0.2250 | 3,752,522,621 | 3,758,159,932 | 3,572,011,621 | 0.9316 |
| 0.1500 | 0.6500 | 0.1875 | 0.1862 | 3,556,739,995 | 3,559,286,700 | 3,294,475,849 | 0.9009 |
| 0.1500 | 0.7500 | 0.1667 | 0.1533 | 3,383,137,928 | 3,387,718,450 | 3,016,940,078 | 0.8631 |
| 0.1500 | 0.8500 | 0.1500 | 0.1380 | 3,216,715,815 | 3,223,285,617 | 2,739,404,306 | 0.8383 |
| 0.2000 | 0.4500 | 0.3077 | 0.3397 | 5,605,116,458 | 5,614,114,364 | 5,549,033,514 | 0.9766 |
| 0.2000 | 0.5500 | 0.2667 | 0.2869 | 5,383,632,596 | 5,391,009,609 | 5,271,497,742 | 0.9619 |
| 0.2000 | 0.6500 | 0.2353 | 0.2325 | 5,176,697,750 | 5,176,573,561 | 4,993,961,971 | 0.9361 |
| 0.2000 | 0.7500 | 0.2105 | 0.2250 | 4,968,939,819 | 4,976,532,180 | 4,716,426,199 | 0.9316 |
| 0.2000 | 0.8500 | 0.1905 | 0.1862 | 4,773,297,589 | 4,780,893,978 | 4,438,890,428 | 0.9009 |

## 3. Fairness audit

Sensitive attributes are not model inputs. The adverse impact ratio is the lowest group approval rate divided by the highest; below 0.80 fails the four-fifths guideline.

| attribute | n_groups | adverse_impact_ratio | passes_four_fifths | approval_rate_gap | tpr_gap | fpr_gap | lowest_approval_group |
|---|---|---|---|---|---|---|---|
| CODE_GENDER | 2 | 0.9236 | True | 0.0680 | 0.1157 | 0.0522 | M |
| AGE_BAND | 5 | 0.7193 | False | 0.2662 | 0.4284 | 0.2321 | <25 |
| NAME_FAMILY_STATUS | 5 | 0.8922 | True | 0.1001 | 0.1889 | 0.0816 | Single / not married |

![Approval rates](figures/fairness_approval_rates.png)

**CODE_GENDER**

| group | n | share | observed_default_rate | mean_pd | calibration_gap | approval_rate | tpr | fpr |
|---|---|---|---|---|---|---|---|---|
| F | 40561 | 0.6595 | 0.0699 | 0.0728 | 0.0028 | 0.8897 | 0.3822 | 0.0898 |
| M | 20940 | 0.3405 | 0.1017 | 0.0939 | -0.0078 | 0.8218 | 0.4979 | 0.1420 |
| XNA | 2 | 0.0000 | 0.0000 | 0.1755 | 0.1755 | 0.5000 |  | 0.5000 |

**AGE_BAND**

| group | n | share | observed_default_rate | mean_pd | calibration_gap | approval_rate | tpr | fpr |
|---|---|---|---|---|---|---|---|---|
| 25-34 | 14368 | 0.2336 | 0.1053 | 0.1056 | 0.0003 | 0.7874 | 0.5426 | 0.1738 |
| 35-44 | 16889 | 0.2746 | 0.0828 | 0.0780 | -0.0049 | 0.8713 | 0.4153 | 0.1028 |
| 45-54 | 14039 | 0.2283 | 0.0734 | 0.0719 | -0.0015 | 0.8928 | 0.3874 | 0.0850 |
| 55+ | 13815 | 0.2246 | 0.0538 | 0.0538 | 0.0000 | 0.9485 | 0.2180 | 0.0421 |
| <25 | 2392 | 0.0389 | 0.1171 | 0.1379 | 0.0209 | 0.6823 | 0.6464 | 0.2741 |

**NAME_FAMILY_STATUS**

| group | n | share | observed_default_rate | mean_pd | calibration_gap | approval_rate | tpr | fpr |
|---|---|---|---|---|---|---|---|---|
| Civil marriage | 5963 | 0.0970 | 0.0966 | 0.0904 | -0.0062 | 0.8388 | 0.4635 | 0.1288 |
| Married | 39279 | 0.6387 | 0.0766 | 0.0774 | 0.0007 | 0.8731 | 0.4226 | 0.1024 |
| Separated | 3930 | 0.0639 | 0.0903 | 0.0759 | -0.0144 | 0.8802 | 0.4056 | 0.0915 |
| Single / not married | 9085 | 0.1477 | 0.0926 | 0.0926 | 0.0001 | 0.8287 | 0.4839 | 0.1394 |
| Widow | 3246 | 0.0528 | 0.0564 | 0.0616 | 0.0052 | 0.9288 | 0.2951 | 0.0578 |

Proxy check (AUC of predicting the attribute from the allowed features; 0.5 = no leakage):

| attribute | proxy_auc |
|---|---|
| CODE_GENDER | 0.8933 |
| AGE_BAND | 0.9432 |
| NAME_FAMILY_STATUS | 0.8976 |

## 4. Mitigation experiment on `CODE_GENDER`

Group thresholds equalize approval rates; they would be disparate treatment in many jurisdictions, so this only quantifies the fairness/profit trade-off.

| policy | approval_rate | adverse_impact_ratio | tpr_gap | fpr_gap | realized_profit | profit_change_pct |
|---|---|---|---|---|---|---|
| single_threshold | 0.8666 | 0.9236 | 0.1157 | 0.0522 | 2,627,753,725 | 0.0000 |
| group_thresholds | 0.8666 | 1.0000 | 0.0244 | 0.0088 | 2,613,157,774 | -0.5555 |

Group thresholds: M: 0.1883, F: 0.1397, XNA: 0.1558

## 5. Explainability

Global importance (beeswarm plot):

![SHAP](figures/shap_summary.png)

| feature | mean_abs_shap |
|---|---|
| EXT_SOURCE_MEAN | 0.3619 |
| GOODS_CREDIT_RATIO | 0.1111 |
| ANNUITY_CREDIT_RATIO | 0.1101 |
| PREV_APP_CREDIT_RATIO | 0.1037 |
| ORGANIZATION_TYPE | 0.0936 |
| EXT_SOURCE_MAX | 0.0935 |
| EXT_SOURCE_MIN | 0.0838 |
| EXT_SOURCE_1 | 0.0779 |
| INST_LATE_RATIO | 0.0771 |
| BUREAU_DEBT_RATIO | 0.0759 |
| OWN_CAR_AGE | 0.0682 |
| OCCUPATION_TYPE | 0.0681 |
| NAME_EDUCATION_TYPE | 0.0639 |
| EXT_SOURCE_3 | 0.0601 |
| AMT_ANNUITY | 0.0585 |

Reason codes for the three highest-risk test applicants:

- Applicant 156227 (PD 0.860): R01 Low score from external credit sources; R04 Overdue amounts on other credit accounts; R99 Unfavorable value of days id publish; R06 Number of active credit accounts
- Applicant 164614 (PD 0.819): R01 Low score from external credit sources; R04 Overdue amounts on other credit accounts; R05 High outstanding debt on other credit accounts; R13 Loan is large relative to the value of goods financed
- Applicant 241788 (PD 0.773): R04 Overdue amounts on other credit accounts; R01 Low score from external credit sources; R07 Previous loan applications were refused; R05 High outstanding debt on other credit accounts

## 6. Drift monitoring demo

PSI < 0.10 stable, 0.10 to 0.25 moderate, > 0.25 significant.

| scenario | pd_psi | approval_rate |
|---|---|---|
| test vs valid (no shift) | 0.0005 | 0.8666 |
| external scores x 0.85 | 0.0027 | 0.8603 |

| feature | psi_valid_vs_test |
|---|---|
| EXT_SOURCE_MEAN | 0.0004 |
| ORGANIZATION_TYPE |  |
| EXT_SOURCE_MIN | 0.0005 |
| EXT_SOURCE_MAX | 0.0004 |
| ANNUITY_CREDIT_RATIO | 0.0005 |
| EXT_SOURCE_3 | 0.0005 |
| GOODS_CREDIT_RATIO | 0.0002 |
| BUREAU_DAYS_CREDIT_MAX | 0.0007 |
| PREV_APP_CREDIT_RATIO | 0.0002 |
| BUREAU_DEBT_RATIO | 0.0002 |
