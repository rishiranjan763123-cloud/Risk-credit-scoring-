"""Explainability: SHAP-style contributions and adverse-action reason codes.

Local contributions come from LightGBM's built-in TreeSHAP (`pred_contrib=True`), which is the
same algorithm as `shap.TreeExplainer` but needs no extra dependency at serving time and avoids
version differences in the shap package's output shapes. The `shap` library is used only for the
optional beeswarm summary plot.

Contributions are in log-odds: positive values push the applicant towards default.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

logger = logging.getLogger(__name__)

# feature -> (reason code, text shown to the applicant). Wording describes a *risk factor*:
# it is only reported when the feature pushed the applicant's risk up.
REASON_DICT: dict[str, tuple[str, str]] = {
    **{f: ("R01", "Low score from external credit sources") for f in (
        "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EXT_SOURCE_MEAN", "EXT_SOURCE_MIN",
        "EXT_SOURCE_MAX", "EXT_SOURCE_PROD")},
    "AMT_CREDIT": ("R02", "Requested credit amount is high"),
    "CREDIT_INCOME_RATIO": ("R02", "Requested credit is high relative to income"),
    "AMT_ANNUITY": ("R03", "Repayment amount is high"),
    "ANNUITY_INCOME_RATIO": ("R03", "Repayment is high relative to income"),
    "ANNUITY_CREDIT_RATIO": ("R03", "Repayment is high relative to the loan size"),
    "BUREAU_DAY_OVERDUE_MAX": ("R04", "Past-due days on other credit accounts"),
    "BUREAU_OVERDUE_COUNT": ("R04", "Past-due days on other credit accounts"),
    "BUREAU_OVERDUE_RATIO": ("R04", "Past-due days on other credit accounts"),
    "BUREAU_OVERDUE_SUM": ("R04", "Overdue amounts on other credit accounts"),
    "BUREAU_DEBT_SUM": ("R05", "High outstanding debt on other credit accounts"),
    "BUREAU_DEBT_RATIO": ("R05", "High outstanding debt on other credit accounts"),
    "BUREAU_ACTIVE_COUNT": ("R06", "Number of active credit accounts"),
    "BUREAU_COUNT": ("R06", "Number of credit accounts on file"),
    "PREV_REFUSED_COUNT": ("R07", "Previous loan applications were refused"),
    "PREV_REFUSED_RATIO": ("R07", "Previous loan applications were refused"),
    "INST_DPD_MEAN": ("R08", "History of late installment payments"),
    "INST_DPD_MAX": ("R08", "History of late installment payments"),
    "INST_LATE_COUNT": ("R08", "History of late installment payments"),
    "INST_LATE_RATIO": ("R08", "History of late installment payments"),
    "INST_UNDERPAID_SUM": ("R09", "Installments paid short of the amount due"),
    "INST_PAYMENT_RATIO_MEAN": ("R09", "Installments paid short of the amount due"),
    "YEARS_EMPLOYED": ("R10", "Short employment history"),
    "DAYS_EMPLOYED": ("R10", "Short employment history"),
    "DAYS_EMPLOYED_ANOM": ("R10", "Employment status or history"),
    "NAME_INCOME_TYPE": ("R11", "Income source type"),
    "AMT_INCOME_TOTAL": ("R12", "Low stated income"),
    "INCOME_PER_FAMILY_MEMBER": ("R12", "Low income per family member"),
    "GOODS_CREDIT_RATIO": ("R13", "Loan is large relative to the value of goods financed"),
    "AMT_GOODS_PRICE": ("R13", "Value of goods financed"),
    "NAME_EDUCATION_TYPE": ("R14", "Education level"),
    "NAME_CONTRACT_TYPE": ("R15", "Type of loan requested"),
}


def humanize(feature: str) -> str:
    return feature.replace("_", " ").lower()


def reason_for(feature: str) -> tuple[str, str]:
    """Reason code and text for a feature, with a readable fallback for unmapped features."""
    if feature in REASON_DICT:
        return REASON_DICT[feature]
    return "R99", f"Unfavorable value of {humanize(feature)}"


def tree_contributions(model, X: pd.DataFrame) -> pd.DataFrame:
    """Per-feature TreeSHAP contributions in log-odds (rows: applicants, columns: features)."""
    booster = getattr(model, "booster_", model)
    raw = np.asarray(booster.predict(X, pred_contrib=True))
    return pd.DataFrame(raw[:, :-1], columns=list(X.columns), index=X.index)


def build_reason_codes(
    contrib: pd.DataFrame, X: pd.DataFrame, top_k: int = 4, min_contribution: float = 1e-4
) -> list[list[dict]]:
    """Top-k risk-increasing reasons per row, one entry per distinct reason code."""
    values = contrib.to_numpy()
    cols = list(contrib.columns)
    out: list[list[dict]] = []
    for i in range(len(contrib)):
        reasons: list[dict] = []
        seen: set[str] = set()
        for j in np.argsort(-values[i]):
            if values[i, j] < min_contribution or len(reasons) >= top_k:
                break
            feature = cols[j]
            value = X[feature].iloc[i]
            if pd.isna(value):
                # missing data is reported honestly instead of as an "unfavorable value"
                code, text = "R98", "Insufficient information available for some credit factors"
            else:
                code, text = reason_for(feature)
                value = value if isinstance(value, str) else float(value)
            if code in seen and code != "R99":
                continue  # several features can share a reason; report it once
            seen.add(code)
            if pd.isna(value):
                value = None
            reasons.append({
                "code": code,
                "reason": text,
                "feature": feature,
                "contribution": round(float(values[i, j]), 4),
                "value": value,
            })
        out.append(reasons)
    return out


def global_importance(contrib: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute contribution per feature."""
    imp = contrib.abs().mean().sort_values(ascending=False)
    return imp.rename("mean_abs_shap").rename_axis("feature").reset_index()


def shap_summary_plot(contrib: pd.DataFrame, X: pd.DataFrame, path: str | Path,
                      max_display: int = 20) -> str:
    """Beeswarm plot via the shap package when it works, otherwise a bar chart of mean |SHAP|.

    Returns which kind of plot was written ("beeswarm" or "bar").
    """
    path = Path(path)
    try:
        import shap

        numeric = X.apply(lambda s: s.cat.codes if isinstance(s.dtype, pd.CategoricalDtype) else s)
        shap.summary_plot(contrib.to_numpy(), numeric, feature_names=list(X.columns),
                          max_display=max_display, show=False)
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close("all")
        return "beeswarm"
    except Exception as exc:  # shap missing or incompatible: fall back to a plain bar chart
        logger.info("shap beeswarm unavailable (%s); writing bar chart", exc)
        plt.close("all")
    imp = global_importance(contrib).head(max_display).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(imp) + 1.5))
    ax.barh(imp["feature"], imp["mean_abs_shap"])
    ax.set_xlabel("Mean |SHAP value| (log-odds)")
    ax.set_title("Global feature importance")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return "bar"
