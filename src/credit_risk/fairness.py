"""Fairness audit and a simple mitigation experiment.

Event definitions (the "positive" class is *default*):
    decline  = predicted default (PD > threshold)
    TPR      = share of eventual defaulters that were declined
    FPR      = share of eventual repayers that were wrongly declined
    approval rate = 1 - decline rate

Protected attributes are never model inputs; they are used here only to measure outcomes.
Group-specific thresholds (the mitigation below) would be disparate treatment in many
jurisdictions, so they are a research experiment, not a recommendation.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from credit_risk import profit

logger = logging.getLogger(__name__)


def group_metrics(y, pd_, decline, groups: pd.Series) -> pd.DataFrame:
    """Per-group outcome table."""
    df = pd.DataFrame({
        "y": np.asarray(y, dtype=float),
        "pd": np.asarray(pd_, dtype=float),
        "decline": np.asarray(decline, dtype=float),
        "g": np.asarray(groups, dtype=object),
    })
    df = df[df["g"].notna()]
    df["g"] = df["g"].astype(str)
    rows = []
    for g, d in df.groupby("g", sort=True):
        rows.append({
            "group": g,
            "n": len(d),
            "share": len(d) / len(df),
            "observed_default_rate": d["y"].mean(),
            "mean_pd": d["pd"].mean(),
            "calibration_gap": d["pd"].mean() - d["y"].mean(),
            "approval_rate": 1.0 - d["decline"].mean(),
            "tpr": d.loc[d["y"] == 1, "decline"].mean() if (d["y"] == 1).any() else np.nan,
            "fpr": d.loc[d["y"] == 0, "decline"].mean() if (d["y"] == 0).any() else np.nan,
        })
    return pd.DataFrame(rows)


def summarize_attribute(
    table: pd.DataFrame, min_group_size: int, adverse_impact_min: float
) -> dict:
    """Gaps and the adverse impact ratio (lowest approval rate / highest) among large groups."""
    t = table[table["n"] >= min_group_size]
    if len(t) < 2:
        return {"n_groups": len(t), "adverse_impact_ratio": np.nan, "passes_four_fifths": None,
                "approval_rate_gap": np.nan, "tpr_gap": np.nan, "fpr_gap": np.nan,
                "lowest_approval_group": None}
    ratio = float(t["approval_rate"].min() / t["approval_rate"].max())
    return {
        "n_groups": len(t),
        "adverse_impact_ratio": ratio,
        "passes_four_fifths": bool(ratio >= adverse_impact_min),
        "approval_rate_gap": float(t["approval_rate"].max() - t["approval_rate"].min()),
        "tpr_gap": float(t["tpr"].max() - t["tpr"].min()),
        "fpr_gap": float(t["fpr"].max() - t["fpr"].min()),
        "lowest_approval_group": str(t.loc[t["approval_rate"].idxmin(), "group"]),
    }


def audit(
    y, pd_, threshold: float, sensitive: pd.DataFrame, min_group_size: int = 200,
    adverse_impact_min: float = 0.8,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Run the audit for every column of `sensitive`. Returns (tables per attribute, summary)."""
    decline = ~profit.approve_mask(pd_, threshold)
    tables, rows = {}, []
    for attr in sensitive.columns:
        table = group_metrics(y, pd_, decline, sensitive[attr])
        tables[attr] = table
        rows.append({"attribute": attr,
                     **summarize_attribute(table, min_group_size, adverse_impact_min)})
    return tables, pd.DataFrame(rows)


def proxy_check(
    X: pd.DataFrame, sensitive: pd.Series, min_group_size: int = 200, max_rows: int = 30_000,
    seed: int = 0,
) -> float:
    """How well do the *allowed* model features predict a sensitive attribute? (AUC)

    0.5 means no information leaks; values well above 0.5 mean the model can reconstruct the
    attribute from proxies even though it never sees it.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    s = sensitive.astype(object)
    counts = s.dropna().astype(str).value_counts()
    keep = counts[counts >= min_group_size].index
    mask = s.notna() & s.astype(str).isin(keep)
    Xs, ys = X.loc[mask.to_numpy()], s[mask].astype(str)
    if ys.nunique() < 2:
        return float("nan")
    if len(Xs) > max_rows:
        sample = np.random.default_rng(seed).choice(len(Xs), max_rows, replace=False)
        Xs, ys = Xs.iloc[sample], ys.iloc[sample]
    X_tr, X_te, y_tr, y_te = train_test_split(Xs, ys, test_size=0.3, stratify=ys,
                                              random_state=seed)
    clf = HistGradientBoostingClassifier(categorical_features="from_dtype", max_iter=100,
                                         random_state=seed).fit(X_tr, y_tr)
    proba = clf.predict_proba(X_te)
    if len(clf.classes_) == 2:
        return float(roc_auc_score(y_te == clf.classes_[1], proba[:, 1]))
    return float(roc_auc_score(y_te, proba, multi_class="ovr", average="macro",
                               labels=clf.classes_))


# --------------------------------------------------------------------------- mitigation
def fit_group_thresholds(
    pd_, groups: pd.Series, target_approval_rate: float, default_threshold: float,
    min_group_size: int = 200,
) -> dict[str, float]:
    """Per-group PD cutoffs that give every large group the same approval rate."""
    pd_ = np.asarray(pd_, dtype=float)
    g = np.asarray(groups, dtype=object)
    thresholds: dict[str, float] = {}
    for value in pd.unique(g[~pd.isna(g)]):
        mask = g == value
        thresholds[str(value)] = (
            float(np.quantile(pd_[mask], target_approval_rate))
            if mask.sum() >= min_group_size else float(default_threshold)
        )
    return thresholds


def apply_group_thresholds(pd_, groups: pd.Series, thresholds: dict[str, float],
                           default_threshold: float) -> np.ndarray:
    """Approve mask using each applicant's group cutoff."""
    cutoffs = pd.Series(np.asarray(groups, dtype=object)).map(
        lambda v: thresholds.get(str(v), default_threshold)).to_numpy(dtype=float)
    return np.asarray(pd_, dtype=float) <= cutoffs


def mitigation_report(
    y, pd_, amount, groups: pd.Series, baseline_threshold: float, margin: float, lgd: float,
    min_group_size: int = 200, adverse_impact_min: float = 0.8,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compare the single-threshold policy with equal-approval-rate group thresholds.

    Reports fairness gaps and the realized-profit cost of the mitigation.
    """
    pd_ = np.asarray(pd_, dtype=float)
    base_approve = profit.approve_mask(pd_, baseline_threshold)
    thresholds = fit_group_thresholds(pd_, groups, float(base_approve.mean()),
                                      baseline_threshold, min_group_size)
    mitigated = apply_group_thresholds(pd_, groups, thresholds, baseline_threshold)

    rows = []
    base_profit = profit.realized_profit(y, base_approve, amount, margin, lgd)
    for name, approve in (("single_threshold", base_approve), ("group_thresholds", mitigated)):
        table = group_metrics(y, pd_, ~approve, groups)
        s = summarize_attribute(table, min_group_size, adverse_impact_min)
        p = profit.realized_profit(y, approve, amount, margin, lgd)
        rows.append({
            "policy": name,
            "approval_rate": float(approve.mean()),
            "adverse_impact_ratio": s["adverse_impact_ratio"],
            "tpr_gap": s["tpr_gap"],
            "fpr_gap": s["fpr_gap"],
            "realized_profit": p,
            "profit_change_pct": (
                100.0 * (p - base_profit) / abs(base_profit) if base_profit else np.nan
            ),
        })
    return pd.DataFrame(rows), thresholds


def fairlearn_equalized_odds(y, pd_, groups: pd.Series, seed: int = 0) -> np.ndarray:
    """Optional: Fairlearn's ThresholdOptimizer (equalized odds). Returns a *decline* array.

    Randomized group-specific thresholding; research use only.
    """
    from fairlearn.postprocessing import ThresholdOptimizer

    class _PDEstimator:
        classes_ = np.array([0, 1])

        def fit(self, X, y=None):
            return self

        def predict_proba(self, X):
            p = np.asarray(X, dtype=float).reshape(-1)
            return np.column_stack([1.0 - p, p])

        def __sklearn_is_fitted__(self):
            return True

    X = pd.DataFrame({"pd": np.asarray(pd_, dtype=float)})
    opt = ThresholdOptimizer(
        estimator=_PDEstimator(), constraints="equalized_odds",
        objective="balanced_accuracy_score", predict_method="predict_proba", prefit=True,
    )
    sensitive = pd.Series(np.asarray(groups, dtype=object)).astype(str)
    opt.fit(X, np.asarray(y).astype(int), sensitive_features=sensitive)
    return np.asarray(opt.predict(X, sensitive_features=sensitive, random_state=seed)).astype(bool)
