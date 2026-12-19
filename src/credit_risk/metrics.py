"""Discrimination, calibration and stability metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve


def auc(y, p) -> float:
    return float(roc_auc_score(y, p))


def gini(y, p) -> float:
    return 2.0 * auc(y, p) - 1.0


def ks_statistic(y, p) -> float:
    """Maximum separation between the score distributions of defaulters and repayers."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def brier(y, p) -> float:
    return float(brier_score_loss(y, p))


def logloss(y, p) -> float:
    return float(log_loss(y, np.clip(p, 1e-9, 1 - 1e-9)))


def reliability_table(y, p, n_bins: int = 10, strategy: str = "quantile") -> pd.DataFrame:
    """Mean predicted PD vs observed default rate per bin (the data behind a reliability plot)."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if strategy == "quantile":
        bins = pd.qcut(p, q=n_bins, labels=False, duplicates="drop")
    else:
        bins = pd.cut(p, bins=np.linspace(0.0, 1.0, n_bins + 1), labels=False, include_lowest=True)
    df = pd.DataFrame({"bin": bins, "y": y, "p": p}).dropna(subset=["bin"])
    table = df.groupby("bin").agg(n=("y", "size"), mean_pred=("p", "mean"), observed=("y", "mean"))
    return table.reset_index()


def expected_calibration_error(y, p, n_bins: int = 10, strategy: str = "quantile") -> float:
    """Weighted average gap between predicted and observed default rate across bins."""
    t = reliability_table(y, p, n_bins, strategy)
    return float(np.sum(t["n"] * (t["mean_pred"] - t["observed"]).abs()) / t["n"].sum())


def summarize(y, p) -> dict[str, float]:
    return {
        "auc": auc(y, p),
        "gini": gini(y, p),
        "ks": ks_statistic(y, p),
        "brier": brier(y, p),
        "logloss": logloss(y, p),
        "ece": expected_calibration_error(y, p),
        "mean_pd": float(np.mean(p)),
        "observed_rate": float(np.mean(y)),
    }


def metrics_table(y, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    """One row per model."""
    rows = {name: summarize(y, p) for name, p in preds.items()}
    return pd.DataFrame(rows).T.rename_axis("model").reset_index()


def psi(expected, actual, n_bins: int = 10, eps: float = 1e-6) -> float:
    """Population Stability Index of `actual` relative to `expected`.

    Rule of thumb: < 0.10 stable, 0.10 to 0.25 moderate shift, > 0.25 significant shift.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected, actual = expected[~np.isnan(expected)], actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return float("nan")
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, bins=edges)[0] / len(expected)
    a = np.histogram(actual, bins=edges)[0] / len(actual)
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))
