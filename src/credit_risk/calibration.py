"""Probability calibration: make predicted PDs behave like real default frequencies."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from credit_risk import metrics  # noqa: E402

logger = logging.getLogger(__name__)
EPS = 1e-5


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


class Calibrator:
    """Maps raw model scores to calibrated PDs. method: isotonic | platt | none."""

    def __init__(self, method: str = "isotonic"):
        if method not in {"isotonic", "platt", "none"}:
            raise ValueError(f"Unknown calibration method: {method}")
        self.method = method

    def fit(self, p, y) -> "Calibrator":
        p, y = np.asarray(p, dtype=float), np.asarray(y).astype(int)
        if self.method == "isotonic":
            self.model_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            self.model_.fit(p, y)
        elif self.method == "platt":
            self.model_ = LogisticRegression(C=1e6, max_iter=1000)
            self.model_.fit(_logit(p).reshape(-1, 1), y)
        return self

    def predict(self, p) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if self.method == "isotonic":
            out = self.model_.predict(p)
        elif self.method == "platt":
            out = self.model_.predict_proba(_logit(p).reshape(-1, 1))[:, 1]
        else:
            out = p
        return np.clip(out, EPS, 1 - EPS)  # PDs are never exactly 0 or 1


def select_calibrator(
    p, y, methods: list[str] | tuple = ("isotonic", "platt"), cv_folds: int = 5, seed: int = 42
) -> tuple[Calibrator, pd.DataFrame]:
    """Choose the method with the lowest out-of-fold Brier score on the calibration set.

    "none" is always a candidate, so we only calibrate when it actually helps.
    """
    p, y = np.asarray(p, dtype=float), np.asarray(y).astype(int)
    candidates = ["none", *[m for m in methods if m != "none"]]
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    rows = []
    for method in candidates:
        oof = np.zeros(len(p))
        for tr, te in skf.split(p, y):
            oof[te] = Calibrator(method).fit(p[tr], y[tr]).predict(p[te])
        rows.append({
            "method": method,
            "brier_oof": metrics.brier(y, oof),
            "ece_oof": metrics.expected_calibration_error(y, oof),
            "auc_oof": metrics.auc(y, oof),
        })
    table = pd.DataFrame(rows).sort_values("brier_oof").reset_index(drop=True)
    best = str(table.loc[0, "method"])
    logger.info("Calibration: selected %s", best)
    return Calibrator(best).fit(p, y), table


def plot_reliability(
    curves: dict[str, tuple[np.ndarray, np.ndarray]], path: str | Path, n_bins: int = 10
) -> None:
    """Reliability diagram: predicted PD vs observed default rate, one line per model."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    hi = 0.0
    for name, (y, p) in curves.items():
        t = metrics.reliability_table(y, p, n_bins=n_bins)
        ax.plot(t["mean_pred"], t["observed"], marker="o", label=name)
        hi = max(hi, float(t[["mean_pred", "observed"]].to_numpy().max()))
    hi = max(hi * 1.05, 0.05)
    ax.plot([0, hi], [0, hi], "k--", lw=1, label="perfect calibration")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel("Mean predicted PD")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Reliability diagram (quantile bins)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
