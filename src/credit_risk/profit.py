"""Profit-based decisioning.

For a loan of amount A, interest margin m and loss-given-default LGD:

    profit if repaid = m * A          profit if defaulted = -LGD * A
    E[profit] = (1 - PD) * m * A - PD * LGD * A

so a loan is worth approving when PD <= m / (m + LGD) (the break-even PD). With well calibrated
PDs that is the optimal cutoff; we also search for the cutoff that maximizes *realized* profit
on a validation set and report both, along with the F1-optimal cutoff and approve-all.

Convention used everywhere in the project: approve when PD <= threshold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve


def breakeven_pd(margin: float, lgd: float) -> float:
    return margin / (margin + lgd)


def approve_mask(pd_, threshold: float) -> np.ndarray:
    return np.asarray(pd_) <= threshold


def _per_loan(y, amount, margin, lgd) -> np.ndarray:
    y, amount = np.asarray(y, dtype=float), np.asarray(amount, dtype=float)
    return amount * ((1.0 - y) * margin - y * lgd)


def realized_profit(y, approve, amount, margin: float, lgd: float) -> float:
    """Profit actually earned on approved loans, using the observed outcomes."""
    return float(_per_loan(y, amount, margin, lgd)[np.asarray(approve, dtype=bool)].sum())


def expected_profit(pd_, approve, amount, margin: float, lgd: float) -> float:
    """Profit the model expects on approved loans, using the predicted PDs."""
    pd_, amount = np.asarray(pd_, dtype=float), np.asarray(amount, dtype=float)
    per_loan = amount * ((1.0 - pd_) * margin - pd_ * lgd)
    return float(per_loan[np.asarray(approve, dtype=bool)].sum())


def profit_curve(
    y, pd_, amount, margin: float, lgd: float, thresholds=None, grid_size: int = 200
) -> pd.DataFrame:
    """Realized / expected profit for every candidate threshold."""
    y, pd_, amount = (np.asarray(a, dtype=float) for a in (y, pd_, amount))
    if thresholds is None:
        thresholds = np.unique(np.quantile(pd_, np.linspace(0.0, 1.0, grid_size)))
    thresholds = np.asarray(thresholds, dtype=float)

    order = np.argsort(pd_, kind="stable")
    ps = pd_[order]
    cum_real = np.concatenate([[0.0], np.cumsum(_per_loan(y, amount, margin, lgd)[order])])
    cum_exp = np.concatenate(
        [[0.0], np.cumsum((amount * ((1.0 - pd_) * margin - pd_ * lgd))[order])]
    )
    cum_bad = np.concatenate([[0.0], np.cumsum(y[order])])
    k = np.searchsorted(ps, thresholds, side="right")  # number approved at each threshold
    n = len(pd_)
    return pd.DataFrame({
        "threshold": thresholds,
        "n_approved": k,
        "approval_rate": k / n,
        "realized_profit": cum_real[k],
        "expected_profit": cum_exp[k],
        "profit_per_applicant": cum_real[k] / n,
        "default_rate_approved": np.where(k > 0, cum_bad[k] / np.maximum(k, 1), np.nan),
    })


def best_threshold(y, pd_, amount, margin: float, lgd: float, grid_size: int = 300) -> float:
    """Threshold that maximizes realized profit on the given (validation) data."""
    curve = profit_curve(y, pd_, amount, margin, lgd, grid_size=grid_size)
    return float(curve.loc[curve["realized_profit"].idxmax(), "threshold"])


def f1_optimal_threshold(y, pd_) -> float:
    """PD cutoff that maximizes F1 for predicting default, expressed as an approve-if-<= rule."""
    precision, recall, thr = precision_recall_curve(y, pd_)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    decline_from = float(thr[int(np.argmax(f1))])  # predict default when pd >= decline_from
    return float(np.nextafter(decline_from, -np.inf))


def compare_policies(
    y, pd_, amount, margin: float, lgd: float, thresholds: dict[str, float]
) -> pd.DataFrame:
    """Evaluate named cutoffs on one dataset. 'approve_all' is always included."""
    y = np.asarray(y)
    pol = {"approve_all": float("inf"), **thresholds}
    n = len(y)
    rows = []
    for name, thr in pol.items():
        approve = approve_mask(pd_, thr)
        profit = realized_profit(y, approve, amount, margin, lgd)
        rows.append({
            "policy": name,
            "threshold": thr,
            "approval_rate": float(approve.mean()),
            "default_rate_approved": float(y[approve].mean()) if approve.any() else np.nan,
            "realized_profit": profit,
            "profit_per_applicant": profit / n,
        })
    out = pd.DataFrame(rows)
    base = float(out.loc[out["policy"] == "approve_all", "realized_profit"].iloc[0])
    out["uplift_vs_approve_all"] = out["realized_profit"] - base
    return out


def sensitivity_grid(
    fit: tuple, evaluate: tuple, margins, lgds, grid_size: int = 200
) -> pd.DataFrame:
    """How the optimal cutoff and profit move with the margin and LGD assumptions.

    `fit` and `evaluate` are (y, pd, amount) tuples: thresholds are chosen on `fit` and their
    realized profit is reported on `evaluate` (validation vs test), so numbers are not in-sample.
    """
    y_f, p_f, a_f = fit
    y_e, p_e, a_e = evaluate
    rows = []
    for m in margins:
        for lgd in lgds:
            be = breakeven_pd(m, lgd)
            best = best_threshold(y_f, p_f, a_f, m, lgd, grid_size)
            row = {"margin": m, "lgd": lgd, "breakeven_pd": be, "best_threshold": best}
            for name, thr in (("best", best), ("breakeven", be), ("approve_all", float("inf"))):
                approve = approve_mask(p_e, thr)
                row[f"profit_{name}"] = realized_profit(y_e, approve, a_e, m, lgd)
            row["approval_rate_best"] = float(approve_mask(p_e, best).mean())
            rows.append(row)
    return pd.DataFrame(rows)
