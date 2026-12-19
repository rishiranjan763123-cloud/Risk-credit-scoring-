"""Interpretable baseline: WoE binning, Information Value and a points-based scorecard.

WoE = ln(%good / %bad), so a higher WoE means lower risk. A logistic regression on the WoE
features gives PD; the same model is rescaled to points (base score at base odds, `pdo` points
to double the odds), the format credit analysts are used to reading.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

OTHER = "__OTHER__"
MISSING = "__MISSING__"


@dataclass
class BinSpec:
    kind: str                       # "num" or "cat"
    woe_missing: float
    woe_other: float = 0.0
    edges: np.ndarray | None = None
    woe: np.ndarray | None = None   # numeric: one per bin
    cat_woe: dict | None = None     # categorical: category -> woe
    iv: float = 0.0
    table: pd.DataFrame | None = None


def _woe_iv(tot, bad, n_good, n_bad, smooth):
    tot, bad = np.asarray(tot, dtype=float), np.asarray(bad, dtype=float)
    good = tot - bad
    k = len(tot)
    pg = (good + smooth) / (n_good + smooth * k)
    pb = (bad + smooth) / (n_bad + smooth * k)
    woe = np.log(pg / pb)
    return woe, (pg - pb) * woe


def _merge(edges: list, tot: list, bad: list, i: int) -> None:
    """Merge bin i with bin i+1 (the edge between them disappears)."""
    tot[i] += tot.pop(i + 1)
    bad[i] += bad.pop(i + 1)
    edges.pop(i)


def _numeric_labels(edges) -> list[str]:
    if len(edges) == 0:
        return ["all"]
    labels = [f"< {edges[0]:.4g}"]
    labels += [f"[{lo:.4g}, {hi:.4g})" for lo, hi in zip(edges[:-1], edges[1:])]
    labels.append(f">= {edges[-1]:.4g}")
    return labels


class WoEBinner:
    """Fits WoE bins per column: quantile bins merged to a minimum size and (optionally) to a
    monotonic bad-rate trend for numeric columns; rare categories pooled for categoricals."""

    def __init__(self, max_bins=8, min_bin_fraction=0.05, monotonic=True, smoothing=0.5):
        self.max_bins = max_bins
        self.min_bin_fraction = min_bin_fraction
        self.monotonic = monotonic
        self.smoothing = smoothing

    # ---- fitting
    def fit(self, X: pd.DataFrame, y) -> "WoEBinner":
        y = np.asarray(y).astype(int)
        self.n_good_, self.n_bad_ = int((y == 0).sum()), int((y == 1).sum())
        self.columns_ = list(X.columns)
        self.specs_: dict[str, BinSpec] = {}
        for c in self.columns_:
            if pd.api.types.is_numeric_dtype(X[c]):
                spec = self._fit_numeric(X[c].to_numpy(dtype=float), y)
            else:
                spec = self._fit_categorical(X[c], y)
            self.specs_[c] = spec
        self.iv_ = pd.Series({c: s.iv for c, s in self.specs_.items()}, name="iv")
        return self

    def _finish(self, labels, tot, bad, tot_m, bad_m, kind, **extra):
        """Compute WoE/IV for all bins (+ missing bin) and build the summary table."""
        has_missing = tot_m > 0
        all_tot = list(tot) + ([tot_m] if has_missing else [])
        all_bad = list(bad) + ([bad_m] if has_missing else [])
        woe, iv = _woe_iv(all_tot, all_bad, self.n_good_, self.n_bad_, self.smoothing)
        nb = len(tot)
        names = list(labels) + ([MISSING] if has_missing else [])
        table = pd.DataFrame({
            "bin": names,
            "count": all_tot,
            "share": np.asarray(all_tot) / (self.n_good_ + self.n_bad_),
            "bad_rate": np.asarray(all_bad) / np.maximum(np.asarray(all_tot), 1),
            "woe": woe,
            "iv": iv,
        })
        return BinSpec(
            kind=kind, woe_missing=float(woe[nb]) if has_missing else 0.0,
            iv=float(iv.sum()), table=table, **extra,
        ), woe[:nb]

    def _fit_numeric(self, x: np.ndarray, y: np.ndarray) -> BinSpec:
        miss = np.isnan(x)
        xv, yv = x[~miss], y[~miss]
        tot_m, bad_m = int(miss.sum()), int(y[miss].sum())
        if len(xv) == 0 or np.nanmin(xv) == np.nanmax(xv):
            spec, _ = self._finish(["all"], [len(xv)], [int(yv.sum())], tot_m, bad_m, "num",
                                   edges=np.array([]))
            spec.woe = np.zeros(1)  # a constant column carries no information
            return spec

        edges = list(np.unique(np.quantile(xv, np.linspace(0, 1, self.max_bins + 1)[1:-1])))
        idx = np.searchsorted(edges, xv, side="right")
        nb = len(edges) + 1
        tot = np.bincount(idx, minlength=nb).astype(float).tolist()
        bad = np.bincount(idx, weights=yv, minlength=nb).tolist()

        min_count = max(int(self.min_bin_fraction * len(x)), 1)
        while len(tot) > 1 and min(tot) < min_count:
            i = int(np.argmin(tot))
            if i == 0:
                j = 0
            elif i == len(tot) - 1:
                j = i - 1
            else:
                j = i - 1 if tot[i - 1] <= tot[i + 1] else i
            _merge(edges, tot, bad, j)

        if self.monotonic:
            while len(tot) > 2:
                rate = np.asarray(bad) / np.asarray(tot)
                trend = 1.0 if rate[-1] >= rate[0] else -1.0
                violations = np.where(trend * np.diff(rate) < 0)[0]
                if len(violations) == 0:
                    break
                _merge(edges, tot, bad, int(violations[0]))

        spec, woe = self._finish(_numeric_labels(edges), tot, bad, tot_m, bad_m, "num",
                                 edges=np.asarray(edges))
        spec.woe = woe
        return spec

    def _fit_categorical(self, s: pd.Series, y: np.ndarray) -> BinSpec:
        vals = s.astype("object")
        miss = vals.isna().to_numpy()
        tot_m, bad_m = int(miss.sum()), int(y[miss].sum())
        stats = (
            pd.DataFrame({"v": vals[~miss].astype(str).to_numpy(), "y": y[~miss]})
            .groupby("v")["y"].agg(["count", "sum"])
        )
        min_count = max(int(self.min_bin_fraction * len(s)), 1)
        keep = stats[stats["count"] >= min_count]
        rare = stats[stats["count"] < min_count]
        cats = list(keep.index)
        tot, bad = keep["count"].tolist(), keep["sum"].tolist()
        labels = list(cats)
        if len(rare):
            tot.append(int(rare["count"].sum()))
            bad.append(int(rare["sum"].sum()))
            labels.append(OTHER)
        spec, woe = self._finish(labels, tot, bad, tot_m, bad_m, "cat")
        spec.cat_woe = dict(zip(cats, woe[: len(cats)]))
        spec.woe_other = float(woe[len(cats)]) if len(rare) else 0.0
        return spec

    # ---- transforming
    def _transform_col(self, s: pd.Series, spec: BinSpec) -> np.ndarray:
        if spec.kind == "num":
            x = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
            miss = np.isnan(x)
            idx = np.searchsorted(spec.edges, np.where(miss, 0.0, x), side="right")
            return np.where(miss, spec.woe_missing, spec.woe[idx])
        vals = s.astype("object")
        miss = vals.isna()
        mapped = vals.map(lambda v: spec.cat_woe.get(str(v), spec.woe_other))
        return np.where(miss, spec.woe_missing, mapped.to_numpy(dtype=float))

    def transform(self, X: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
        cols = columns or self.columns_
        return pd.DataFrame(
            {c: self._transform_col(X[c], self.specs_[c]) for c in cols}, index=X.index
        )


class Scorecard:
    """WoE + logistic regression scorecard with points scaling."""

    def __init__(
        self,
        max_bins: int = 8,
        min_bin_fraction: float = 0.05,
        monotonic: bool = True,
        min_iv: float = 0.02,
        max_features: int = 25,
        corr_threshold: float = 0.80,
        C: float = 0.5,
        base_score: float = 600.0,
        base_odds: float = 50.0,
        pdo: float = 20.0,
    ):
        self.max_bins = max_bins
        self.min_bin_fraction = min_bin_fraction
        self.monotonic = monotonic
        self.min_iv = min_iv
        self.max_features = max_features
        self.corr_threshold = corr_threshold
        self.C = C
        self.base_score = base_score
        self.base_odds = base_odds
        self.pdo = pdo

    def fit(self, X: pd.DataFrame, y) -> "Scorecard":
        y = np.asarray(y).astype(int)
        self.binner_ = WoEBinner(self.max_bins, self.min_bin_fraction, self.monotonic).fit(X, y)
        iv = self.binner_.iv_.sort_values(ascending=False)
        candidates = list(iv[iv >= self.min_iv].index)
        if not candidates:
            raise ValueError(f"No feature has IV >= {self.min_iv}; lower scorecard.min_iv")

        woe = self.binner_.transform(X, candidates)
        corr = woe.corr().abs()
        selected: list[str] = []
        for c in candidates:  # highest IV first; skip features highly correlated with a kept one
            if len(selected) >= self.max_features:
                break
            if all(corr.loc[c, s] < self.corr_threshold for s in selected):
                selected.append(c)

        while True:  # drop features with a positive coefficient (wrong sign for WoE) and refit
            lr = LogisticRegression(C=self.C, max_iter=2000)
            lr.fit(woe[selected], y)
            wrong = [f for f, b in zip(selected, lr.coef_[0]) if b > 0]
            if not wrong or len(wrong) == len(selected):
                break
            selected = [f for f in selected if f not in wrong]

        self.features_ = selected
        self.lr_ = lr
        self.factor_ = self.pdo / np.log(2.0)
        self.offset_ = self.base_score - self.factor_ * np.log(self.base_odds)
        return self

    # ---- prediction
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.lr_.predict_proba(self.binner_.transform(X, self.features_))[:, 1]

    def _points_from_woe(self, woe) -> np.ndarray:
        n = len(self.features_)
        beta, b0 = self.lr_.coef_[0], self.lr_.intercept_[0]
        return -self.factor_ * woe * beta + (self.offset_ - self.factor_ * b0) / n

    def points(self, X: pd.DataFrame) -> pd.DataFrame:
        """Points contributed by each feature for each row."""
        woe = self.binner_.transform(X, self.features_)
        return pd.DataFrame(self._points_from_woe(woe.to_numpy()), index=X.index,
                            columns=self.features_)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Total score (higher = safer)."""
        return self.points(X).sum(axis=1).to_numpy()

    def scorecard_table(self) -> pd.DataFrame:
        """Feature / bin / points table, the classic scorecard layout."""
        n = len(self.features_)
        const = (self.offset_ - self.factor_ * self.lr_.intercept_[0]) / n
        rows = []
        for f, beta in zip(self.features_, self.lr_.coef_[0]):
            t = self.binner_.specs_[f].table.copy()
            t["points"] = -self.factor_ * beta * t["woe"] + const
            t.insert(0, "feature", f)
            rows.append(t)
        out = pd.concat(rows, ignore_index=True)
        out["points"] = out["points"].round(1)
        return out
