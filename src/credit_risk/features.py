"""Feature engineering shared by training and serving.

`add_engineered_features` and `make_matrix` are the only feature code the API runs, and they
are the same functions the training script uses, which avoids train/serve skew.

Sensitive attributes (gender, family status, age) stay in the frame for the fairness audit but
are excluded from the model matrix by `get_feature_columns`.
"""
from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

EXT_COLS = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
DAYS_EMPLOYED_SENTINEL = 365243  # Home Credit marks "not employed" with this value
AGE_BINS = [0, 25, 35, 45, 55, 200]
AGE_LABELS = ["<25", "25-34", "35-44", "45-54", "55+"]

# Raw application columns that `add_engineered_features` reads. The API uses this to tell
# callers which of their inputs were ignored.
ENGINEERING_INPUTS = frozenset([
    "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "CNT_FAM_MEMBERS",
    "DAYS_EMPLOYED", *EXT_COLS,
])


# --------------------------------------------------------------------------- helpers
def _col(df: pd.DataFrame, name: str) -> pd.Series:
    """Numeric column or an all-NaN series when the column is absent (partial API requests)."""
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").astype("float64")
    return pd.Series(np.nan, index=df.index, dtype="float64")


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    out = a / b.where(b != 0)
    return out.replace([np.inf, -np.inf], np.nan)


def _require(df: pd.DataFrame, cols: list[str], table: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Table '{table}' is missing required columns: {missing}")


# --------------------------------------------------------------------------- application level
def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ratios and cleaned fields computed from raw application columns. Call once on raw data."""
    out = df.copy()
    if "YEARS_EMPLOYED" in out.columns:  # already engineered
        return out

    income, credit = _col(out, "AMT_INCOME_TOTAL"), _col(out, "AMT_CREDIT")
    annuity, goods = _col(out, "AMT_ANNUITY"), _col(out, "AMT_GOODS_PRICE")
    out["CREDIT_INCOME_RATIO"] = _safe_div(credit, income)
    out["ANNUITY_INCOME_RATIO"] = _safe_div(annuity, income)
    out["ANNUITY_CREDIT_RATIO"] = _safe_div(annuity, credit)  # roughly 1 / loan term
    out["GOODS_CREDIT_RATIO"] = _safe_div(goods, credit)
    out["INCOME_PER_FAMILY_MEMBER"] = _safe_div(income, _col(out, "CNT_FAM_MEMBERS"))

    days_emp = _col(out, "DAYS_EMPLOYED")
    anomaly = days_emp == DAYS_EMPLOYED_SENTINEL
    days_emp = days_emp.mask(anomaly)
    out["DAYS_EMPLOYED"] = days_emp
    out["DAYS_EMPLOYED_ANOM"] = anomaly.astype(int)
    out["YEARS_EMPLOYED"] = -days_emp / 365.25

    ext = pd.concat([_col(out, c) for c in EXT_COLS], axis=1)
    out["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
    out["EXT_SOURCE_MIN"] = ext.min(axis=1)
    out["EXT_SOURCE_MAX"] = ext.max(axis=1)
    out["EXT_SOURCE_PROD"] = ext.prod(axis=1, skipna=True, min_count=1)
    return out


def add_sensitive_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Derive AGE_YEARS / AGE_BAND for the fairness audit. Never used as model inputs."""
    out = df.copy()
    if "DAYS_BIRTH" in out.columns:
        out["AGE_YEARS"] = -_col(out, "DAYS_BIRTH") / 365.25
        out["AGE_BAND"] = pd.cut(
            out["AGE_YEARS"], bins=AGE_BINS, labels=AGE_LABELS, right=False
        ).astype("object")
    return out


# --------------------------------------------------------------------------- child tables
def aggregate_bureau(bureau: pd.DataFrame, id_col: str = "SK_ID_CURR") -> pd.DataFrame:
    _require(bureau, ["SK_ID_BUREAU", "CREDIT_ACTIVE", "CREDIT_DAY_OVERDUE", "DAYS_CREDIT",
                      "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM_OVERDUE"], "bureau")
    b = bureau.copy()
    b["_active"] = (b["CREDIT_ACTIVE"] == "Active").astype(int)
    b["_overdue"] = (b["CREDIT_DAY_OVERDUE"].fillna(0) > 0).astype(int)
    agg = b.groupby(id_col).agg(
        BUREAU_COUNT=("SK_ID_BUREAU", "count"),
        BUREAU_ACTIVE_COUNT=("_active", "sum"),
        BUREAU_OVERDUE_COUNT=("_overdue", "sum"),
        BUREAU_DAY_OVERDUE_MAX=("CREDIT_DAY_OVERDUE", "max"),
        BUREAU_DAYS_CREDIT_MIN=("DAYS_CREDIT", "min"),
        BUREAU_DAYS_CREDIT_MAX=("DAYS_CREDIT", "max"),
        BUREAU_CREDIT_SUM=("AMT_CREDIT_SUM", "sum"),
        BUREAU_CREDIT_SUM_MEAN=("AMT_CREDIT_SUM", "mean"),
        BUREAU_DEBT_SUM=("AMT_CREDIT_SUM_DEBT", "sum"),
        BUREAU_OVERDUE_SUM=("AMT_CREDIT_SUM_OVERDUE", "sum"),
    )
    agg["BUREAU_DEBT_RATIO"] = _safe_div(agg["BUREAU_DEBT_SUM"], agg["BUREAU_CREDIT_SUM"])
    agg["BUREAU_OVERDUE_RATIO"] = _safe_div(agg["BUREAU_OVERDUE_COUNT"], agg["BUREAU_COUNT"])
    return agg


def aggregate_previous(prev: pd.DataFrame, id_col: str = "SK_ID_CURR") -> pd.DataFrame:
    _require(prev, ["SK_ID_PREV", "NAME_CONTRACT_STATUS", "AMT_APPLICATION", "AMT_CREDIT",
                    "DAYS_DECISION"], "previous_application")
    p = prev.copy()
    p["_refused"] = (p["NAME_CONTRACT_STATUS"] == "Refused").astype(int)
    p["_approved"] = (p["NAME_CONTRACT_STATUS"] == "Approved").astype(int)
    agg = p.groupby(id_col).agg(
        PREV_COUNT=("SK_ID_PREV", "count"),
        PREV_REFUSED_COUNT=("_refused", "sum"),
        PREV_APPROVED_COUNT=("_approved", "sum"),
        PREV_AMT_APPLICATION_MEAN=("AMT_APPLICATION", "mean"),
        PREV_AMT_CREDIT_MEAN=("AMT_CREDIT", "mean"),
        PREV_DAYS_DECISION_MAX=("DAYS_DECISION", "max"),  # most recent decision
    )
    agg["PREV_REFUSED_RATIO"] = _safe_div(agg["PREV_REFUSED_COUNT"], agg["PREV_COUNT"])
    agg["PREV_APP_CREDIT_RATIO"] = _safe_div(
        agg["PREV_AMT_CREDIT_MEAN"], agg["PREV_AMT_APPLICATION_MEAN"]
    )
    return agg


def aggregate_installments(inst: pd.DataFrame, id_col: str = "SK_ID_CURR") -> pd.DataFrame:
    _require(inst, ["SK_ID_PREV", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT",
                    "AMT_PAYMENT"], "installments_payments")
    i = inst[[id_col, "SK_ID_PREV", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT",
              "AMT_INSTALMENT", "AMT_PAYMENT"]].copy()
    i["_dpd"] = (i["DAYS_ENTRY_PAYMENT"] - i["DAYS_INSTALMENT"]).clip(lower=0)
    i["_late"] = (i["_dpd"] > 0).astype(int)
    i["_pay_ratio"] = _safe_div(i["AMT_PAYMENT"], i["AMT_INSTALMENT"])
    i["_underpaid"] = (i["AMT_INSTALMENT"] - i["AMT_PAYMENT"]).clip(lower=0)
    agg = i.groupby(id_col).agg(
        INST_COUNT=("SK_ID_PREV", "count"),
        INST_DPD_MEAN=("_dpd", "mean"),
        INST_DPD_MAX=("_dpd", "max"),
        INST_LATE_COUNT=("_late", "sum"),
        INST_PAYMENT_RATIO_MEAN=("_pay_ratio", "mean"),
        INST_UNDERPAID_SUM=("_underpaid", "sum"),
    )
    agg["INST_LATE_RATIO"] = _safe_div(agg["INST_LATE_COUNT"], agg["INST_COUNT"])
    return agg


_AGGREGATORS = {
    "bureau": aggregate_bureau,
    "previous_application": aggregate_previous,
    "installments_payments": aggregate_installments,
}


def build_features(tables: dict[str, pd.DataFrame], id_col: str = "SK_ID_CURR") -> pd.DataFrame:
    """Application table + engineered ratios + aggregates of whichever child tables exist."""
    base = add_engineered_features(tables["application"])
    base = add_sensitive_columns(base)
    for name, func in _AGGREGATORS.items():
        if name not in tables:
            continue
        agg = func(tables[name], id_col)
        aligned = agg.reindex(base[id_col].to_numpy())
        aligned.index = base.index
        count_cols = [c for c in aligned.columns if c.endswith("_COUNT")]
        aligned[count_cols] = aligned[count_cols].fillna(0)  # no records means zero records
        base = pd.concat([base, aligned], axis=1)
        logger.info("Added %d features from %s", agg.shape[1], name)
    return base


# --------------------------------------------------------------------------- model matrix
def get_feature_columns(
    df: pd.DataFrame,
    id_col: str,
    target: str,
    sensitive: list[str],
    extra_exclude: list[str] | tuple = (),
) -> list[str]:
    """Model input columns: everything except id, target, sensitive attributes and constants."""
    drop = {id_col, target, *sensitive, *extra_exclude}
    cols = [c for c in df.columns if c not in drop and df[c].nunique(dropna=True) > 1]
    bad = [c for c in cols if re.search(r'[\[\]{}:",]', c)]
    if bad:  # LightGBM rejects these characters in feature names
        raise ValueError(f"Unsupported characters in feature names: {bad}")
    return cols


def fit_categories(df: pd.DataFrame, cols: list[str]) -> dict[str, list[str]]:
    """Category levels (learned on the training split) for every non-numeric feature."""
    cats: dict[str, list[str]] = {}
    for c in cols:
        if not pd.api.types.is_numeric_dtype(df[c]):
            cats[c] = sorted(df[c].dropna().astype(str).unique().tolist())
    return cats


def make_matrix(
    df: pd.DataFrame, feature_cols: list[str], cat_categories: dict[str, list[str]]
) -> pd.DataFrame:
    """Build the model matrix: fixed column order, float numerics, fixed categorical levels.

    Missing columns become NaN and unseen category levels become NaN, so a partial or
    slightly different API payload never changes the matrix layout.
    """
    out: dict[str, pd.Series | pd.Categorical] = {}
    for c in feature_cols:
        s = df[c] if c in df.columns else pd.Series(np.nan, index=df.index)
        if c in cat_categories:
            vals = s.map(lambda v: v if pd.isna(v) else str(v))
            out[c] = pd.Categorical(vals, categories=cat_categories[c])
        else:
            num = pd.to_numeric(s, errors="coerce").astype("float64")
            out[c] = num.replace([np.inf, -np.inf], np.nan)
    return pd.DataFrame(out, index=df.index)
