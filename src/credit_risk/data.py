"""Data loading, validation, splitting and synthetic data generation.

Everything here follows the Home Credit Default Risk schema
(https://www.kaggle.com/c/home-credit-default-risk). A synthetic generator with the same column
names is included so the whole pipeline and the test-suite run without the real data.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

TABLE_FILES = {
    "application": "application_train.csv",
    "bureau": "bureau.csv",
    "previous_application": "previous_application.csv",
    "installments_payments": "installments_payments.csv",
}

# Only the columns the aggregators need: keeps memory low on the 13M-row installments table.
TABLE_USECOLS = {
    "bureau": [
        "SK_ID_CURR", "SK_ID_BUREAU", "CREDIT_ACTIVE", "DAYS_CREDIT", "CREDIT_DAY_OVERDUE",
        "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM_OVERDUE",
    ],
    "previous_application": [
        "SK_ID_PREV", "SK_ID_CURR", "NAME_CONTRACT_STATUS", "AMT_APPLICATION", "AMT_CREDIT",
        "AMT_ANNUITY", "DAYS_DECISION",
    ],
    "installments_payments": [
        "SK_ID_PREV", "SK_ID_CURR", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT",
        "AMT_INSTALMENT", "AMT_PAYMENT",
    ],
}


# --------------------------------------------------------------------------- config
def load_config(
    config_path: str | Path = "configs/config.yaml",
    business_path: str | Path = "configs/business.yaml",
) -> dict[str, Any]:
    """Load and merge the two YAML config files into one dict."""
    cfg: dict[str, Any] = {}
    for path in (config_path, business_path):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path} (run from the repo root)")
        with path.open() as fh:
            cfg.update(yaml.safe_load(fh) or {})
    return cfg


# --------------------------------------------------------------------------- loading
def _read_csv(path: Path, usecols: list[str] | None, ids: pd.Index, chunksize: int = 1_000_000):
    """Read a large child table in chunks, keeping only rows of the applicants we use."""
    parts = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize):
        parts.append(chunk[chunk["SK_ID_CURR"].isin(ids)])
    return pd.concat(parts, ignore_index=True)


def load_tables(cfg: dict[str, Any], raw_dir: str | Path | None = None) -> dict[str, pd.DataFrame]:
    """Load application_train plus whichever optional child tables exist on disk."""
    raw_dir = Path(raw_dir or cfg["paths"]["raw_dir"])
    app_path = raw_dir / TABLE_FILES["application"]
    if not app_path.exists():
        raise FileNotFoundError(
            f"{app_path} not found. Download the Home Credit Default Risk data from Kaggle into "
            f"{raw_dir}/, or run `python scripts/train.py --synthetic` to try the pipeline."
        )
    id_col = cfg["data"]["id_col"]
    app = pd.read_csv(app_path, nrows=cfg["data"].get("nrows"))
    tables = {"application": app}
    ids = pd.Index(app[id_col])
    for name in cfg["features"]["use_tables"]:
        path = raw_dir / TABLE_FILES[name]
        if not path.exists():
            logger.warning("Optional table %s not found at %s; skipping its features", name, path)
            continue
        tables[name] = _read_csv(path, TABLE_USECOLS[name], ids)
        logger.info("Loaded %s: %d rows", name, len(tables[name]))
    return tables


# --------------------------------------------------------------------------- validation
def validate_application(
    df: pd.DataFrame, id_col: str = "SK_ID_CURR", target: str = "TARGET"
) -> dict[str, Any]:
    """Hard checks raise ValueError; soft issues are returned as warnings."""
    errors: list[str] = []
    warnings: list[str] = []

    required = [id_col, target, "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        errors.append(f"missing required columns: {missing}")
    else:
        if df[id_col].duplicated().any():
            errors.append(f"{id_col} has duplicate values")
        if df[target].isna().any():
            errors.append(f"{target} contains missing values")
        elif not set(df[target].unique()) <= {0, 1}:
            errors.append(f"{target} must be binary 0/1")
        for col in ("AMT_INCOME_TOTAL", "AMT_CREDIT"):
            n_bad = int((pd.to_numeric(df[col], errors="coerce") <= 0).sum())
            if n_bad:
                warnings.append(f"{n_bad} rows with non-positive {col}")
    if errors:
        raise ValueError("Application data validation failed: " + "; ".join(errors))

    rate = float(df[target].mean())
    if not 0.005 <= rate <= 0.5:
        warnings.append(f"default rate {rate:.3%} is outside the usual range")
    for w in warnings:
        logger.warning(w)
    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "default_rate": rate,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- splitting
def split_data(
    df: pd.DataFrame,
    target: str,
    test_size: float = 0.20,
    calibration_size: float = 0.15,
    valid_size: float = 0.15,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Stratified train / valid / calibration / test split. Sizes are fractions of the full data.

    Home Credit has no reliable application date, so a time-based split is not possible here;
    this limitation is documented in docs/model_card.md.
    """
    train_size = 1.0 - test_size - calibration_size - valid_size
    if min(test_size, calibration_size, valid_size) <= 0 or train_size < 0.2:
        raise ValueError("Invalid split sizes: each must be > 0 and train must keep at least 20%")

    rest, test = train_test_split(
        df, test_size=test_size, stratify=df[target], random_state=seed
    )
    rest, calib = train_test_split(
        rest, test_size=calibration_size / (1.0 - test_size), stratify=rest[target],
        random_state=seed + 1,
    )
    train, valid = train_test_split(
        rest, test_size=valid_size / (1.0 - test_size - calibration_size),
        stratify=rest[target], random_state=seed + 2,
    )
    return {"train": train, "valid": valid, "calib": calib, "test": test}


# --------------------------------------------------------------------------- synthetic data
def _calibrate_intercept(z: np.ndarray, target_rate: float) -> float:
    lo, hi = -20.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if (1.0 / (1.0 + np.exp(-(z + mid)))).mean() > target_rate:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def generate_synthetic(
    n_applicants: int = 20_000, seed: int = 42, default_rate: float = 0.08
) -> dict[str, pd.DataFrame]:
    """Generate fake data in the Home Credit schema (application + three child tables).

    Risk is driven by two latent variables (creditworthiness and a late-payment propensity)
    that leak into the application scores and the child tables, so aggregated features carry
    real signal. It is for demos and tests only: results say nothing about real credit data.
    """
    rng = np.random.default_rng(seed)
    n = n_applicants
    ids = np.arange(100_001, 100_001 + n)

    quality = rng.normal(size=n)
    delinq = rng.beta(1.0, 9.0, size=n)
    age = rng.uniform(21, 68, size=n)
    gender = rng.choice(["F", "M"], size=n, p=[0.65, 0.35])
    family = rng.choice(
        ["Married", "Single / not married", "Civil marriage", "Separated", "Widow"],
        size=n, p=[0.64, 0.15, 0.10, 0.06, 0.05],
    )
    income = np.exp(rng.normal(11.8, 0.5, size=n))
    credit = income * rng.uniform(0.8, 6.0, size=n)
    annuity = credit / rng.uniform(10, 40, size=n)
    goods = credit * rng.uniform(0.85, 1.0, size=n)
    ratio = credit / income

    def ext_score(loading: float) -> np.ndarray:
        return np.clip(0.5 + loading * 0.18 * quality + rng.normal(0, 0.12, n), 0.01, 0.99)

    ext1, ext2, ext3 = ext_score(1.0), ext_score(1.2), ext_score(0.9)
    ext1[rng.random(n) < 0.56] = np.nan
    ext3[rng.random(n) < 0.20] = np.nan

    employed_years = np.minimum(rng.exponential(6.0, n), age - 18)
    days_employed = -(employed_years * 365.25).round()
    pensioner = (age > 58) & (rng.random(n) < 0.6)
    days_employed[pensioner] = 365243  # Home Credit's sentinel for "not employed"

    education = rng.choice(
        ["Secondary / secondary special", "Higher education", "Incomplete higher",
         "Lower secondary"],
        size=n, p=[0.70, 0.22, 0.05, 0.03],
    )
    z = -1.0 * quality + 5.0 * delinq + 0.25 * (ratio - 3.5) + rng.normal(0, 0.5, n)
    z = z + _calibrate_intercept(z, default_rate)
    target = (rng.random(n) < 1.0 / (1.0 + np.exp(-z))).astype(int)

    application = pd.DataFrame({
        "SK_ID_CURR": ids,
        "TARGET": target,
        "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n, p=[0.9, 0.1]),
        "CODE_GENDER": gender,
        "FLAG_OWN_CAR": rng.choice(["Y", "N"], n, p=[0.34, 0.66]),
        "CNT_CHILDREN": rng.poisson(0.4, n),
        "CNT_FAM_MEMBERS": rng.poisson(1.0, n) + 1,
        "AMT_INCOME_TOTAL": income.round(2),
        "AMT_CREDIT": credit.round(2),
        "AMT_ANNUITY": annuity.round(2),
        "AMT_GOODS_PRICE": goods.round(2),
        "NAME_INCOME_TYPE": np.where(pensioner, "Pensioner", rng.choice(
            ["Working", "Commercial associate", "State servant"], n, p=[0.6, 0.3, 0.1])),
        "NAME_EDUCATION_TYPE": education,
        "NAME_FAMILY_STATUS": family,
        "DAYS_BIRTH": -(age * 365.25).round(),
        "DAYS_EMPLOYED": days_employed,
        "REGION_RATING_CLIENT": rng.choice([1, 2, 3], n, p=[0.12, 0.74, 0.14]),
        "EXT_SOURCE_1": ext1,
        "EXT_SOURCE_2": ext2,
        "EXT_SOURCE_3": ext3,
    })
    application.loc[rng.random(n) < 0.001, "AMT_ANNUITY"] = np.nan
    application.loc[rng.random(n) < 0.001, "AMT_GOODS_PRICE"] = np.nan

    # ---- bureau
    n_b = rng.poisson(3.0, n)
    ia = np.repeat(np.arange(n), n_b)
    m = len(ia)
    active = rng.random(m) < 0.4
    overdue = rng.random(m) < (0.02 + 0.5 * delinq[ia])
    credit_sum = np.exp(rng.normal(11.5, 1.0, m))
    bureau = pd.DataFrame({
        "SK_ID_CURR": ids[ia],
        "SK_ID_BUREAU": 5_000_000 + np.arange(m),
        "CREDIT_ACTIVE": np.where(active, "Active", "Closed"),
        "DAYS_CREDIT": -rng.integers(30, 2900, m),
        "CREDIT_DAY_OVERDUE": np.where(overdue, rng.integers(1, 120, m), 0),
        "AMT_CREDIT_SUM": credit_sum.round(2),
        "AMT_CREDIT_SUM_DEBT": np.where(active, credit_sum * rng.uniform(0.1, 0.9, m), 0).round(2),
        "AMT_CREDIT_SUM_OVERDUE": np.where(
            overdue, credit_sum * rng.uniform(0.001, 0.05, m), 0).round(2),
    })

    # ---- previous applications
    n_p = rng.poisson(2.0, n)
    ia = np.repeat(np.arange(n), n_p)
    m = len(ia)
    u = rng.random(m)
    p_refused = 0.08 + 0.6 * delinq[ia]
    status = np.where(
        u < p_refused, "Refused", np.where(u < p_refused + 0.15, "Canceled", "Approved"))
    amt_app = np.exp(rng.normal(11.0, 0.8, m))
    amt_credit = amt_app * rng.uniform(0.8, 1.1, m)
    previous = pd.DataFrame({
        "SK_ID_PREV": 2_000_000 + np.arange(m),
        "SK_ID_CURR": ids[ia],
        "NAME_CONTRACT_STATUS": status,
        "AMT_APPLICATION": amt_app.round(2),
        "AMT_CREDIT": amt_credit.round(2),
        "AMT_ANNUITY": (amt_credit / rng.uniform(8, 36, m)).round(2),
        "DAYS_DECISION": -rng.integers(10, 2800, m),
    })

    # ---- installments (only applicants with previous loans)
    n_i = np.where(n_p > 0, rng.poisson(10, n), 0)
    ia = np.repeat(np.arange(n), n_i)
    m = len(ia)
    late = rng.random(m) < np.minimum(2.0 * delinq[ia], 1.0)
    day_due = -rng.integers(5, 2800, m)
    delay = np.where(late, rng.integers(1, 60, m), -rng.integers(0, 6, m))
    amt_due = np.exp(rng.normal(9.5, 0.7, m))
    short = rng.random(m) < (0.05 + delinq[ia])
    installments = pd.DataFrame({
        "SK_ID_PREV": 3_000_000 + np.arange(m),
        "SK_ID_CURR": ids[ia],
        "DAYS_INSTALMENT": day_due,
        "DAYS_ENTRY_PAYMENT": day_due + delay,
        "AMT_INSTALMENT": amt_due.round(2),
        "AMT_PAYMENT": (amt_due * np.where(short, rng.uniform(0.3, 0.99, m), 1.0)).round(2),
    })

    return {
        "application": application,
        "bureau": bureau,
        "previous_application": previous,
        "installments_payments": installments,
    }


def write_synthetic(out_dir: str | Path, n_applicants: int = 30_000, seed: int = 42) -> Path:
    """Write synthetic tables to CSV under the same file names as the real dataset."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in generate_synthetic(n_applicants, seed).items():
        table.to_csv(out_dir / TABLE_FILES[name], index=False)
    logger.info("Wrote synthetic data (%d applicants) to %s", n_applicants, out_dir)
    return out_dir
