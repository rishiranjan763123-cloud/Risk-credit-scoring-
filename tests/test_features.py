"""Data loading, validation, splitting and feature engineering."""
import numpy as np
import pandas as pd
import pytest

from credit_risk import data, features

SENSITIVE = ["CODE_GENDER", "NAME_FAMILY_STATUS", "DAYS_BIRTH", "AGE_YEARS", "AGE_BAND"]


@pytest.fixture(scope="module")
def tables():
    return data.generate_synthetic(4000, seed=7)


@pytest.fixture(scope="module")
def frame(tables):
    return features.build_features(tables)


def test_engineered_ratios_and_employment_sentinel():
    raw = pd.DataFrame({
        "AMT_INCOME_TOTAL": [100_000.0, 0.0], "AMT_CREDIT": [300_000.0, 50_000.0],
        "AMT_ANNUITY": [15_000.0, 1_000.0], "DAYS_EMPLOYED": [-730.0, 365243.0],
        "EXT_SOURCE_1": [0.2, np.nan], "EXT_SOURCE_2": [0.4, np.nan],
    })
    out = features.add_engineered_features(raw)
    assert out.loc[0, "CREDIT_INCOME_RATIO"] == pytest.approx(3.0)
    assert out.loc[0, "ANNUITY_INCOME_RATIO"] == pytest.approx(0.15)
    assert np.isnan(out.loc[1, "CREDIT_INCOME_RATIO"])        # division by zero -> NaN, not inf
    assert out.loc[1, "DAYS_EMPLOYED_ANOM"] == 1 and np.isnan(out.loc[1, "YEARS_EMPLOYED"])
    assert out.loc[0, "YEARS_EMPLOYED"] == pytest.approx(730 / 365.25)
    assert out.loc[0, "EXT_SOURCE_MEAN"] == pytest.approx(0.3)
    assert np.isnan(out.loc[1, "EXT_SOURCE_MEAN"])


def test_engineering_is_idempotent_and_does_not_mutate_input():
    raw = pd.DataFrame({"AMT_INCOME_TOTAL": [1e5], "AMT_CREDIT": [2e5], "DAYS_EMPLOYED": [365243]})
    once = features.add_engineered_features(raw)
    twice = features.add_engineered_features(once)
    assert "YEARS_EMPLOYED" not in raw.columns
    assert twice["DAYS_EMPLOYED_ANOM"].iloc[0] == 1
    pd.testing.assert_frame_equal(once, twice)


def test_aggregates_are_one_row_per_applicant(tables):
    for func, name in ((features.aggregate_bureau, "bureau"),
                       (features.aggregate_previous, "previous_application"),
                       (features.aggregate_installments, "installments_payments")):
        agg = func(tables[name])
        assert agg.index.is_unique
        assert set(agg.index) <= set(tables["application"]["SK_ID_CURR"])


def test_applicants_without_records_get_zero_counts(frame):
    assert frame["BUREAU_COUNT"].notna().all() and frame["INST_COUNT"].notna().all()
    assert (frame["BUREAU_COUNT"] == 0).any()
    no_inst = frame[frame["INST_COUNT"] == 0]
    assert no_inst["INST_LATE_RATIO"].isna().all()           # ratio unknown, not fabricated


def test_build_features_keeps_rows_and_ids(tables, frame):
    assert len(frame) == len(tables["application"])
    assert frame["SK_ID_CURR"].tolist() == tables["application"]["SK_ID_CURR"].tolist()


def test_sensitive_columns_never_reach_the_model(frame):
    cols = features.get_feature_columns(frame, "SK_ID_CURR", "TARGET", SENSITIVE)
    assert not set(cols) & set(SENSITIVE)
    assert "TARGET" not in cols and "SK_ID_CURR" not in cols
    assert "AGE_BAND" in frame.columns                       # still available for the audit


def test_no_feature_is_a_copy_of_the_target(frame):
    cols = features.get_feature_columns(frame, "SK_ID_CURR", "TARGET", SENSITIVE)
    for c in cols:
        if pd.api.types.is_numeric_dtype(frame[c]):
            corr = frame[c].corr(frame["TARGET"])
            assert np.isnan(corr) or abs(corr) < 0.9, f"{c} looks like leakage"


def test_make_matrix_layout_is_fixed_for_partial_payloads(frame):
    cols = features.get_feature_columns(frame, "SK_ID_CURR", "TARGET", SENSITIVE)
    cats = features.fit_categories(frame, cols)
    X = features.make_matrix(frame, cols, cats)
    assert list(X.columns) == cols
    payload = pd.DataFrame([{"AMT_INCOME_TOTAL": 1e5, "AMT_CREDIT": 3e5,
                             "NAME_INCOME_TYPE": "Never seen before"}])
    Xp = features.make_matrix(features.add_engineered_features(payload), cols, cats)
    assert list(Xp.columns) == cols and Xp.shape == (1, len(cols))
    assert Xp.loc[0, "CREDIT_INCOME_RATIO"] == pytest.approx(3.0)
    assert pd.isna(Xp.loc[0, "NAME_INCOME_TYPE"])             # unseen level -> NaN
    assert Xp["NAME_INCOME_TYPE"].dtype == X["NAME_INCOME_TYPE"].dtype


def test_split_is_stratified_disjoint_and_complete(frame):
    parts = data.split_data(frame, "TARGET", 0.2, 0.15, 0.15, seed=1)
    ids = [set(p["SK_ID_CURR"]) for p in parts.values()]
    assert sum(len(i) for i in ids) == len(frame) == len(set().union(*ids))
    assert len(parts["test"]) == pytest.approx(0.2 * len(frame), abs=2)
    rate = frame["TARGET"].mean()
    for p in parts.values():
        assert p["TARGET"].mean() == pytest.approx(rate, abs=0.01)


def test_split_is_reproducible(frame):
    a = data.split_data(frame, "TARGET", seed=3)["test"]["SK_ID_CURR"].tolist()
    b = data.split_data(frame, "TARGET", seed=3)["test"]["SK_ID_CURR"].tolist()
    assert a == b


def test_split_rejects_bad_sizes(frame):
    with pytest.raises(ValueError):
        data.split_data(frame, "TARGET", 0.4, 0.3, 0.3)


def test_validation_catches_bad_data(tables):
    app = tables["application"]
    assert data.validate_application(app)["n_rows"] == len(app)
    dup = pd.concat([app, app.iloc[:1]])
    with pytest.raises(ValueError):
        data.validate_application(dup)
    with pytest.raises(ValueError):
        data.validate_application(app.assign(TARGET=2))
    with pytest.raises(ValueError):
        data.validate_application(app.drop(columns=["AMT_CREDIT"]))


def test_synthetic_default_rate_and_roundtrip(tmp_path):
    data.write_synthetic(tmp_path, n_applicants=1500, seed=5)
    cfg = {"paths": {"raw_dir": str(tmp_path)}, "data": {"id_col": "SK_ID_CURR", "nrows": None},
           "features": {"use_tables": ["bureau", "previous_application", "installments_payments"]}}
    loaded = data.load_tables(cfg)
    assert set(loaded) == {"application", "bureau", "previous_application",
                           "installments_payments"}
    assert 0.04 < loaded["application"]["TARGET"].mean() < 0.12
