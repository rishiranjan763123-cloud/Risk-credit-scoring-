"""WoE binning and the points scorecard."""
import numpy as np
import pandas as pd
import pytest

from credit_risk import metrics
from credit_risk.scorecard import Scorecard, WoEBinner


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(0)
    n = 20_000
    signal = rng.normal(size=n)
    X = pd.DataFrame({
        "signal": signal,
        "noise": rng.normal(size=n),
        "signal_copy": signal + rng.normal(scale=0.05, size=n),   # highly correlated duplicate
        "cat": rng.choice(["a", "b", "c", "rare"], n, p=[0.5, 0.3, 0.19, 0.01]),
        "sparse": np.where(rng.random(n) < 0.4, np.nan, rng.normal(size=n)),
    })
    p = 1 / (1 + np.exp(-(-2.5 + 1.2 * signal + 0.8 * (X["cat"] == "a"))))
    y = (rng.random(n) < p).astype(int)
    return X, y


def test_informative_feature_has_higher_iv_than_noise(toy):
    X, y = toy
    iv = WoEBinner().fit(X, y).iv_
    assert iv["signal"] > 0.3 and iv["noise"] < 0.02


def test_numeric_woe_is_monotonic_and_bins_are_big_enough(toy):
    X, y = toy
    b = WoEBinner(max_bins=10, min_bin_fraction=0.05).fit(X, y)
    for col in ("signal", "noise"):
        spec = b.specs_[col]
        d = np.diff(spec.woe)
        assert (d >= -1e-9).all() or (d <= 1e-9).all()
        assert (spec.table["share"] >= 0.05 - 1e-9).all()


def test_missing_values_get_their_own_bin(toy):
    X, y = toy
    b = WoEBinner().fit(X, y)
    assert "__MISSING__" in b.specs_["sparse"].table["bin"].tolist()
    w = b.transform(X)["sparse"]
    assert w[X["sparse"].isna()].nunique() == 1 and w.notna().all()


def test_rare_and_unseen_categories_are_pooled(toy):
    X, y = toy
    b = WoEBinner(min_bin_fraction=0.05).fit(X, y)
    assert "__OTHER__" in b.specs_["cat"].table["bin"].tolist()
    unseen = pd.DataFrame({"cat": ["zzz", "rare"]})
    w = b.transform(unseen, ["cat"])["cat"]
    assert w.iloc[0] == w.iloc[1]                              # unseen behaves like rare


def test_woe_sign_higher_means_safer():
    X = pd.DataFrame({"x": [0] * 500 + [1] * 500})
    y = np.array([0] * 450 + [1] * 50 + [0] * 250 + [1] * 250)   # x=1 is much riskier
    w = WoEBinner(max_bins=2, min_bin_fraction=0.01).fit(X, y).transform(X)["x"]
    assert w.iloc[0] > w.iloc[-1]


def test_scorecard_prunes_correlated_features_and_predicts_well(toy):
    X, y = toy
    sc = Scorecard(min_iv=0.02, corr_threshold=0.8).fit(X, y)
    assert not {"signal", "signal_copy"} <= set(sc.features_)   # near-duplicates not both kept
    assert "noise" not in sc.features_
    assert (sc.lr_.coef_[0] < 0).all()                          # WoE coefficients are negative
    p = sc.predict_proba(X)
    assert ((p > 0) & (p < 1)).all()
    assert metrics.auc(y, p) > 0.68


def test_points_scaling_matches_pdo(toy):
    X, y = toy
    sc = Scorecard(base_score=600, base_odds=50, pdo=20).fit(X, y)
    p = np.clip(sc.predict_proba(X), 1e-6, 1 - 1e-6)
    log_odds_good = np.log((1 - p) / p)
    slope, intercept = np.polyfit(log_odds_good, sc.score(X), 1)
    assert slope == pytest.approx(20 / np.log(2), rel=1e-6)    # +PDO points = odds x2
    at_base = slope * np.log(50) + intercept
    assert at_base == pytest.approx(600, abs=1e-6)             # base score at base odds


def test_points_sum_to_score_and_table_is_complete(toy):
    X, y = toy
    sc = Scorecard().fit(X, y)
    pts = sc.points(X.head(50))
    assert np.allclose(pts.sum(axis=1), sc.score(X.head(50)))
    table = sc.scorecard_table()
    assert set(table["feature"]) == set(sc.features_)
    assert table["points"].notna().all()


def test_scorecard_rejects_data_without_signal():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"a": rng.normal(size=2000)})
    y = (rng.random(2000) < 0.1).astype(int)
    with pytest.raises(ValueError):
        Scorecard(min_iv=0.5).fit(X, y)
