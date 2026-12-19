"""Profit logic, metrics and calibration."""
import numpy as np
import pytest

from credit_risk import calibration, metrics, profit

M, L = 0.12, 0.65


def test_breakeven_pd_formula():
    assert profit.breakeven_pd(0.10, 0.60) == pytest.approx(1 / 7)
    # at the break-even PD a loan has exactly zero expected profit
    pd_star = profit.breakeven_pd(M, L)
    assert (1 - pd_star) * M - pd_star * L == pytest.approx(0.0)


def test_realized_profit_by_hand():
    y = np.array([0, 1, 0, 1])
    amount = np.array([100.0, 200.0, 300.0, 400.0])
    approve = np.array([True, True, True, False])
    # repaid: +12% of 100 and 300; defaulted: -65% of 200; the unapproved loan is ignored
    assert profit.realized_profit(y, approve, amount, M, L) == pytest.approx(12 + 36 - 130)


def test_expected_profit_by_hand():
    pd_ = np.array([0.1, 0.5])
    amount = np.array([1000.0, 1000.0])
    got = profit.expected_profit(pd_, np.array([True, True]), amount, M, L)
    assert got == pytest.approx(1000 * (0.9 * M - 0.1 * L) + 1000 * (0.5 * M - 0.5 * L))


def test_profit_curve_matches_direct_computation():
    rng = np.random.default_rng(0)
    p = rng.beta(1, 10, 5000)
    y = (rng.random(5000) < p).astype(int)
    a = rng.uniform(1e4, 5e4, 5000)
    thresholds = [0.0, 0.05, 0.1, 0.3, 1.0]
    curve = profit.profit_curve(y, p, a, M, L, thresholds=thresholds)
    for thr, row in zip(thresholds, curve.itertuples()):
        approve = p <= thr
        assert row.n_approved == approve.sum()
        assert row.realized_profit == pytest.approx(
            profit.realized_profit(y, approve, a, M, L), rel=1e-9, abs=1e-6)
        assert row.expected_profit == pytest.approx(
            profit.expected_profit(p, approve, a, M, L), rel=1e-9, abs=1e-6)


def test_with_calibrated_pds_best_cutoff_is_near_breakeven():
    rng = np.random.default_rng(1)
    n = 200_000
    p = rng.beta(1, 8, n)                       # true PDs, so perfectly calibrated
    y = (rng.random(n) < p).astype(int)
    a = np.full(n, 1.0)
    best = profit.best_threshold(y, p, a, M, L, grid_size=400)
    assert best == pytest.approx(profit.breakeven_pd(M, L), abs=0.02)


def test_policies_include_approve_all_and_rank_sensibly():
    rng = np.random.default_rng(2)
    p = rng.beta(1, 8, 20_000)
    y = (rng.random(20_000) < p).astype(int)
    a = rng.uniform(1e4, 1e5, 20_000)
    pol = profit.compare_policies(y, p, a, M, L, {"breakeven": profit.breakeven_pd(M, L)})
    base = pol.set_index("policy")
    assert base.loc["approve_all", "approval_rate"] == 1.0
    assert base.loc["approve_all", "uplift_vs_approve_all"] == 0.0
    assert base.loc["breakeven", "uplift_vs_approve_all"] > 0
    assert base.loc["breakeven", "default_rate_approved"] < base.loc["approve_all",
                                                                      "default_rate_approved"]


def test_f1_threshold_is_a_valid_approve_cutoff():
    rng = np.random.default_rng(3)
    p = rng.beta(1, 8, 10_000)
    y = (rng.random(10_000) < p).astype(int)
    thr = profit.f1_optimal_threshold(y, p)
    assert 0 < thr < 1
    declined = ~profit.approve_mask(p, thr)
    assert y[declined].mean() > y[~declined].mean()


def test_sensitivity_grid_shape_and_ordering():
    rng = np.random.default_rng(4)
    p = rng.beta(1, 8, 20_000)
    y = (rng.random(20_000) < p).astype(int)
    a = np.ones(20_000)
    grid = profit.sensitivity_grid((y, p, a), (y, p, a), [0.08, 0.16], [0.5, 0.9], grid_size=100)
    assert len(grid) == 4
    low_lgd = grid[(grid.margin == 0.08) & (grid.lgd == 0.5)].iloc[0]
    high_lgd = grid[(grid.margin == 0.08) & (grid.lgd == 0.9)].iloc[0]
    assert high_lgd.breakeven_pd < low_lgd.breakeven_pd         # costlier defaults -> stricter


# ------------------------------------------------------------------ metrics
def test_auc_gini_ks_on_known_cases():
    y = np.array([0, 0, 1, 1])
    assert metrics.auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert metrics.gini(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert metrics.ks_statistic(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert metrics.auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5


def test_ece_is_small_for_calibrated_and_large_for_miscalibrated():
    rng = np.random.default_rng(5)
    p = rng.beta(1, 8, 100_000)
    y = (rng.random(100_000) < p).astype(int)
    assert metrics.expected_calibration_error(y, p) < 0.005
    assert metrics.expected_calibration_error(y, np.clip(p * 2, 0, 1)) > 0.05


def test_psi_detects_shift():
    rng = np.random.default_rng(6)
    a = rng.normal(size=20_000)
    assert metrics.psi(a, rng.normal(size=20_000)) < 0.02
    assert metrics.psi(a, rng.normal(loc=1.0, size=20_000)) > 0.25
    assert np.isnan(metrics.psi([], a))


# ------------------------------------------------------------------ calibration
@pytest.fixture(scope="module")
def miscalibrated():
    rng = np.random.default_rng(7)
    n = 60_000
    true_p = rng.beta(1, 10, n)
    y = (rng.random(n) < true_p).astype(int)
    return y, np.clip(true_p ** 0.6, 0, 1)         # rank-preserving but overconfident


def test_calibration_fixes_ece_and_keeps_ranking(miscalibrated):
    y, raw = miscalibrated
    cal, table = calibration.select_calibrator(raw[:30_000], y[:30_000], cv_folds=3)
    assert cal.method in {"platt", "isotonic"}
    fixed = cal.predict(raw[30_000:])
    assert metrics.expected_calibration_error(y[30_000:], fixed) < 0.01 < \
        metrics.expected_calibration_error(y[30_000:], raw[30_000:])
    assert metrics.auc(y[30_000:], fixed) == pytest.approx(
        metrics.auc(y[30_000:], raw[30_000:]), abs=0.01)
    assert table["brier_oof"].is_monotonic_increasing          # sorted best-first


def test_calibrator_outputs_are_strict_probabilities(miscalibrated):
    y, raw = miscalibrated
    for method in ("isotonic", "platt", "none"):
        out = calibration.Calibrator(method).fit(raw, y).predict(np.array([0.0, 0.5, 1.0]))
        assert ((out > 0) & (out < 1)).all()
    with pytest.raises(ValueError):
        calibration.Calibrator("magic")
