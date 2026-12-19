"""Fairness audit, mitigation and reason codes."""
import numpy as np
import pandas as pd
import pytest

from credit_risk import explain, fairness


def test_group_metrics_by_hand():
    y = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    decline = np.array([1, 0, 1, 0, 1, 0, 0, 0])
    groups = pd.Series(["A", "A", "A", "A", "B", "B", "B", "B"])
    t = fairness.group_metrics(y, np.full(8, 0.1), decline, groups).set_index("group")
    assert t.loc["A", "approval_rate"] == pytest.approx(0.5)
    assert t.loc["B", "approval_rate"] == pytest.approx(0.75)
    assert t.loc["A", "tpr"] == pytest.approx(0.5)          # 1 of 2 defaulters declined
    assert t.loc["A", "fpr"] == pytest.approx(0.5)          # 1 of 2 repayers declined
    assert t.loc["B", "tpr"] == pytest.approx(1.0) and t.loc["B", "fpr"] == 0.0


def test_adverse_impact_ratio_and_four_fifths():
    table = pd.DataFrame({"group": ["A", "B", "C"], "n": [1000, 1000, 5],
                          "approval_rate": [0.90, 0.63, 0.10], "tpr": [0.5, 0.6, 0.0],
                          "fpr": [0.1, 0.2, 0.0]})
    s = fairness.summarize_attribute(table, min_group_size=100, adverse_impact_min=0.8)
    assert s["adverse_impact_ratio"] == pytest.approx(0.7)   # tiny group C is ignored
    assert s["passes_four_fifths"] is False
    assert s["lowest_approval_group"] == "B"
    assert s["tpr_gap"] == pytest.approx(0.1)


def test_audit_runs_over_several_attributes():
    rng = np.random.default_rng(0)
    n = 4000
    sens = pd.DataFrame({"g": rng.choice(["F", "M"], n), "band": rng.choice(["a", "b", "c"], n)})
    p = rng.beta(1, 8, n)
    y = (rng.random(n) < p).astype(int)
    tables, summary = fairness.audit(y, p, 0.15, sens, min_group_size=100)
    assert set(tables) == {"g", "band"} and len(summary) == 2
    assert (summary["adverse_impact_ratio"] > 0.9).all()     # random groups -> no disparity


def _biased_scores(n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    g = rng.choice(["A", "B"], n)
    p = rng.beta(1, 8, n) * np.where(g == "B", 1.6, 1.0)     # group B scores riskier
    y = (rng.random(n) < p).astype(int)
    return y, np.clip(p, 0, 1), pd.Series(g), rng.uniform(1e4, 5e4, n)


def test_group_thresholds_equalize_approval_rates():
    y, p, g, _ = _biased_scores()
    base = 0.15
    before = fairness.summarize_attribute(
        fairness.group_metrics(y, p, ~(p <= base), g), 100, 0.8)
    assert before["adverse_impact_ratio"] < 0.9              # the bias is visible first
    thr = fairness.fit_group_thresholds(p, g, float((p <= base).mean()), base)
    approve = fairness.apply_group_thresholds(p, g, thr, base)
    after = fairness.summarize_attribute(
        fairness.group_metrics(y, p, ~approve, g), 100, 0.8)
    assert after["adverse_impact_ratio"] > 0.99
    assert approve.mean() == pytest.approx((p <= base).mean(), abs=0.01)


def test_mitigation_report_shows_a_profit_cost():
    y, p, g, a = _biased_scores()
    report, thr = fairness.mitigation_report(y, p, a, g, 0.15, 0.12, 0.65, min_group_size=100)
    r = report.set_index("policy")
    assert r.loc["group_thresholds", "adverse_impact_ratio"] > \
        r.loc["single_threshold", "adverse_impact_ratio"]
    assert r.loc["group_thresholds", "profit_change_pct"] <= 0.0   # fairness is not free
    assert thr["B"] > thr["A"]       # riskier group needs a looser cut to match approvals


def test_small_groups_fall_back_to_default_threshold():
    p = np.random.default_rng(1).uniform(size=1000)
    g = pd.Series(["big"] * 990 + ["tiny"] * 10)
    thr = fairness.fit_group_thresholds(p, g, 0.8, default_threshold=0.42, min_group_size=100)
    assert thr["tiny"] == 0.42 and thr["big"] != 0.42


# ------------------------------------------------------------------ reason codes
def _contrib(values: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    contrib = pd.DataFrame([values])
    X = pd.DataFrame([{k: 1.0 for k in values}])
    return contrib, X


def test_reason_codes_are_top_risk_increasing_features_only():
    contrib, X = _contrib({"EXT_SOURCE_2": 1.0, "CREDIT_INCOME_RATIO": 0.5,
                           "AMT_INCOME_TOTAL": -2.0, "INST_LATE_RATIO": 0.2})
    codes = explain.build_reason_codes(contrib, X, top_k=2)[0]
    assert [c["feature"] for c in codes] == ["EXT_SOURCE_2", "CREDIT_INCOME_RATIO"]
    assert all(c["contribution"] > 0 for c in codes)


def test_features_sharing_a_reason_are_reported_once():
    contrib, X = _contrib({"EXT_SOURCE_1": 0.9, "EXT_SOURCE_2": 0.8, "EXT_SOURCE_MEAN": 0.7,
                           "AMT_ANNUITY": 0.1})
    codes = explain.build_reason_codes(contrib, X, top_k=4)[0]
    assert [c["code"] for c in codes] == ["R01", "R03"]


def test_missing_values_get_an_honest_reason():
    contrib = pd.DataFrame([{"BUREAU_CREDIT_SUM_MEAN": 0.7, "EXT_SOURCE_2": 0.3}])
    X = pd.DataFrame([{"BUREAU_CREDIT_SUM_MEAN": np.nan, "EXT_SOURCE_2": 0.2}])
    codes = explain.build_reason_codes(contrib, X)[0]
    assert codes[0]["code"] == "R98" and codes[0]["value"] is None
    assert "Insufficient information" in codes[0]["reason"]


def test_unmapped_feature_gets_a_readable_fallback():
    code, text = explain.reason_for("SOME_NEW_FEATURE")
    assert code == "R99" and "some new feature" in text


def test_no_reasons_when_nothing_raises_risk():
    contrib, X = _contrib({"EXT_SOURCE_2": -0.5, "AMT_ANNUITY": -0.1})
    assert explain.build_reason_codes(contrib, X)[0] == []


def test_global_importance_sorted():
    imp = explain.global_importance(pd.DataFrame({"a": [1.0, -1.0], "b": [0.1, 0.1]}))
    assert imp["feature"].tolist() == ["a", "b"]
