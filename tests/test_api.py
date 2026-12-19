"""End-to-end: train a tiny model on synthetic data, then score through the bundle and the API."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from credit_risk import data  # noqa: E402

RISKY = {"AMT_INCOME_TOTAL": 60_000, "AMT_CREDIT": 600_000, "AMT_ANNUITY": 40_000,
         "AMT_GOODS_PRICE": 500_000, "EXT_SOURCE_1": 0.05, "EXT_SOURCE_2": 0.05,
         "EXT_SOURCE_3": 0.05, "BUREAU_DAY_OVERDUE_MAX": 90, "INST_LATE_RATIO": 0.9,
         "PREV_REFUSED_RATIO": 1.0, "NAME_INCOME_TYPE": "Working"}
SAFE = {"AMT_INCOME_TOTAL": 400_000, "AMT_CREDIT": 200_000, "AMT_ANNUITY": 9_000,
        "AMT_GOODS_PRICE": 190_000, "EXT_SOURCE_1": 0.9, "EXT_SOURCE_2": 0.9,
        "EXT_SOURCE_3": 0.9, "BUREAU_DAY_OVERDUE_MAX": 0, "INST_LATE_RATIO": 0.0,
        "PREV_REFUSED_RATIO": 0.0, "NAME_INCOME_TYPE": "Working"}


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    pytest.importorskip("lightgbm")
    import train

    root = tmp_path_factory.mktemp("run")
    cfg = data.load_config(ROOT / "configs/config.yaml", ROOT / "configs/business.yaml")
    cfg["paths"] = {k: str(root / k) for k in
                    ("raw_dir", "synthetic_dir", "processed_dir", "models_dir", "reports_dir")}
    cfg["gbm"].update({"n_trials": 0, "early_stopping_rounds": 20})
    cfg["gbm"]["params"].update({"n_estimators": 150, "learning_rate": 0.08})
    cfg["calibration"]["cv_folds"] = 3
    summary = train.run(cfg, synthetic=True, n_synthetic=8000)
    return summary, cfg


def test_training_writes_all_artifacts(trained):
    summary, cfg = trained
    models, reports = Path(cfg["paths"]["models_dir"]), Path(cfg["paths"]["reports_dir"])
    for f in (models / "bundle.joblib", models / "metrics.json", reports / "scorecard_table.csv",
              reports / "feature_iv.csv", Path(summary["eval_path"])):
        assert f.exists(), f
    assert summary["synthetic_data"] is True


def test_models_beat_random_and_calibration_helps(trained):
    summary, _ = trained
    test = summary["test"]
    assert test["scorecard"]["auc"] > 0.65 and test["gbm_calibrated"]["auc"] > 0.65
    assert test["gbm_calibrated"]["ece"] <= test["gbm_raw"]["ece"] + 0.005
    assert abs(test["gbm_calibrated"]["mean_pd"] - test["gbm_calibrated"]["observed_rate"]) < 0.02


def test_sensitive_attributes_are_not_model_inputs(trained):
    from credit_risk.bundle import load_bundle

    summary, _ = trained
    bundle = load_bundle(summary["bundle_path"])
    forbidden = {"CODE_GENDER", "NAME_FAMILY_STATUS", "DAYS_BIRTH", "AGE_YEARS", "AGE_BAND",
                 "TARGET", "SK_ID_CURR"}
    assert not forbidden & set(bundle.feature_cols)
    assert not forbidden & set(bundle.scorecard.features_)


def test_threshold_is_the_breakeven_pd(trained):
    from credit_risk.bundle import load_bundle

    summary, _ = trained
    bundle = load_bundle(summary["bundle_path"])
    assert bundle.threshold == pytest.approx(0.12 / (0.12 + 0.65))
    assert summary["thresholds"]["method"] == "breakeven"


def test_bundle_scores_risky_worse_than_safe_with_consistent_reasons(trained):
    from credit_risk.bundle import load_bundle

    summary, _ = trained
    bundle = load_bundle(summary["bundle_path"])
    out = bundle.score_frame(pd.DataFrame([RISKY, SAFE]))
    assert out.loc[0, "pd"] > out.loc[1, "pd"]
    assert out.loc[0, "score"] < out.loc[1, "score"]
    for _, row in out.iterrows():
        assert 0 < row["pd"] < 1
        if row["decision"] == "decline":
            assert 1 <= len(row["reason_codes"]) <= bundle.top_k_reasons
        else:
            assert row["reason_codes"] == []


def test_bundle_handles_empty_and_partial_payloads(trained):
    from credit_risk.bundle import load_bundle

    summary, _ = trained
    bundle = load_bundle(summary["bundle_path"])
    out = bundle.score_frame(pd.DataFrame([{"AMT_INCOME_TOTAL": 100_000}]))
    assert len(out) == 1 and 0 < out.loc[0, "pd"] < 1


# ------------------------------------------------------------------ HTTP layer
@pytest.fixture()
def client(trained):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from credit_risk.api import create_app

    summary, _ = trained
    with TestClient(create_app(summary["bundle_path"])) as c:
        yield c


def test_health_and_model_info(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["model_loaded"] is True
    info = client.get("/model-info").json()
    assert info["n_features"] > 10 and info["breakeven_pd"] == pytest.approx(0.12 / 0.77)


def test_score_endpoint_contract(client):
    r = client.post("/score", json={"applicant_id": "A-1", "features": RISKY})
    assert r.status_code == 200
    body = r.json()
    assert body["applicant_id"] == "A-1" and body["decision"] in {"approve", "decline"}
    assert 0 < body["probability_of_default"] < 1 and body["model_version"]
    assert (body["decision"] == "decline") == (body["probability_of_default"] > body["threshold"])
    assert (len(body["reason_codes"]) > 0) == (body["decision"] == "decline")


def test_unknown_fields_are_reported_not_fatal(client):
    r = client.post("/score", json={"features": {**SAFE, "SHOE_SIZE": 43}})
    assert r.status_code == 200 and r.json()["unknown_features"] == ["SHOE_SIZE"]


def test_payload_with_no_known_fields_is_rejected(client):
    assert client.post("/score", json={"features": {"SHOE_SIZE": 43}}).status_code == 422
    assert client.post("/score", json={}).status_code == 422


def test_missing_model_degrades_gracefully(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from credit_risk.api import create_app

    with TestClient(create_app(str(tmp_path / "nope.joblib"))) as c:
        assert c.get("/health").json()["status"] == "degraded"
        assert c.post("/score", json={"features": SAFE}).status_code == 503
