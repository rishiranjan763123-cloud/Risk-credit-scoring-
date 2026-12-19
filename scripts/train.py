"""End-to-end training pipeline.

    python scripts/train.py                 # real Home Credit data in data/raw/
    python scripts/train.py --synthetic     # generated demo data, no download needed

Steps: load -> validate -> features -> split -> WoE scorecard -> LightGBM -> calibration ->
profit-based threshold -> save bundle, metrics and the evaluation data used by evaluate.py.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from credit_risk import calibration, data, features, gbm, metrics, profit
from credit_risk.bundle import ScoringBundle, save_bundle
from credit_risk.scorecard import Scorecard

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
logger = logging.getLogger("train")


def _py(obj):
    """Make numpy / pandas values JSON serializable."""
    if isinstance(obj, dict):
        return {str(k): _py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_py(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) or np.isinf(obj) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _flatten(prefix: str, obj, out: dict) -> dict:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flatten(f"{prefix}_{k}" if prefix else str(k), v, out)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool) and np.isfinite(obj):
        out[prefix] = float(obj)
    return out


def _log_mlflow(cfg: dict, version: str, params: dict, flat_metrics: dict, artifacts: list) -> None:
    mcfg = cfg.get("mlflow", {})
    if not mcfg.get("enabled"):
        return
    try:
        import mlflow
    except ImportError:
        logger.warning("mlflow.enabled is true but mlflow is missing (pip install .[tracking])")
        return
    mlflow.set_tracking_uri(mcfg.get("tracking_uri", "mlruns"))
    mlflow.set_experiment(mcfg.get("experiment", "credit-risk-scoring"))
    with mlflow.start_run(run_name=version):
        mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
        mlflow.log_metrics(flat_metrics)
        for path in artifacts:
            mlflow.log_artifact(str(path))
    logger.info("Logged run %s to MLflow", version)


def run(cfg: dict, synthetic: bool = False, n_synthetic: int = 30_000) -> dict:
    """Run the whole pipeline and return a dict with the headline results and artifact paths."""
    t0 = time.time()
    seed = int(cfg["seed"])
    paths = {k: Path(v) for k, v in cfg["paths"].items()}
    for key in ("processed_dir", "models_dir", "reports_dir"):
        paths[key].mkdir(parents=True, exist_ok=True)
    id_col, target = cfg["data"]["id_col"], cfg["data"]["target"]
    amount_col = cfg["data"]["amount_col"]
    margin, lgd = float(cfg["business"]["interest_margin"]), float(cfg["business"]["lgd"])

    # ---- 1. data
    raw_dir = paths["raw_dir"]
    if synthetic:
        raw_dir = data.write_synthetic(paths["synthetic_dir"], n_applicants=n_synthetic, seed=seed)
    tables = data.load_tables(cfg, raw_dir)
    validation = data.validate_application(tables["application"], id_col, target)
    df = features.build_features(tables, id_col=id_col).reset_index(drop=True)
    splits = data.split_data(df, target, seed=seed, **cfg["data"]["split"])
    logger.info("Split sizes: %s", {k: len(v) for k, v in splits.items()})

    # ---- 2. model matrices (categories and feature list come from the training split only)
    fcfg = cfg["features"]
    feature_cols = features.get_feature_columns(
        splits["train"], id_col, target, fcfg["sensitive"], fcfg.get("extra_exclude", []))
    cats = features.fit_categories(splits["train"], feature_cols)
    X = {k: features.make_matrix(v, feature_cols, cats) for k, v in splits.items()}
    y = {k: v[target].to_numpy().astype(int) for k, v in splits.items()}
    median_amount = float(df[amount_col].median())
    amount = {k: v[amount_col].fillna(median_amount).to_numpy(dtype=float)
              for k, v in splits.items()}
    logger.info("%d model features (%d categorical)", len(feature_cols), len(cats))

    # ---- 3. scorecard baseline
    scorecard = Scorecard(**cfg["scorecard"]).fit(X["train"], y["train"])
    logger.info("Scorecard uses %d features", len(scorecard.features_))
    p_score = {k: scorecard.predict_proba(X[k]) for k in X}

    # ---- 4. LightGBM
    model, gbm_params = gbm.train_gbm(
        X["train"], y["train"], X["valid"], y["valid"], cfg["gbm"], seed)
    p_raw = {k: gbm.predict_proba(model, X[k]) for k in X}

    # ---- 5. calibration (fitted on its own split, never on train or test)
    ccfg = cfg["calibration"]
    calibrator, cal_table = calibration.select_calibrator(
        p_raw["calib"], y["calib"], ccfg["methods"], ccfg["cv_folds"], seed)
    p_cal = {k: calibrator.predict(p_raw[k]) for k in X}

    # ---- 6. metrics
    results: dict = {"train": {}, "valid": {}, "test": {}}
    for split in results:
        table = metrics.metrics_table(y[split], {
            "scorecard": p_score[split], "gbm_raw": p_raw[split], "gbm_calibrated": p_cal[split]})
        results[split] = {row["model"]: {k: v for k, v in row.items() if k != "model"}
                          for row in table.to_dict("records")}

    # ---- 7. profit-based threshold, chosen on the validation split
    dcfg = cfg["decision"]
    breakeven = profit.breakeven_pd(margin, lgd)
    empirical = profit.best_threshold(
        y["valid"], p_cal["valid"], amount["valid"], margin, lgd, dcfg["threshold_grid_size"])
    f1_thr = profit.f1_optimal_threshold(y["valid"], p_cal["valid"])
    threshold = empirical if dcfg["threshold_method"] == "empirical" else breakeven
    policies = profit.compare_policies(
        y["test"], p_cal["test"], amount["test"], margin, lgd,
        {"breakeven": breakeven, "empirical": empirical, "f1_optimal": f1_thr})
    logger.info("Thresholds: breakeven=%.4f empirical=%.4f f1=%.4f chosen=%.4f",
                breakeven, empirical, f1_thr, threshold)

    # ---- 8. bundle
    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    summary = {
        **results,
        "thresholds": {"breakeven": breakeven, "empirical": empirical, "f1_optimal": f1_thr,
                       "chosen": threshold, "method": dcfg["threshold_method"]},
        "policies_test": policies.to_dict("records"),
        "validation": validation,
        "calibration": cal_table.to_dict("records"),
        "n_features": len(feature_cols),
        "n_scorecard_features": len(scorecard.features_),
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "synthetic_data": synthetic,
    }
    bundle = ScoringBundle(
        feature_cols=feature_cols, cat_categories=cats, scorecard=scorecard, gbm=model,
        calibrator=calibrator, threshold=threshold, breakeven_pd=breakeven,
        business={"interest_margin": margin, "lgd": lgd}, version=version,
        top_k_reasons=int(cfg["reason_codes"]["top_k"]), metrics=_py(results))
    bundle_path = save_bundle(bundle, paths["models_dir"] / "bundle.joblib")

    # ---- 9. artifacts for evaluate.py and the reports
    audit_cols = [c for c in cfg["fairness"]["attributes"] if c in df.columns]

    def eval_frame(split: str) -> pd.DataFrame:
        frame = pd.DataFrame({
            id_col: splits[split][id_col].to_numpy(), "y": y[split], "amount": amount[split],
            "p_scorecard": p_score[split], "p_gbm_raw": p_raw[split], "p_gbm_cal": p_cal[split],
        })
        for c in audit_cols:
            frame[c] = splits[split][c].to_numpy()
        return frame

    eval_path = paths["processed_dir"] / "eval_data.joblib"
    joblib.dump({"valid": eval_frame("valid"), "test": eval_frame("test"),
                 "X_valid": X["valid"], "X_test": X["test"]}, eval_path)

    reports = paths["reports_dir"]
    scorecard.scorecard_table().to_csv(reports / "scorecard_table.csv", index=False)
    scorecard.binner_.iv_.sort_values(ascending=False).to_csv(reports / "feature_iv.csv")
    cal_table.to_csv(reports / "calibration_selection.csv", index=False)
    gbm.feature_importance(model, feature_cols).to_csv(reports / "gbm_feature_importance.csv",
                                                       index=False)
    metrics_path = paths["models_dir"] / "metrics.json"
    metrics_path.write_text(json.dumps(_py({**summary, "gbm_params": gbm_params,
                                            "version": version}), indent=2))

    _log_mlflow(
        cfg, version,
        {**{f"gbm_{k}": v for k, v in gbm_params.items()}, "margin": margin, "lgd": lgd,
         "threshold": threshold, "calibration": calibrator.method},
        _flatten("", _py(results), {}), [bundle_path, metrics_path])

    summary["seconds"] = round(time.time() - t0, 1)
    summary["bundle_path"] = str(bundle_path)
    summary["eval_path"] = str(eval_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--business", default="configs/business.yaml")
    parser.add_argument("--synthetic", action="store_true", help="train on generated demo data")
    parser.add_argument("--n-synthetic", type=int, default=30_000)
    parser.add_argument("--nrows", type=int, default=None, help="limit application rows (dev runs)")
    parser.add_argument("--n-trials", type=int, default=None, help="override gbm.n_trials")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    cfg = data.load_config(args.config, args.business)
    if args.nrows is not None:
        cfg["data"]["nrows"] = args.nrows
    if args.n_trials is not None:
        cfg["gbm"]["n_trials"] = args.n_trials

    out = run(cfg, synthetic=args.synthetic, n_synthetic=args.n_synthetic)
    test = out["test"]
    print("\nTest-set results")
    print(pd.DataFrame(test).T[["auc", "gini", "ks", "brier", "ece"]].round(4).to_string())
    thr = out["thresholds"]
    print(f"\nThreshold ({thr['method']}): {thr['chosen']:.4f}   "
          f"break-even PD: {thr['breakeven']:.4f}")
    print(f"Saved model to {out['bundle_path']} in {out['seconds']}s. "
          f"Next: python scripts/evaluate.py")


if __name__ == "__main__":
    main()
