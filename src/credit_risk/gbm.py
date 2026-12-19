"""LightGBM model with optional Optuna tuning.

We deliberately do NOT use class weights or scale_pos_weight: they distort the predicted
probabilities, and PD must be a probability. Calibration happens in calibration.py.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

BASE_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "metric": "auc",
    "n_estimators": 3000,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.6,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "n_jobs": -1,
    "verbosity": -1,
}


def fit_lgbm(
    X_train, y_train, X_valid, y_valid, params: dict, early_stopping_rounds: int, seed: int
):
    """Fit one LGBMClassifier with early stopping on validation AUC."""
    import lightgbm as lgb

    model = lgb.LGBMClassifier(**{**params, "random_state": seed})
    model.fit(
        X_train, y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric="auc",
        callbacks=[
            lgb.early_stopping(early_stopping_rounds, first_metric_only=True, verbose=False),
            lgb.log_evaluation(0),
        ],
    )
    return model


def tune_lgbm(
    X_train, y_train, X_valid, y_valid, base_params: dict, n_trials: int,
    early_stopping_rounds: int, seed: int,
) -> dict[str, Any]:
    """Optuna (TPE) search maximizing validation AUC. Returns the best full parameter dict."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: "optuna.Trial") -> float:
        params = {
            **base_params,
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.10, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 16, 128, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 300, log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 0.9),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
        model = fit_lgbm(X_train, y_train, X_valid, y_valid, params, early_stopping_rounds, seed)
        return float(model.best_score_["valid_0"]["auc"])

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    logger.info("Optuna best validation AUC %.4f after %d trials", study.best_value, n_trials)
    return {**base_params, **study.best_params}


def train_gbm(X_train, y_train, X_valid, y_valid, gbm_cfg: dict, seed: int):
    """Tune (if n_trials > 0) and fit the final model. Returns (model, params_used)."""
    params = {**BASE_PARAMS, **gbm_cfg.get("params", {})}
    rounds = int(gbm_cfg.get("early_stopping_rounds", 100))
    n_trials = int(gbm_cfg.get("n_trials", 0))
    if n_trials > 0:
        params = tune_lgbm(X_train, y_train, X_valid, y_valid, params, n_trials, rounds, seed)
    model = fit_lgbm(X_train, y_train, X_valid, y_valid, params, rounds, seed)
    logger.info("LightGBM fitted: best_iteration=%s", getattr(model, "best_iteration_", None))
    return model, params


def predict_proba(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def feature_importance(model, columns) -> pd.DataFrame:
    """Gain-based importance, largest first."""
    gain = model.booster_.feature_importance(importance_type="gain")
    out = pd.DataFrame({"feature": list(columns), "gain": gain})
    out["share"] = out["gain"] / max(out["gain"].sum(), 1e-12)
    return out.sort_values("gain", ascending=False).reset_index(drop=True)
