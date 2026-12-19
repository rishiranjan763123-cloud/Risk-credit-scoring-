"""The scoring bundle: everything needed to score a new applicant, saved as one artifact.

Training (scripts/train.py) builds a `ScoringBundle`; the API loads it. Because both use the same
`features.add_engineered_features` / `features.make_matrix` code, there is no train/serve skew.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from credit_risk import profit
from credit_risk.calibration import Calibrator
from credit_risk.explain import build_reason_codes, tree_contributions
from credit_risk.features import add_engineered_features, make_matrix
from credit_risk.scorecard import Scorecard


@dataclass
class ScoringBundle:
    feature_cols: list[str]
    cat_categories: dict[str, list[str]]
    scorecard: Scorecard
    gbm: Any
    calibrator: Calibrator
    threshold: float                 # approve when calibrated PD <= threshold
    breakeven_pd: float
    business: dict[str, float]
    version: str
    top_k_reasons: int = 4
    metrics: dict[str, Any] = field(default_factory=dict)

    def feature_matrix(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Raw application columns -> model matrix (same code path as training)."""
        return make_matrix(add_engineered_features(raw), self.feature_cols, self.cat_categories)

    def predict(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        raw = self.gbm.predict_proba(X)[:, 1]
        return {"gbm_raw": raw, "pd": self.calibrator.predict(raw)}

    def score_frame(self, raw: pd.DataFrame, explain: bool = True) -> pd.DataFrame:
        """Score applicants: calibrated PD, scorecard points, decision and reason codes."""
        X = self.feature_matrix(raw)
        out = pd.DataFrame({
            "pd": self.predict(X)["pd"],
            "score": self.scorecard.score(X),
        }, index=X.index)
        decline = ~profit.approve_mask(out["pd"].to_numpy(), self.threshold)
        out["decision"] = np.where(decline, "decline", "approve")

        reasons: list[list[dict]] = [[] for _ in range(len(out))]
        if explain and decline.any():
            pos = np.flatnonzero(decline)
            Xd = X.iloc[pos]
            codes = build_reason_codes(tree_contributions(self.gbm, Xd), Xd, self.top_k_reasons)
            for i, c in zip(pos, codes):
                reasons[i] = c
        out["reason_codes"] = reasons
        return out


def save_bundle(bundle: ScoringBundle, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_bundle(path: str | Path) -> ScoringBundle:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model bundle not found: {path}. Run `make train` first.")
    return joblib.load(path)
