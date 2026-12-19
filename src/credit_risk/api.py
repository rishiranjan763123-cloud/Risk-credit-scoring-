"""FastAPI service: POST /score returns PD, scorecard points, decision and reason codes."""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from credit_risk.bundle import ScoringBundle, load_bundle
from credit_risk.features import ENGINEERING_INPUTS

logger = logging.getLogger(__name__)

MODEL_PATH_ENV = "CREDIT_RISK_MODEL_PATH"
DEFAULT_MODEL_PATH = "models/bundle.joblib"


class ScoreRequest(BaseModel):
    applicant_id: str | None = Field(default=None, description="Echoed back in the response")
    features: dict[str, Any] = Field(
        ...,
        description="Applicant fields by name, e.g. AMT_INCOME_TOTAL, AMT_CREDIT, EXT_SOURCE_2. "
                    "Missing fields are treated as unknown (NaN).",
    )


class ReasonCode(BaseModel):
    code: str
    reason: str
    feature: str
    contribution: float = Field(description="SHAP contribution to default risk, in log-odds")
    value: float | str | None = None


class ScoreResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    applicant_id: str | None
    probability_of_default: float
    score: float = Field(description="Scorecard points; higher is safer")
    decision: Literal["approve", "decline"]
    threshold: float
    reason_codes: list[ReasonCode]
    unknown_features: list[str]
    model_version: str


def create_app(model_path: str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        path = Path(model_path or os.environ.get(MODEL_PATH_ENV, DEFAULT_MODEL_PATH))
        try:
            app.state.bundle = load_bundle(path)
            logger.info("Loaded model %s from %s", app.state.bundle.version, path)
        except FileNotFoundError:
            logger.error("No model bundle at %s; /score will return 503", path)
            app.state.bundle = None
        yield

    app = FastAPI(title="Credit Risk Scoring API", version="0.1.0", lifespan=lifespan)

    def get_bundle() -> ScoringBundle:
        bundle = app.state.bundle
        if bundle is None:
            raise HTTPException(status_code=503, detail="Model not loaded. Train a model first.")
        return bundle

    @app.get("/health")
    def health() -> dict[str, Any]:
        bundle = app.state.bundle
        return {
            "status": "ok" if bundle is not None else "degraded",
            "model_loaded": bundle is not None,
            "model_version": bundle.version if bundle is not None else None,
        }

    @app.get("/model-info")
    def model_info() -> dict[str, Any]:
        b = get_bundle()
        return {
            "model_version": b.version,
            "threshold": b.threshold,
            "breakeven_pd": b.breakeven_pd,
            "calibration_method": b.calibrator.method,
            "n_features": len(b.feature_cols),
            "scorecard_features": b.scorecard.features_,
            "business_assumptions": b.business,
            "test_metrics": b.metrics.get("test", {}),
        }

    @app.post("/score", response_model=ScoreResponse)
    def score(request: ScoreRequest) -> ScoreResponse:
        b = get_bundle()
        known = set(b.feature_cols) | ENGINEERING_INPUTS
        unknown = sorted(k for k in request.features if k not in known)
        if len(unknown) == len(request.features):
            raise HTTPException(
                status_code=422,
                detail=f"None of the supplied fields are known model inputs: {unknown}",
            )
        result = b.score_frame(pd.DataFrame([request.features])).iloc[0]
        return ScoreResponse(
            applicant_id=request.applicant_id,
            probability_of_default=float(result["pd"]),
            score=float(result["score"]),
            decision=result["decision"],
            threshold=float(b.threshold),
            reason_codes=[ReasonCode(**r) for r in result["reason_codes"]],
            unknown_features=unknown,
            model_version=b.version,
        )

    return app


app = create_app()
