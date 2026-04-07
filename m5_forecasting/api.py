"""FastAPI application factory."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from m5_forecasting.config import load_settings
from m5_forecasting.logging_utils import configure_logging
from m5_forecasting.service import ForecastService

logger = logging.getLogger(__name__)


class ForecastRequest(BaseModel):
    item_ids: list[str] = Field(..., min_length=1, description="Requested M5 item IDs.")
    horizon: int = Field(default=28, ge=1, le=56)

    @field_validator("item_ids")
    @classmethod
    def validate_item_ids(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if item.strip()]
        if not cleaned:
            raise ValueError("At least one non-empty item_id is required.")
        return cleaned


class ForecastResponse(BaseModel):
    forecasts: dict[str, list[float]]
    horizon: int
    forecast_days: list[str]
    unknown_item_ids: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    artifact_path: str
    artifact_loaded: bool
    project_version: str
    forecast_mode: str | None = None


class MetricsResponse(BaseModel):
    artifact_path: str
    forecast_mode: str
    baseline_metrics: dict[str, dict[str, float]]
    backtest_metrics: dict[str, float]
    training_summary: dict[str, Any]
    last_training_record: dict[str, Any] | None = None


def create_app(
    config_path: str | Path | None = None,
    model_path: str | Path | None = None,
) -> FastAPI:
    configure_logging()
    settings = load_settings(config_path)
    service = ForecastService(settings=settings, artifact_path=model_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            service.load()
        except Exception as exc:  # pragma: no cover - startup should stay resilient
            logger.warning("Artifact preload failed: %s", exc)
        yield

    app = FastAPI(
        title="M5 Demand Forecasting API",
        version=settings.project.version,
        description="Artifact-backed demand forecasting service for the M5 dataset.",
        lifespan=lifespan,
    )
    app.state.service = service

    allow_origins = settings.api.cors_origins or ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_service(request: Request) -> ForecastService:
        return request.app.state.service

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        return HealthResponse(**get_service(request).health())

    @app.get("/items")
    def items(request: Request) -> dict[str, list[str]]:
        try:
            return {"item_ids": get_service(request).list_items()}
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/metrics", response_model=MetricsResponse)
    def metrics(request: Request) -> MetricsResponse:
        try:
            return MetricsResponse(**get_service(request).metrics_payload())
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/predict", response_model=ForecastResponse)
    def predict(payload: ForecastRequest, request: Request) -> ForecastResponse:
        try:
            return ForecastResponse(**get_service(request).predict(payload.item_ids, payload.horizon))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return app
