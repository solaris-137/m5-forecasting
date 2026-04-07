"""Service layer used by the API and CLI surfaces."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from m5_forecasting.artifact import ForecastArtifact, load_artifact
from m5_forecasting.config import Settings, get_artifact_path, get_metrics_path
from m5_forecasting.inference import select_forecasts
from m5_forecasting.utils import day_to_int
from m5_forecasting.utils import read_jsonl

logger = logging.getLogger(__name__)


class ForecastService:
    def __init__(
        self,
        settings: Settings,
        artifact_path: str | Path | None = None,
    ) -> None:
        self.settings = settings
        self.artifact_path = get_artifact_path(settings, artifact_path)
        self._artifact: ForecastArtifact | None = None

    def load(self) -> ForecastArtifact:
        if self._artifact is None:
            self._artifact = load_artifact(self.artifact_path)
            logger.info("Loaded forecast artifact from %s", self.artifact_path)
        return self._artifact

    def health(self) -> dict[str, Any]:
        model_exists = self.artifact_path.exists()
        loaded = self._artifact is not None
        artifact = self._artifact
        return {
            "status": "ok" if model_exists else "degraded",
            "artifact_path": str(self.artifact_path),
            "artifact_loaded": loaded,
            "project_version": artifact.project_version if artifact else self.settings.project.version,
            "forecast_mode": artifact.forecast_mode if artifact else None,
        }

    def list_items(self) -> list[str]:
        artifact = self.load()
        return artifact.available_item_ids()

    def metrics_payload(self) -> dict[str, Any]:
        artifact = self.load()
        records = read_jsonl(get_metrics_path(self.settings))
        latest_record = records[-1] if records else None
        return {
            "artifact_path": str(self.artifact_path),
            "forecast_mode": artifact.forecast_mode,
            "baseline_metrics": artifact.baseline_metrics,
            "backtest_metrics": artifact.backtest_metrics,
            "training_summary": artifact.training_summary,
            "last_training_record": latest_record,
        }

    def predict(self, item_ids: list[str], horizon: int) -> dict[str, Any]:
        artifact = self.load()
        available_days = sorted(artifact.forecast_frame["d"].astype(str).unique().tolist(), key=day_to_int)
        effective_horizon = min(horizon, len(available_days))
        selected = select_forecasts(artifact, item_ids=item_ids, horizon=effective_horizon)
        forecasts: dict[str, list[float]] = {}
        unknown_item_ids: list[str] = []
        forecast_days = available_days[:effective_horizon]

        for item_id in item_ids:
            item_rows = selected[selected["id"] == item_id].copy()
            if item_rows.empty:
                forecasts[item_id] = []
                unknown_item_ids.append(item_id)
                continue
            item_rows = item_rows.assign(_day_order=item_rows["d"].map(day_to_int)).sort_values("_day_order")
            forecasts[item_id] = item_rows["forecast"].astype(float).tolist()

        return {
            "forecasts": forecasts,
            "horizon": effective_horizon,
            "forecast_days": forecast_days,
            "unknown_item_ids": unknown_item_ids,
        }
