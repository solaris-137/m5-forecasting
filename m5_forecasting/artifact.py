"""Artifact model and persistence helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from m5_forecasting.utils import load_pickle, save_pickle


@dataclass
class ForecastArtifact:
    created_at: str
    project_name: str
    project_version: str
    forecast_mode: str
    config: dict[str, Any]
    training_summary: dict[str, Any]
    baseline_metrics: dict[str, dict[str, float]]
    backtest_metrics: dict[str, float]
    feature_columns: list[str]
    models: list[Any] = field(default_factory=list)
    forecast_frame: pd.DataFrame = field(default_factory=pd.DataFrame)
    backtest_frame: pd.DataFrame = field(default_factory=pd.DataFrame)
    item_catalog: pd.DataFrame = field(default_factory=pd.DataFrame)

    def validate(self) -> None:
        required_forecast_columns = {"id", "d", "forecast"}
        missing = required_forecast_columns - set(self.forecast_frame.columns)
        if missing:
            raise ValueError(f"Forecast artifact is missing required forecast columns: {sorted(missing)}")

    def available_item_ids(self) -> list[str]:
        if "id" not in self.item_catalog.columns:
            return []
        return sorted(self.item_catalog["id"].astype(str).unique().tolist())


def save_artifact(artifact: ForecastArtifact, path: str | Path) -> Path:
    artifact.validate()
    return save_pickle(artifact, path)


def load_artifact(path: str | Path) -> ForecastArtifact:
    artifact = load_pickle(path)
    if not isinstance(artifact, ForecastArtifact):
        raise TypeError(f"Expected ForecastArtifact in {path}, found {type(artifact)!r}.")
    artifact.validate()
    return artifact
