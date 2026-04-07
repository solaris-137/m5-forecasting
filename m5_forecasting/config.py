"""Configuration loading and path resolution."""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


class ProjectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "m5-demand-forecasting"
    version: str = "1.1.0"
    forecast_horizon: int = Field(default=28, ge=1, le=56)


class DataConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = "./data"
    train_file: str = "sales_train_evaluation.csv"
    calendar_file: str = "calendar.csv"
    prices_file: str = "sell_prices.csv"
    submission_file: str = "sample_submission.csv"
    lookback_item: int = Field(default=420, ge=140)


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    output_dir: str = "./models"
    artifact_name: str = "lgbm_m5.pkl"
    ensemble_size: int = Field(default=3, ge=1, le=10)
    lgbm_base: dict[str, Any] = Field(default_factory=dict)


class MonitoringConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    metrics_file: str = "./logs/metrics.jsonl"
    dashboard_port: int = Field(default=8050, ge=1, le=65535)
    alert_wrmsse_threshold: float = 0.75
    alert_smape_threshold: float = 25.0
    alert_mae_threshold: float = 5.0


class AzureConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    subscription_id: str = ""
    resource_group: str = ""
    workspace_name: str = ""
    data_asset_name: str = "m5-data"
    compute_cluster: str = "cpu-cluster"
    compute_vm_size: str = "Standard_DS3_v2"
    compute_min_nodes: int = 0
    compute_max_nodes: int = 1
    training_environment_name: str = "m5-forecasting-train-env"
    inference_environment_name: str = "m5-forecasting-inference-env"
    experiment_name: str = "m5-demand-forecast"
    model_name: str = "m5-lgbm-model"
    endpoint_name: str = "m5-forecast-endpoint"
    deployment_name: str = "m5-deployment"
    endpoint_instance_type: str = "Standard_DS2_v2"
    endpoint_instance_count: int = 1


class ApiConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: list[str] = Field(default_factory=list)


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    azure: AzureConfig = Field(default_factory=AzureConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)


def resolve_repo_path(path_value: str | Path) -> Path:
    """Resolve a relative path against the repository root."""
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def resolve_config_path(config_path: str | Path | None = None) -> Path:
    if config_path is None:
        env_path = os.getenv("CONFIG_PATH")
        if env_path:
            return resolve_repo_path(env_path)
        return DEFAULT_CONFIG_PATH
    return resolve_repo_path(config_path)


@lru_cache(maxsize=8)
def load_settings(config_path: str | Path | None = None) -> Settings:
    path = resolve_config_path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return Settings.model_validate(raw)


def get_data_dir(settings: Settings) -> Path:
    return resolve_repo_path(settings.data.path)


def get_artifact_path(settings: Settings, explicit_path: str | Path | None = None) -> Path:
    if explicit_path is not None:
        return resolve_repo_path(explicit_path)

    env_model_path = os.getenv("MODEL_PATH")
    if env_model_path:
        return resolve_repo_path(env_model_path)

    azure_model_dir = os.getenv("AZUREML_MODEL_DIR")
    if azure_model_dir:
        model_root = Path(azure_model_dir)
        direct_candidate = model_root / settings.model.artifact_name
        if direct_candidate.exists():
            return direct_candidate

        recursive_candidates = sorted(model_root.rglob(settings.model.artifact_name))
        if recursive_candidates:
            return recursive_candidates[0]

    return resolve_repo_path(Path(settings.model.output_dir) / settings.model.artifact_name)


def get_metrics_path(settings: Settings) -> Path:
    return resolve_repo_path(settings.monitoring.metrics_file)
