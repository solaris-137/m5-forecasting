"""Azure ML online endpoint scoring helpers."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from m5_forecasting.api import ForecastRequest
from m5_forecasting.config import load_settings
from m5_forecasting.service import ForecastService

logger = logging.getLogger(__name__)

_service: ForecastService | None = None


def _resolve_config_path() -> str | None:
    return os.getenv("CONFIG_PATH")


def _resolve_model_path() -> Path | None:
    explicit_model_path = os.getenv("MODEL_PATH")
    if explicit_model_path:
        return Path(explicit_model_path)

    model_dir = os.getenv("AZUREML_MODEL_DIR")
    if not model_dir:
        return None

    model_root = Path(model_dir)
    model_filename = os.getenv("MODEL_FILENAME", "lgbm_m5.pkl")
    direct_candidate = model_root / model_filename
    if direct_candidate.exists():
        return direct_candidate

    recursive_candidates = sorted(model_root.rglob(model_filename))
    if recursive_candidates:
        return recursive_candidates[0]
    return None


def get_service() -> ForecastService:
    global _service
    if _service is None:
        settings = load_settings(_resolve_config_path())
        model_path = _resolve_model_path()
        _service = ForecastService(settings=settings, artifact_path=model_path)
        _service.load()
        logger.info("Azure scoring service initialized with model at %s", _service.artifact_path)
    return _service


def init() -> None:
    try:
        get_service()
    except Exception:
        # Let the container start even if eager model loading fails.
        logger.exception("Azure scoring init failed; the service will retry on first request.")


def run(raw_data: str | bytes | dict) -> dict:
    try:
        service = get_service()

        if isinstance(raw_data, bytes):
            payload = json.loads(raw_data.decode("utf-8"))
        elif isinstance(raw_data, str):
            payload = json.loads(raw_data)
        else:
            payload = raw_data

        request = ForecastRequest.model_validate(payload)
        return service.predict(request.item_ids, request.horizon)
    except Exception as exc:
        logger.exception("Azure scoring request failed.")
        return {"error": str(exc)}
