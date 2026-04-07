"""ASGI entry point for the forecasting API."""

from __future__ import annotations

from m5_forecasting.api import create_app

app = create_app()
