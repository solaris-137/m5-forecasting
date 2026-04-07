"""Artifact-backed inference CLI and helpers."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from m5_forecasting.artifact import ForecastArtifact, load_artifact
from m5_forecasting.config import get_artifact_path, load_settings
from m5_forecasting.logging_utils import configure_logging
from m5_forecasting.utils import day_to_int

logger = logging.getLogger(__name__)


def select_forecasts(
    artifact: ForecastArtifact,
    item_ids: list[str] | None = None,
    horizon: int | None = None,
) -> pd.DataFrame:
    frame = artifact.forecast_frame.copy()
    if item_ids:
        frame = frame[frame["id"].isin(item_ids)].copy()
    if not frame.empty:
        frame = frame.assign(_day_order=frame["d"].map(day_to_int)).sort_values(["id", "_day_order"])
    if horizon is not None:
        frame = frame.groupby("id", as_index=False).head(horizon)
    if "_day_order" in frame.columns:
        frame = frame.drop(columns="_day_order")
    return frame.reset_index(drop=True)


def export_forecasts(
    artifact_path: str | Path,
    output_path: str | Path,
    item_ids: list[str] | None = None,
    horizon: int | None = None,
    wide: bool = False,
) -> pd.DataFrame:
    artifact = load_artifact(artifact_path)
    frame = select_forecasts(artifact, item_ids=item_ids, horizon=horizon)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    if wide:
        wide_frame = frame.pivot(index="id", columns="d", values="forecast")
        ordered_columns = ["id"] + sorted(wide_frame.columns.tolist(), key=day_to_int)
        wide_frame = wide_frame.reset_index()
        wide_frame = wide_frame[ordered_columns]
        wide_frame.to_csv(output, index=False)
        logger.info("Saved wide forecast export to %s", output)
        return wide_frame

    frame.to_csv(output, index=False)
    logger.info("Saved long forecast export to %s", output)
    return frame


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export forecasts from a trained M5 artifact")
    parser.add_argument("--model", default=None, help="Path to the trained artifact pickle")
    parser.add_argument("--output", default="./predictions.csv", help="Output CSV path")
    parser.add_argument("--item_ids", default=None, help="Comma-separated item IDs to export")
    parser.add_argument("--horizon", type=int, default=None, help="Optional horizon cap per item")
    parser.add_argument("--wide", action="store_true", help="Export a wide item x day table")
    parser.add_argument("--config", default=None, help="Path to config YAML")
    parser.add_argument("--data_path", default=None, help="Reserved for compatibility; not required for artifact exports")
    return parser


def main() -> None:
    configure_logging()
    parser = build_parser()
    args = parser.parse_args()
    settings = load_settings(args.config)
    artifact_path = get_artifact_path(settings, args.model)
    item_ids = [item.strip() for item in args.item_ids.split(",")] if args.item_ids else None
    export_forecasts(
        artifact_path=artifact_path,
        output_path=args.output,
        item_ids=item_ids,
        horizon=args.horizon,
        wide=args.wide,
    )
