"""Simple baseline models for benchmarking."""

from __future__ import annotations

from abc import ABC, abstractmethod
import logging

import numpy as np
import pandas as pd

from m5_forecasting.metrics import evaluate_predictions

logger = logging.getLogger(__name__)


class BaselineModel(ABC):
    name: str = "baseline"

    @abstractmethod
    def predict(self, history: np.ndarray, horizon: int) -> np.ndarray:
        """Forecast the next ``horizon`` points."""

    def predict_frame(
        self,
        series_df: pd.DataFrame,
        id_col: str = "id",
        target_col: str = "target",
        day_col: str = "d",
        horizon: int = 28,
        id_columns: list[str] | None = None,
    ) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        id_columns = id_columns or [id_col]

        for _, group in series_df.groupby(id_col, sort=False):
            values = group[target_col].fillna(0).to_numpy(dtype=float)
            if len(values) <= horizon:
                continue
            history = values[:-horizon]
            prediction = self.predict(history, horizon)
            forecast_frame = group.iloc[-horizon:][id_columns + [day_col]].copy()
            forecast_frame["forecast"] = prediction
            frames.append(forecast_frame.reset_index(drop=True))

        if not frames:
            raise ValueError(f"{self.name} baseline could not forecast any series.")

        return pd.concat(frames, ignore_index=True)

    def evaluate(
        self,
        series_df: pd.DataFrame,
        id_col: str = "id",
        target_col: str = "target",
        horizon: int = 28,
    ) -> dict[str, float]:
        forecast_frame = self.predict_frame(
            series_df,
            id_col=id_col,
            target_col=target_col,
            day_col="d",
            horizon=horizon,
            id_columns=[id_col],
        )
        actual_frame = (
            series_df.groupby(id_col, sort=False)
            .tail(horizon)[[id_col, "d", target_col]]
            .rename(columns={target_col: "actual"})
            .reset_index(drop=True)
        )
        evaluation_frame = forecast_frame.merge(
            actual_frame,
            on=[id_col, "d"],
            how="inner",
            validate="one_to_one",
        )
        return evaluate_predictions(
            evaluation_frame["actual"].to_numpy(dtype=float),
            evaluation_frame["forecast"].to_numpy(dtype=float),
            label=self.name,
        )


class NaiveLast7(BaselineModel):
    name = "NaiveLast7"

    def predict(self, history: np.ndarray, horizon: int) -> np.ndarray:
        last_window = history[-7:] if len(history) >= 7 else history
        value = max(float(np.mean(last_window)), 0.0)
        return np.full(horizon, value)


class SeasonalNaive(BaselineModel):
    name = "SeasonalNaive"

    def __init__(self, period: int = 7, n_seasons: int = 4) -> None:
        self.period = period
        self.n_seasons = n_seasons

    def predict(self, history: np.ndarray, horizon: int) -> np.ndarray:
        forecast = np.zeros(horizon)
        for step in range(horizon):
            values = []
            for season in range(1, self.n_seasons + 1):
                index = len(history) - (season * self.period) + (step % self.period)
                if 0 <= index < len(history):
                    values.append(history[index])
            forecast[step] = max(float(np.mean(values)) if values else 0.0, 0.0)
        return forecast


class MovingAverage(BaselineModel):
    name = "MovingAverage"

    def __init__(self, window: int = 28) -> None:
        self.window = window

    def predict(self, history: np.ndarray, horizon: int) -> np.ndarray:
        window = history[-self.window :] if len(history) >= self.window else history
        value = max(float(np.mean(window)), 0.0)
        return np.full(horizon, value)


def run_all_baselines(
    series_df: pd.DataFrame,
    id_col: str = "id",
    target_col: str = "target",
    horizon: int = 28,
) -> dict[str, dict[str, float]]:
    baselines = [NaiveLast7(), SeasonalNaive(), MovingAverage()]
    results: dict[str, dict[str, float]] = {}
    for baseline in baselines:
        logger.info("Running baseline: %s", baseline.name)
        results[baseline.name] = baseline.evaluate(series_df, id_col=id_col, target_col=target_col, horizon=horizon)
    return results


def build_all_baseline_forecasts(
    series_df: pd.DataFrame,
    id_col: str = "id",
    target_col: str = "target",
    day_col: str = "d",
    horizon: int = 28,
    id_columns: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    baselines = [NaiveLast7(), SeasonalNaive(), MovingAverage()]
    forecasts: dict[str, pd.DataFrame] = {}
    for baseline in baselines:
        forecasts[baseline.name] = baseline.predict_frame(
            series_df,
            id_col=id_col,
            target_col=target_col,
            day_col=day_col,
            horizon=horizon,
            id_columns=id_columns,
        )
    return forecasts
