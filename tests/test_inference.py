from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from m5_forecasting.artifact import ForecastArtifact, save_artifact
from m5_forecasting.inference import select_forecasts


def build_artifact() -> ForecastArtifact:
    return ForecastArtifact(
        created_at="2026-03-31T00:00:00Z",
        project_name="m5-demand-forecasting",
        project_version="1.1.0",
        forecast_mode="future",
        config={},
        training_summary={"forecast_horizon": 3},
        baseline_metrics={"NaiveLast7": {"RMSE": 1.0}},
        backtest_metrics={"RMSE": 1.0, "RMSE_log": 0.1, "SMAPE (%)": 5.0, "MAE": 0.5},
        feature_columns=["lag_7"],
        forecast_frame=pd.DataFrame(
            [
                {"id": "item_b", "d": "d_10", "forecast": 4.0},
                {"id": "item_a", "d": "d_9", "forecast": 1.0},
                {"id": "item_a", "d": "d_10", "forecast": 2.0},
                {"id": "item_b", "d": "d_9", "forecast": 3.0},
            ]
        ),
        backtest_frame=pd.DataFrame(
            [{"id": "item_a", "d": "d_8", "forecast": 1.5, "actual": 1.0}]
        ),
        item_catalog=pd.DataFrame(
            [
                {"id": "item_a", "item_id": "A", "dept_id": "FOODS", "cat_id": "FOODS", "store_id": "CA_1", "state_id": "CA"},
                {"id": "item_b", "item_id": "B", "dept_id": "FOODS", "cat_id": "FOODS", "store_id": "CA_1", "state_id": "CA"},
            ]
        ),
    )


class InferenceTests(unittest.TestCase):
    def test_select_forecasts_orders_days_numerically(self) -> None:
        artifact = build_artifact()
        selected = select_forecasts(artifact, item_ids=["item_a"], horizon=2)
        self.assertEqual(selected["d"].tolist(), ["d_9", "d_10"])

    def test_artifact_round_trip(self) -> None:
        artifact = build_artifact()
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "artifact.pkl"
            save_artifact(artifact, path)
            self.assertTrue(path.exists())


if __name__ == "__main__":
    unittest.main()
