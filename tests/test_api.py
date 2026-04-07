from __future__ import annotations

import tempfile
import textwrap
import unittest
from pathlib import Path

import pandas as pd

from m5_forecasting.api import create_app
from m5_forecasting.artifact import ForecastArtifact, save_artifact

try:
    from fastapi.testclient import TestClient
except Exception:  # pragma: no cover - depends on environment extras
    TestClient = None


def build_artifact() -> ForecastArtifact:
    return ForecastArtifact(
        created_at="2026-03-31T00:00:00Z",
        project_name="m5-demand-forecasting",
        project_version="1.1.0",
        forecast_mode="future",
        config={},
        training_summary={"forecast_horizon": 2, "feature_count": 4},
        baseline_metrics={"NaiveLast7": {"RMSE": 1.0, "RMSE_log": 0.1, "SMAPE (%)": 5.0, "MAE": 0.5}},
        backtest_metrics={"RMSE": 1.0, "RMSE_log": 0.1, "SMAPE (%)": 5.0, "MAE": 0.5},
        feature_columns=["lag_7", "rolling_mean_7"],
        forecast_frame=pd.DataFrame(
            [
                {"id": "item_a", "d": "d_1", "forecast": 1.1},
                {"id": "item_a", "d": "d_2", "forecast": 1.2},
                {"id": "item_b", "d": "d_1", "forecast": 2.1},
                {"id": "item_b", "d": "d_2", "forecast": 2.2},
            ]
        ),
        backtest_frame=pd.DataFrame(
            [{"id": "item_a", "d": "d_0", "forecast": 1.0, "actual": 0.9}]
        ),
        item_catalog=pd.DataFrame(
            [
                {"id": "item_a", "item_id": "A", "dept_id": "FOODS", "cat_id": "FOODS", "store_id": "CA_1", "state_id": "CA"},
                {"id": "item_b", "item_id": "B", "dept_id": "FOODS", "cat_id": "FOODS", "store_id": "CA_1", "state_id": "CA"},
            ]
        ),
    )


@unittest.skipIf(TestClient is None, "fastapi test client is unavailable in this environment")
class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        temp_path = Path(self.temp_dir.name)

        artifact_path = temp_path / "artifact.pkl"
        save_artifact(build_artifact(), artifact_path)

        config_path = temp_path / "config.yaml"
        config_path.write_text(
            textwrap.dedent(
                f"""
                project:
                  name: m5-demand-forecasting
                  version: "1.1.0"
                  forecast_horizon: 2
                data:
                  path: ./data
                  train_file: sales_train_evaluation.csv
                  calendar_file: calendar.csv
                  prices_file: sell_prices.csv
                  submission_file: sample_submission.csv
                  lookback_item: 140
                model:
                  output_dir: {temp_path.as_posix()}
                  artifact_name: artifact.pkl
                  ensemble_size: 1
                  lgbm_base:
                    objective: regression
                monitoring:
                  enabled: true
                  metrics_file: {str((temp_path / "metrics.jsonl").as_posix())}
                  dashboard_port: 8050
                  alert_smape_threshold: 25.0
                  alert_mae_threshold: 5.0
                azure:
                  subscription_id: ""
                  resource_group: ""
                  workspace_name: ""
                  compute_cluster: cpu-cluster
                  compute_vm_size: Standard_DS3_v2
                  compute_min_nodes: 0
                  compute_max_nodes: 4
                  environment_name: env
                  experiment_name: exp
                  model_name: model
                  endpoint_name: endpoint
                  deployment_name: deployment
                api:
                  host: 127.0.0.1
                  port: 8000
                  cors_origins: []
                """
            ).strip()
            + "\n",
            encoding="utf-8",
        )

        self.client = TestClient(create_app(config_path=config_path, model_path=artifact_path))

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_health_endpoint(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    def test_predict_endpoint_returns_unknown_ids(self) -> None:
        response = self.client.post("/predict", json={"item_ids": ["item_a", "missing"], "horizon": 2})
        payload = response.json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["forecasts"]["item_a"], [1.1, 1.2])
        self.assertEqual(payload["unknown_item_ids"], ["missing"])

    def test_items_endpoint(self) -> None:
        response = self.client.get("/items")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["item_ids"], ["item_a", "item_b"])


if __name__ == "__main__":
    unittest.main()
