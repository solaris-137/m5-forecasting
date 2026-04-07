from __future__ import annotations

import tempfile
import textwrap
import unittest
from pathlib import Path

import pandas as pd

from m5_forecasting.artifact import ForecastArtifact, save_artifact
from m5_forecasting.config import load_settings
from m5_forecasting.service import ForecastService


def build_artifact() -> ForecastArtifact:
    return ForecastArtifact(
        created_at="2026-04-01T00:00:00Z",
        project_name="m5-demand-forecasting",
        project_version="1.1.0",
        forecast_mode="future",
        config={},
        training_summary={"forecast_horizon": 2},
        baseline_metrics={"NaiveLast7": {"RMSE": 1.0}},
        backtest_metrics={"RMSE": 1.0, "RMSE_log": 0.1, "SMAPE (%)": 5.0, "MAE": 0.5},
        feature_columns=["lag_7"],
        forecast_frame=pd.DataFrame(
            [
                {"id": "item_a", "d": "d_10", "forecast": 2.0},
                {"id": "item_a", "d": "d_9", "forecast": 1.0},
                {"id": "item_b", "d": "d_9", "forecast": 3.0},
                {"id": "item_b", "d": "d_10", "forecast": 4.0},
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


class ServiceTests(unittest.TestCase):
    def test_predict_caps_horizon_and_orders_days_numerically(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            artifact_path = temp_path / "artifact.pkl"
            save_artifact(build_artifact(), artifact_path)

            config_path = temp_path / "config.yaml"
            config_path.write_text(
                textwrap.dedent(
                    f"""
                    project:
                      name: m5-demand-forecasting
                      version: "1.1.0"
                      forecast_horizon: 28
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
                      data_asset_name: m5-data
                      compute_cluster: cpu-cluster
                      compute_vm_size: Standard_DS3_v2
                      compute_min_nodes: 0
                      compute_max_nodes: 4
                      training_environment_name: train-env
                      inference_environment_name: infer-env
                      experiment_name: exp
                      model_name: model
                      endpoint_name: endpoint
                      deployment_name: deployment
                      endpoint_instance_type: Standard_DS3_v2
                      endpoint_instance_count: 1
                    api:
                      host: 127.0.0.1
                      port: 8000
                      cors_origins: []
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )

            settings = load_settings(config_path)
            service = ForecastService(settings=settings, artifact_path=artifact_path)
            payload = service.predict(["item_a", "missing"], horizon=5)

            self.assertEqual(payload["horizon"], 2)
            self.assertEqual(payload["forecast_days"], ["d_9", "d_10"])
            self.assertEqual(payload["forecasts"]["item_a"], [1.0, 2.0])
            self.assertEqual(payload["unknown_item_ids"], ["missing"])


if __name__ == "__main__":
    unittest.main()
