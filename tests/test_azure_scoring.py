from __future__ import annotations

import json
import os
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from m5_forecasting import azure_scoring
from m5_forecasting.artifact import ForecastArtifact, save_artifact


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
                {"id": "item_a", "d": "d_1", "forecast": 1.1},
                {"id": "item_a", "d": "d_2", "forecast": 1.2},
            ]
        ),
        backtest_frame=pd.DataFrame(
            [{"id": "item_a", "d": "d_0", "forecast": 1.0, "actual": 0.9}]
        ),
        item_catalog=pd.DataFrame(
            [{"id": "item_a", "item_id": "A", "dept_id": "FOODS", "cat_id": "FOODS", "store_id": "CA_1", "state_id": "CA"}]
        ),
    )


class AzureScoringTests(unittest.TestCase):
    def test_run_uses_azureml_model_dir(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            model_dir = temp_path / "mounted-model"
            model_dir.mkdir(parents=True, exist_ok=True)
            artifact_path = model_dir / "lgbm_m5.pkl"
            save_artifact(build_artifact(), artifact_path)

            config_path = temp_path / "config.yaml"
            config_path.write_text(
                textwrap.dedent(
                    """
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
                      output_dir: ./models
                      artifact_name: lgbm_m5.pkl
                      ensemble_size: 1
                      lgbm_base:
                        objective: regression
                    monitoring:
                      enabled: true
                      metrics_file: ./logs/metrics.jsonl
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

            with mock.patch.dict(
                os.environ,
                {
                    "CONFIG_PATH": str(config_path),
                    "AZUREML_MODEL_DIR": str(model_dir),
                },
                clear=False,
            ):
                azure_scoring._service = None
                result = azure_scoring.run(json.dumps({"item_ids": ["item_a"], "horizon": 2}))

            self.assertEqual(result["forecasts"]["item_a"], [1.1, 1.2])
            self.assertEqual(result["forecast_days"], ["d_1", "d_2"])


if __name__ == "__main__":
    unittest.main()
