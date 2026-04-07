from __future__ import annotations

import unittest

import numpy as np

from m5_forecasting.metrics import evaluate_predictions, smape


class MetricsTests(unittest.TestCase):
    def test_smape_handles_all_zero_series(self) -> None:
        self.assertEqual(smape(np.array([0.0, 0.0]), np.array([0.0, 0.0])), 0.0)

    def test_evaluate_predictions_returns_expected_keys(self) -> None:
        metrics = evaluate_predictions(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.5, 2.5]))
        self.assertEqual(set(metrics.keys()), {"RMSE", "RMSE_log", "SMAPE (%)", "MAE"})


if __name__ == "__main__":
    unittest.main()
