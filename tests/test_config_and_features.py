from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from m5_forecasting.config import PROJECT_ROOT, load_settings
from m5_forecasting.features import preprocess_calendar
from m5_forecasting.preprocessing import M5Tables
from m5_forecasting.training import (
    _attach_baseline_wrmsse,
    _blend_predictions,
    _build_group_data,
    _compute_wrmsse,
    _run_all_group_levels,
    _train_predict_cv,
    resolve_item_model_params,
)


class ConfigAndFeatureTests(unittest.TestCase):
    def tearDown(self) -> None:
        load_settings.cache_clear()

    def test_repository_config_loads(self) -> None:
        settings = load_settings(PROJECT_ROOT / "configs" / "config.yaml")
        self.assertEqual(settings.monitoring.alert_wrmsse_threshold, 0.75)
        self.assertEqual(settings.azure.compute_vm_size, "Standard_DS3_v2")
        self.assertEqual(settings.azure.endpoint_instance_type, "Standard_DS2_v2")

    def test_smoke_config_overrides_item_model_params(self) -> None:
        settings = load_settings(PROJECT_ROOT / "configs" / "smoke_test.yaml")
        params = resolve_item_model_params(settings)

        self.assertEqual(params["objective"], "regression")
        self.assertEqual(params["learning_rate"], 0.05)
        self.assertEqual(params["num_iterations"], 5)
        self.assertEqual(params["random_state"], 2020)

    def test_preprocess_calendar_handles_missing_event_values(self) -> None:
        calendar = pd.DataFrame(
            {
                "date": pd.to_datetime(["2016-01-01", "2016-01-02", "2016-01-03"]),
                "event_name_1": pd.Series([pd.NA, "SuperBowl", pd.NA], dtype="string"),
                "event_type_1": pd.Series([pd.NA, "Sporting", pd.NA], dtype="string"),
            }
        )

        processed = preprocess_calendar(calendar)

        self.assertIn("new_event_name_1", processed.columns)
        self.assertIn("new_event_type_1", processed.columns)
        self.assertEqual(processed.loc[0, "new_event_name_1"], "SuperBowl")
        self.assertEqual(processed.loc[0, "new_event_type_1"], "Sporting")

    def test_m5_tables_expose_train_wide_alias(self) -> None:
        sales = pd.DataFrame({"id": ["item_a"], "d_1": [1.0]})
        tables = M5Tables(
            sales=sales,
            calendar=pd.DataFrame(),
            prices=pd.DataFrame(),
            submission=pd.DataFrame(),
            observed_days=["d_1"],
            future_days=[],
        )

        self.assertIs(tables.train_wide, sales)

    def test_compute_wrmsse_uses_long_backtest_frame_with_id_columns(self) -> None:
        d_columns = [f"d_{i}" for i in range(1, 31)]
        sales = pd.DataFrame(
            [
                {
                    "id": "item_a_CA_1",
                    "item_id": "item_a",
                    "dept_id": "FOODS_1",
                    "cat_id": "FOODS",
                    "store_id": "CA_1",
                    "state_id": "CA",
                    **{day: float(i) for i, day in enumerate(d_columns, start=1)},
                }
            ]
        )
        tables = M5Tables(
            sales=sales,
            calendar=pd.DataFrame(
                {
                    "d": d_columns,
                    "wm_yr_wk": [1 + ((i - 1) // 7) for i in range(1, 31)],
                }
            ),
            prices=pd.DataFrame(
                {
                    "store_id": ["CA_1"] * 5,
                    "item_id": ["item_a"] * 5,
                    "wm_yr_wk": [1, 2, 3, 4, 5],
                    "sell_price": [1.0] * 5,
                }
            ),
            submission=pd.DataFrame(),
            observed_days=d_columns,
            future_days=[],
        )
        backtest_days = d_columns[-28:]
        backtest_eval = pd.DataFrame(
            [
                {
                    "id": "item_a_CA_1",
                    "item_id": "item_a",
                    "dept_id": "FOODS_1",
                    "cat_id": "FOODS",
                    "store_id": "CA_1",
                    "state_id": "CA",
                    "d": day,
                    "forecast": float(i),
                    "actual": float(i),
                }
                for i, day in enumerate(backtest_days, start=3)
            ]
        )

        wrmsse, _, level_scores = _compute_wrmsse(backtest_eval, tables)

        self.assertEqual(wrmsse, 0.0)
        self.assertEqual(len(level_scores), 12)

    def test_attach_baseline_wrmsse_adds_wrmsse_to_all_baselines(self) -> None:
        d_columns = [f"d_{i}" for i in range(1, 36)]
        sales = pd.DataFrame(
            [
                {
                    "id": "item_a_CA_1",
                    "item_id": "item_a",
                    "dept_id": "FOODS_1",
                    "cat_id": "FOODS",
                    "store_id": "CA_1",
                    "state_id": "CA",
                    **{day: 1.0 for day in d_columns},
                }
            ]
        )
        tables = M5Tables(
            sales=sales,
            calendar=pd.DataFrame(
                {
                    "d": d_columns,
                    "wm_yr_wk": [1 + ((i - 1) // 7) for i in range(1, 36)],
                }
            ),
            prices=pd.DataFrame(
                {
                    "store_id": ["CA_1"] * 5,
                    "item_id": ["item_a"] * 5,
                    "wm_yr_wk": [1, 2, 3, 4, 5],
                    "sell_price": [1.0] * 5,
                }
            ),
            submission=pd.DataFrame(),
            observed_days=d_columns,
            future_days=[],
        )
        baseline_frame = pd.DataFrame(
            [
                {
                    "id": "item_a_CA_1",
                    "item_id": "item_a",
                    "dept_id": "FOODS_1",
                    "cat_id": "FOODS",
                    "store_id": "CA_1",
                    "state_id": "CA",
                    "d": day,
                    "target": 1.0,
                }
                for day in d_columns
            ]
        )
        actual_backtest = pd.DataFrame(
            [
                {
                    "id": "item_a_CA_1",
                    "item_id": "item_a",
                    "dept_id": "FOODS_1",
                    "cat_id": "FOODS",
                    "store_id": "CA_1",
                    "state_id": "CA",
                    "d": day,
                    "actual": 1.0,
                }
                for day in d_columns[-28:]
            ]
        )
        baseline_metrics = {
            "NaiveLast7": {"RMSE": 0.0, "RMSE_log": 0.0, "SMAPE (%)": 0.0, "MAE": 0.0},
            "SeasonalNaive": {"RMSE": 0.0, "RMSE_log": 0.0, "SMAPE (%)": 0.0, "MAE": 0.0},
            "MovingAverage": {"RMSE": 0.0, "RMSE_log": 0.0, "SMAPE (%)": 0.0, "MAE": 0.0},
        }

        enriched = _attach_baseline_wrmsse(baseline_metrics, baseline_frame, actual_backtest, tables)

        for metrics in enriched.values():
            self.assertIn("WRMSSE", metrics)
            self.assertEqual(metrics["WRMSSE"], 0.0)
            self.assertEqual(len(metrics["WRMSSE_levels"]), 12)

    def test_group_runner_does_not_pass_control_kwargs_into_data_builder(self) -> None:
        train_wide = pd.DataFrame(
            {
                "item_id": ["item_a"],
                "dept_id": ["FOODS_1"],
                "cat_id": ["FOODS"],
                "store_id": ["CA_1"],
                "state_id": ["CA"],
            }
        )
        price_wide = train_wide.copy()
        calendar = pd.DataFrame()
        short_days = [f"d_{i}" for i in range(1, 61)]
        mid_days = [f"d_{i}" for i in range(1, 91)]
        long_days = [f"d_{i}" for i in range(1, 121)]

        build_calls: list[dict] = []
        cv_calls: list[dict] = []

        def fake_build_group_data(group_id, d_cols, *_args, **kwargs):
            build_calls.append({"group_id": group_id, "kwargs": dict(kwargs), "d_cols": list(d_cols)})
            return pd.DataFrame({"d": d_cols, group_id: [group_id] * len(d_cols), "TARGET": 1.0})

        def fake_train_predict_cv(*_args, **kwargs):
            cv_calls.append(dict(kwargs))
            return pd.DataFrame({"group_id": ["ok"]})

        with patch("m5_forecasting.training._build_group_data", side_effect=fake_build_group_data), patch(
            "m5_forecasting.training._train_predict_cv", side_effect=fake_train_predict_cv
        ):
            results = _run_all_group_levels(
                train_wide=train_wide,
                price_wide=price_wide,
                calendar=calendar,
                trn_d_cols_short=short_days,
                trn_d_cols_mid=mid_days,
                trn_d_cols_long=long_days,
                forecast_horizon=28,
            )

        self.assertEqual(len(results), 10)
        self.assertEqual(len(build_calls), 10)
        self.assertEqual(len(cv_calls), 10)
        self.assertNotIn("n_cycles", build_calls[0]["kwargs"])
        self.assertNotIn("max_cv_models", build_calls[0]["kwargs"])
        self.assertEqual(cv_calls[0]["n_cycles"], 1)
        self.assertEqual(cv_calls[0]["max_cv_models"], 3)
        self.assertEqual(cv_calls[1]["n_cycles"], 3)
        all_id_build = next(call for call in build_calls if call["group_id"] == "all_id")
        all_id_cv = next(call for call in cv_calls if call["group_id"] == "all_id")
        self.assertIn("use_full_train_set", all_id_cv)
        self.assertFalse(all_id_build["kwargs"]["add_snap"])
        self.assertEqual(all_id_build["kwargs"]["cross_group"], "state_id")
        self.assertTrue(all_id_cv["use_full_train_set"])

    def test_build_group_data_handles_pandas_new_stack_behavior(self) -> None:
        train_wide = pd.DataFrame(
            {
                "item_id": ["item_a", "item_b"],
                "cat_id": ["FOODS", "FOODS"],
                "d_1": [1.0, 2.0],
                "d_2": [0.0, 3.0],
                "d_3": [4.0, 5.0],
                "d_4": [2.0, 1.0],
                "d_5": [3.0, 2.0],
                "d_6": [1.0, 1.0],
                "d_7": [2.0, 2.0],
                "d_8": [5.0, 1.0],
                "d_9": [4.0, 3.0],
                "d_10": [3.0, 4.0],
                "d_11": [2.0, 5.0],
                "d_12": [1.0, 6.0],
                "d_13": [2.0, 7.0],
                "d_14": [3.0, 8.0],
                "d_15": [4.0, 9.0],
                "d_16": [5.0, 1.0],
                "d_17": [6.0, 2.0],
                "d_18": [7.0, 3.0],
                "d_19": [8.0, 4.0],
                "d_20": [9.0, 5.0],
                "d_21": [1.0, 2.0],
                "d_22": [2.0, 3.0],
                "d_23": [3.0, 4.0],
                "d_24": [4.0, 5.0],
                "d_25": [5.0, 6.0],
                "d_26": [6.0, 7.0],
                "d_27": [7.0, 8.0],
                "d_28": [8.0, 9.0],
                "d_29": [9.0, 1.0],
                "d_30": [1.0, 2.0],
            }
        )
        price_wide = train_wide.copy()
        calendar = pd.DataFrame({"d": [f"d_{i}" for i in range(1, 31)]})

        with patch("m5_forecasting.training.fe_group", side_effect=lambda data, **_kwargs: data), patch(
            "m5_forecasting.training.map_calendar_data", side_effect=lambda data, *_args, **_kwargs: data
        ):
            result = _build_group_data(
                group_id="item_id",
                trn_d_cols=[f"d_{i}" for i in range(1, 31)],
                train_wide=train_wide,
                price_wide=price_wide,
                calendar=calendar,
            )

        self.assertFalse(result.empty)
        self.assertIn("TARGET", result.columns)
        self.assertIn("cnt", result.columns)

    def test_build_group_data_encodes_string_calendar_features_for_lightgbm(self) -> None:
        train_wide = pd.DataFrame(
            {
                "item_id": ["item_a", "item_b"],
                **{f"d_{i}": [float(i), float(i + 1)] for i in range(1, 31)},
            }
        )
        price_wide = train_wide.copy()
        calendar = pd.DataFrame({"d": [f"d_{i}" for i in range(1, 31)]})

        def fake_map_calendar_data(data, *_args, **_kwargs):
            data = data.copy()
            data["event_name_1"] = pd.Series(["Holiday"] * len(data), dtype="string")
            data["new_event_name_1"] = pd.Series(["Promo"] * len(data), dtype="str")
            return data

        with patch("m5_forecasting.training.fe_group", side_effect=lambda data, **_kwargs: data), patch(
            "m5_forecasting.training.map_calendar_data", side_effect=fake_map_calendar_data
        ):
            result = _build_group_data(
                group_id="item_id",
                trn_d_cols=[f"d_{i}" for i in range(1, 31)],
                train_wide=train_wide,
                price_wide=price_wide,
                calendar=calendar,
            )

        self.assertTrue(pd.api.types.is_numeric_dtype(result["event_name_1"]))
        self.assertTrue(pd.api.types.is_numeric_dtype(result["new_event_name_1"]))

    def test_group_recursive_forecast_upcasts_target_before_prediction_writeback(self) -> None:
        rows = []
        for idx, day in enumerate([f"d_{i}" for i in range(1, 8)], start=1):
            rows.append(
                {
                    "item_id": "item_a",
                    "d": day,
                    "TARGET": np.float32(idx),
                    "feature_1": float(idx),
                }
            )
        data = pd.DataFrame(rows)

        class FakeModel:
            def predict(self, features):
                return np.full(len(features), 1.5, dtype=float)

        class FakeDataset:
            def __init__(self, *args, **kwargs):
                self.args = args
                self.kwargs = kwargs

        class FakeLGB:
            Dataset = FakeDataset
            train_calls: list[dict] = []

            @staticmethod
            def train(*_args, **kwargs):
                FakeLGB.train_calls.append(dict(kwargs))
                return FakeModel()

            @staticmethod
            def early_stopping(*_args, **_kwargs):
                return object()

            @staticmethod
            def log_evaluation(*_args, **_kwargs):
                return object()

        class FakeStratifiedKFold:
            def __init__(self, *args, **kwargs):
                self.args = args
                self.kwargs = kwargs

            def split(self, X, y=None):
                yield np.array([0, 1, 2]), np.array([3, 4])

        with patch("m5_forecasting.training._lgb", return_value=FakeLGB()), patch(
            "m5_forecasting.training.StratifiedKFold", FakeStratifiedKFold
        ):
            result = _train_predict_cv(
                data=data,
                group_id="item_id",
                params={"objective": "rmse", "metric": "rmse", "num_iterations": 1},
                forecast_horizon=2,
                n_splits=2,
                log=False,
                max_cv_models=1,
                n_cycles=1,
            )

        self.assertFalse(result.empty)
        self.assertTrue((result.filter(regex=r"^d_").to_numpy(dtype=float) >= 0).all())
        self.assertEqual(FakeLGB.train_calls[0]["num_boost_round"], 1)

    def test_blend_predictions_uses_thresholded_item_dollar_component(self) -> None:
        item_preds = pd.DataFrame(
            [
                {
                    "id": "item_a",
                    "item_id": "item_a",
                    "dept_id": "FOODS_1",
                    "cat_id": "FOODS",
                    "store_id": "CA_1",
                    "state_id": "CA",
                    "d": "d_1",
                    "forecast": 0.04,
                    "price": 2.0,
                }
            ]
        )
        group_preds = {
            "dept_idXstore_id": pd.DataFrame({"dept_idXstore_id": ["FOODS_1XCA_1"], "d_1": [0.0]}),
            "cat_idXstore_id": pd.DataFrame({"cat_idXstore_id": ["FOODSXCA_1"], "d_1": [0.0]}),
            "dept_id": pd.DataFrame({"dept_id": ["FOODS_1"], "d_1": [0.0]}),
            "dept_idXstate_id": pd.DataFrame({"dept_idXstate_id": ["FOODS_1XCA"], "d_1": [0.0]}),
            "store_id": pd.DataFrame({"store_id": ["CA_1"], "d_1": [0.0]}),
            "cat_id": pd.DataFrame({"cat_id": ["FOODS"], "d_1": [0.0]}),
            "all_id": pd.DataFrame({"all_id": ["all_id"], "d_1": [0.0]}),
            "item_id": pd.DataFrame({"item_id": ["item_a"], "d_1": [0.0]}),
        }

        blended = _blend_predictions(item_preds, group_preds, ["d_1"])

        self.assertEqual(float(blended.loc[0, "forecast"]), 0.0)


if __name__ == "__main__":
    unittest.main()
