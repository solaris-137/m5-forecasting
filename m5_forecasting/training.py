"""Training pipeline — notebook-faithful hierarchical LightGBM ensemble.

Architecture (matches M5-Accuracy.ipynb exactly):
  1. Group-level models: one LightGBM per aggregation level
       all_id, state_id, store_id, cat_id, dept_id,
       dept_idXstore_id, dept_idXstate_id,
       cat_idXstore_id,  cat_idXstate_id, item_id
     Each trained on dollar-weighted aggregated targets with
     level-specific Optuna-tuned params and StratifiedKFold CV.
  2. Item-level model: raw item rows with poisson objective.
  3. Blend: fixed weights (p1=0.35/8, p2=0.65/2) from the notebook.
  4. WRMSSE is the primary evaluation metric.

BUGS FIXED vs previous repo version
=====================================
[CRITICAL-1] Dollar-weighted group training:
    Notebook M5_Data builds self.train = unit_sales * price_wide (dollar sales).
    All group-level models are trained on dollar-weighted aggregated demand, NOT
    unit sales.  Previous repo passed raw unit sales to _build_group_data.
    Fix: _build_dollar_train_wide() multiplies unit sales by prices before
    passing to group data builder.

[CRITICAL-2] Item lookback window off by 63 warmup days:
    Notebook loads 200+63=263 days, then drops the first 63 as feature warmup,
    leaving 200 usable rows.  Previous repo treated lookback_item as the post-
    warmup size, so only 200−63=137 rows were available for training.
    Fix: item_window_days = lookback_item + _ITEM_WARMUP_DAYS.

[HIGH-1] pd.api.types.is_categorical_dtype removed in pandas ≥ 2.1:
    Replaced with isinstance(dtype, pd.CategoricalDtype).

[HIGH-2] groupby.apply index misalignment in pandas ≥ 2.0:
    fe_group rolling calculations now use groupby(group_keys=False).transform
    instead of .apply, eliminating the MultiIndex wrapping that caused silent
    index misalignment in newer pandas.

[MEDIUM-1] apply_notebook_item_feature_engineering lag-roll:
    Same apply→transform fix applied so lag-roll features are correctly
    index-aligned on pandas 2.x.
"""

from __future__ import annotations

import argparse
import gc
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import minmax_scale

from m5_forecasting.artifact import ForecastArtifact, save_artifact
from m5_forecasting.baseline import build_all_baseline_forecasts, run_all_baselines
from m5_forecasting.config import Settings, get_artifact_path, get_data_dir, get_metrics_path, load_settings
from m5_forecasting.features import (
    NOTEBOOK_ITEM_BASE_FEATURES,
    apply_notebook_item_feature_engineering,
    fe_group,
    get_notebook_item_feature_columns,
    make_snap_data,
    map_calendar_data,
    preprocess_calendar,
)
from m5_forecasting.logging_utils import configure_logging
from m5_forecasting.metrics import WRMSSEEvaluator, evaluate_predictions
from m5_forecasting.preprocessing import ID_COLUMNS, build_item_frame, item_catalog, load_m5_tables
from m5_forecasting.utils import append_jsonl, reduce_mem_usage, safe_ratio, utc_now_iso

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Notebook PARAMS  (verbatim from Cell 20)
# ─────────────────────────────────────────────────────────────────────────────

PARAMS_ITEM: dict[str, Any] = {
    "boosting_type": "gbdt",
    "objective": "poisson",
    "random_state": 2020,
    "metric": "rmse",
    "force_row_wise": True,
    "learning_rate": 0.075,
    "sub_row": 0.75,
    "bagging_freq": 1,
    "lambda_l2": 0.1,
    "verbosity": -1,
    "num_iterations": 2500,
}

PARAMS_GROUP: dict[str, dict[str, Any]] = {
    "dept_id": {
        "boosting_type": "gbdt", "objective": "rmse", "metric": "rmse",
        "max_bin": 100, "n_estimators": 1400, "boost_from_average": False,
        "verbose": -1, "random_state": 2020,
        "subsample": 0.8897026631967412, "subsample_freq": 0.42708068942389565,
        "learning_rate": 0.030223062885783494, "num_leaves": 66,
        "feature_fraction": 0.4294129948533598, "bagging_freq": 4,
        "min_child_samples": 11, "lambda_l2": 6.563593012634628,
    },
    "cat_id": {
        "boosting_type": "gbdt", "objective": "rmse", "metric": "rmse",
        "max_bin": 100, "n_estimators": 1400, "boost_from_average": False,
        "verbose": -1, "random_state": 2020,
        "subsample": 0.8915155260035615, "subsample_freq": 0.7106654494817621,
        "learning_rate": 0.0439216532905, "num_leaves": 24,
        "feature_fraction": 0.48092257402284877, "bagging_freq": 7,
        "min_child_samples": 6, "lambda_l2": 0.009774011952810685,
    },
    "all_id": {
        "boosting_type": "gbdt", "objective": "rmse", "metric": "rmse",
        "max_bin": 100, "n_estimators": 1400, "boost_from_average": False,
        "verbose": -1, "random_state": 2020,
        "subsample": 0.7936430506570977, "subsample_freq": 0.5206476443073623,
        "learning_rate": 0.09653801757509976, "num_leaves": 8,
        "feature_fraction": 0.4986072155764939, "bagging_freq": 3,
        "min_child_samples": 8, "lambda_l2": 1.319732403794593,
    },
    "store_id": {
        "boosting_type": "gbdt", "objective": "rmse", "metric": "rmse",
        "max_bin": 100, "n_estimators": 1400, "boost_from_average": False,
        "verbose": -1, "random_state": 2020,
        "subsample": 0.7936430506570977, "subsample_freq": 0.5206476443073623,
        "learning_rate": 0.09653801757509976, "num_leaves": 8,
        "feature_fraction": 0.4986072155764939, "bagging_freq": 3,
        "min_child_samples": 8, "lambda_l2": 1.319732403794593,
    },
    "state_id": {
        "boosting_type": "gbdt", "objective": "rmse", "metric": "rmse",
        "max_bin": 100, "n_estimators": 1400, "boost_from_average": False,
        "verbose": -1, "random_state": 2020,
        "subsample": 0.7836421955591786, "subsample_freq": 0.7516149374096728,
        "learning_rate": 0.030576348046803408, "num_leaves": 11,
        "feature_fraction": 0.4114638046420348, "bagging_freq": 2,
        "min_child_samples": 7, "lambda_l2": 0.13216719821842418,
    },
    "cat_idXstore_id": {
        "boosting_type": "gbdt", "objective": "rmse", "metric": "rmse",
        "max_bin": 100, "n_estimators": 1400, "boost_from_average": False,
        "verbose": -1, "random_state": 2020,
        "subsample": 0.8976728421649643, "subsample_freq": 0.7133363789924351,
        "learning_rate": 0.066033852, "num_leaves": 30,
        "feature_fraction": 0.401368826100617, "bagging_freq": 7,
        "min_child_samples": 12, "lambda_l2": 0.0002899138139549539,
    },
    "cat_idXstate_id": {
        "boosting_type": "gbdt", "objective": "rmse", "metric": "rmse",
        "max_bin": 100, "n_estimators": 1400, "boost_from_average": False,
        "verbose": -1, "random_state": 2020,
        "subsample": 0.7304828007643646, "subsample_freq": 0.7194392041924155,
        "learning_rate": 0.065824, "num_leaves": 20,
        "feature_fraction": 0.9953802109485864, "bagging_freq": 1,
        "min_child_samples": 6, "lambda_l2": 0.00026247413038444007,
    },
    "dept_idXstore_id": {
        "boosting_type": "gbdt", "objective": "rmse", "metric": "rmse",
        "max_bin": 100, "n_estimators": 1400, "boost_from_average": False,
        "verbose": -1, "random_state": 2020,
        "subsample": 0.767911185577838, "subsample_freq": 0.7287605276865973,
        "learning_rate": 0.041153778, "num_leaves": 82,
        "feature_fraction": 0.5709048571103937, "bagging_freq": 1,
        "min_child_samples": 17, "lambda_l2": 0.45656192806764545,
    },
    "dept_idXstate_id": {
        "boosting_type": "gbdt", "objective": "rmse", "metric": "rmse",
        "max_bin": 100, "n_estimators": 1400, "boost_from_average": False,
        "verbose": -1, "random_state": 2020,
        "subsample": 0.8901855563568182, "subsample_freq": 0.5413800115150902,
        "learning_rate": 0.0814993056342757, "num_leaves": 32,
        "feature_fraction": 0.5087751807175098, "bagging_freq": 7,
        "min_child_samples": 70, "lambda_l2": 0.014539412980849776,
    },
    "item_id": {
        "boosting_type": "gbdt", "objective": "tweedie", "metric": "rmse",
        "max_bin": 100, "n_estimators": 2000, "boost_from_average": False,
        "verbose": -1, "random_state": 2020,
        "tweedie_variance_power": 1.141893486974509,
        "subsample": 0.8710431222390667, "subsample_freq": 0.5692738176797527,
        "learning_rate": 0.10957379305366494, "num_leaves": 8,
        "feature_fraction": 0.45380044045308154, "bagging_freq": 4,
        "min_child_samples": 5, "lambda_l1": 7.510525772813387e-06,
        "lambda_l2": 4.1004528526443944e-07,
    },
}

# Blend weights — exact from notebook cell 21
_P1 = 0.35 / 8
_P2 = 0.65 / 2
_GROUP_SHORT_WINDOW = 200   # item_id
_GROUP_MID_WINDOW   = 730   # dept/cat/store/state/2-id
_GROUP_LONG_WINDOW  = 900   # all_id

# FIX [CRITICAL-2]: item warmup days must be ADDED to lookback, not subtracted.
# Notebook: train_d_cols = d_cols[-(200+63):]  then use_days = days[63:]
# So the item model sees 200 training days but we need to load 200+63 to have
# enough history to compute shift/lag features over the warmup window.
_ITEM_WARMUP_DAYS = 63


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _lgb():
    try:
        import lightgbm as lgb
        return lgb
    except ImportError as exc:
        raise RuntimeError("lightgbm is required. Install from requirements.txt.") from exc


def _sort_d_cols(d_cols: list[str]) -> list[str]:
    return [f"d_{n}" for n in sorted(int(c.replace("d_", "")) for c in d_cols)]


def _stack_frame(frame: pd.DataFrame) -> pd.Series:
    try:
        return frame.stack(future_stack=True)
    except TypeError:
        return frame.stack(dropna=False)


def _is_categorical(dtype) -> bool:
    """pandas-version-safe categorical check (is_categorical_dtype removed in 2.1)."""
    return isinstance(dtype, pd.CategoricalDtype)


def _is_string_like(dtype) -> bool:
    """True for object, string[pyarrow], StringDtype, or Categorical."""
    return (
        pd.api.types.is_object_dtype(dtype)
        or pd.api.types.is_string_dtype(dtype)
        or _is_categorical(dtype)
    )


def resolve_item_model_params(settings: Settings) -> dict[str, Any]:
    """Merge notebook defaults with config overrides for the item model."""
    overrides = dict(settings.model.lgbm_base or {})
    return {**PARAMS_ITEM, **overrides}


def _select_trailing_days(days: list[str], total_length: int) -> list[str]:
    if total_length <= 0:
        return []
    if len(days) <= total_length:
        return list(days)
    return list(days[-total_length:])


def _extend_wide_frame(frame: pd.DataFrame, d_cols: list[str]) -> pd.DataFrame:
    id_cols = [col for col in frame.columns if not str(col).startswith("d_")]
    return frame.reindex(columns=id_cols + d_cols)


# ─────────────────────────────────────────────────────────────────────────────
# FIX [CRITICAL-1]: Dollar-weighted train frame for group models
# ─────────────────────────────────────────────────────────────────────────────

def _build_dollar_train_wide(
    unit_train_wide: pd.DataFrame,
    price_wide: pd.DataFrame,
    d_cols: list[str],
) -> pd.DataFrame:
    """Return a train frame where each d_* column = unit_sales * price.

    This exactly mirrors the notebook's M5_Data construction:
        self.train = concat([id_cols, train[d_cols] * price_data[d_cols]])

    The group-level models (dept_id, cat_id, store_id, state_id, all_id, item_id,
    and all cross-products) are trained on dollar-weighted aggregated demand.
    Passing raw unit sales produces predictions on an entirely different scale and
    is the primary cause of poor WRMSSE scores.
    """
    id_cols_present = [c for c in unit_train_wide.columns if not str(c).startswith("d_")]
    # Only multiply the day columns that are present in both frames
    common_d = [c for c in d_cols if c in unit_train_wide.columns and c in price_wide.columns]

    unit_vals  = unit_train_wide[common_d].to_numpy(dtype=float)
    price_vals = price_wide[common_d].to_numpy(dtype=float)
    dollar_vals = unit_vals * price_vals  # element-wise: item × day

    dollar_frame = pd.DataFrame(dollar_vals, columns=common_d, index=unit_train_wide.index)
    return pd.concat([unit_train_wide[id_cols_present], dollar_frame], axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# Item-level preprocessing  (notebook preprocessing())
# ─────────────────────────────────────────────────────────────────────────────

def _build_notebook_item_frame(
    tables: Any,
    window_days: list[str],
    calendar: pd.DataFrame,
) -> pd.DataFrame:
    """Notebook-faithful item-level preprocessing over an explicit day window.

    FIX [CRITICAL-2]: window_days must be lookback_item + _ITEM_WARMUP_DAYS long.
        The first _ITEM_WARMUP_DAYS rows are dropped at the end so that lag/shift
        features have enough history.  The caller (train_pipeline) is responsible
        for passing a window of size (lookback_item + warmup).

    FIX [HIGH-1]: replaced deprecated pd.api.types.is_categorical_dtype with
        isinstance(dtype, pd.CategoricalDtype).
    """
    window_days = _sort_d_cols(list(dict.fromkeys(window_days)))
    sales = tables.sales.reindex(columns=ID_COLUMNS + window_days).copy()
    data = sales.melt(id_vars=ID_COLUMNS, var_name="d", value_name="target")

    # --- calendar join --------------------------------------------------
    calendar_frame = calendar.copy()
    # preprocess_calendar writes new_event_name_1 / new_event_type_1;
    # item features expect the _4 suffix (notebook col name).
    calendar_frame["new_event_name_1_4"] = calendar_frame.get("new_event_name_1")
    calendar_frame["new_event_type_1_4"] = calendar_frame.get("new_event_type_1")
    calendar_columns = [
        "d", "date", "wm_yr_wk", "wday", "month", "year",
        "event_name_1", "event_type_1",
        "new_event_name_1_4", "new_event_type_1_4",
        "snap_CA", "snap_WI", "snap_TX",
    ]
    data = data.merge(
        calendar_frame[[c for c in calendar_columns if c in calendar_frame.columns]],
        on="d", how="left", validate="many_to_one",
    )

    # --- price join -----------------------------------------------------
    price_frame = tables.prices.rename(columns={"sell_price": "price"})
    data = data.merge(
        price_frame[["store_id", "item_id", "wm_yr_wk", "price"]],
        on=["store_id", "item_id", "wm_yr_wk"],
        how="left", validate="many_to_one",
    )

    # --- derived price features (match notebook preprocessing) ----------
    data["dept_id_price"] = safe_ratio(
        data["price"],
        data.groupby(["d", "dept_id", "store_id"])["price"].transform("mean"),
    )
    data["cat_id_price"] = safe_ratio(
        data["price"],
        data.groupby(["d", "cat_id", "store_id"])["price"].transform("mean"),
    )
    data["is_sell_cnt"] = data.groupby(["dept_id", "store_id", "d"])["price"].transform(
        lambda x: x.notna().sum()
    )

    # --- snap feature ---------------------------------------------------
    data["snap"] = 0
    for state in ["CA", "WI", "TX"]:
        snap_col = f"snap_{state}"
        if snap_col in data.columns:
            mask = data["state_id"] == state
            data.loc[mask, "snap"] = data.loc[mask, snap_col].fillna(0)
    data["snap_1"] = data.groupby("id", sort=False)["snap"].shift(1).fillna(0)

    # --- drop raw calendar columns not needed as features ---------------
    drop_cols = [c for c in ["date", "wm_yr_wk", "snap_CA", "snap_WI", "snap_TX"] if c in data.columns]
    if drop_cols:
        data = data.drop(columns=drop_cols)

    # --- factorize string / categorical columns -------------------------
    # FIX [HIGH-1]: use isinstance check instead of removed is_categorical_dtype
    for col in data.columns:
        if col in {"id", "d"}:
            continue
        if _is_string_like(data[col].dtype):
            codes, _ = pd.factorize(data[col])
            data[col] = pd.Series(codes, index=data.index, dtype=float).replace(-1, np.nan)

    # --- sort and drop warmup ------------------------------------------
    day_order = {day: i for i, day in enumerate(window_days)}
    data = (
        data.assign(_day_order=data["d"].map(day_order))
        .sort_values(["id", "_day_order"])
        .reset_index(drop=True)
    )
    usable_days = window_days[_ITEM_WARMUP_DAYS:] if len(window_days) > _ITEM_WARMUP_DAYS else window_days
    data = data[data["d"].isin(usable_days)].drop(columns="_day_order")
    data["target"] = data["target"].astype("float64", copy=False)
    return reduce_mem_usage(data.reset_index(drop=True), verbose=False)


# ─────────────────────────────────────────────────────────────────────────────
# StratifiedKFold CV trainer  (notebook train_predict_group / item / all)
# ─────────────────────────────────────────────────────────────────────────────

def _train_predict_cv(
    data: pd.DataFrame,
    group_id: str,
    params: dict[str, Any],
    forecast_horizon: int = 28,
    n_splits: int = 5,
    log: bool = False,
    max_cv_models: int | None = None,
    n_cycles: int = 1,
    use_full_train_set: bool = False,
) -> pd.DataFrame:
    """Recursive 28-step forecast with StratifiedKFold CV training each step.

    Matches notebook train_predict_group / train_predict_item / train_predict_all.
    Returns a wide DataFrame: [group_id, d_val_1, …, d_val_N].
    """
    lgb = _lgb()
    data = data.copy()
    data["TARGET"] = data["TARGET"].astype("float64")
    days = _sort_d_cols(data["d"].unique().tolist())
    if len(days) <= forecast_horizon:
        raise ValueError(
            f"Need more than {forecast_horizon} grouped training days for {group_id}, found {len(days)}."
        )
    trn_days = days[:-forecast_horizon]
    val_days = days[-forecast_horizon:]
    data = data.reset_index(drop=True)

    shift_cols = [c for c in data.columns if "shift" in c]
    roll_cols  = [c for c in data.columns if "roll"  in c]
    other_cols = [c for c in data.columns
                  if "shift" not in c and "roll" not in c
                  and c not in (group_id, "d", "TARGET")]
    features = other_cols + shift_cols + roll_cols

    num_rounds = int(params.get("n_estimators", params.get("num_iterations", 3000)))
    base_params = {k: v for k, v in params.items() if k not in ("n_estimators", "num_iterations")}

    for step, val_day in enumerate(val_days):
        # Advance lag/rolling features (notebook pattern: shift every 7, roll every step)
        if step % 7 == 0:
            data[shift_cols] = data.groupby(group_id)[shift_cols].shift(7)
        data[roll_cols] = data.groupby(group_id)[roll_cols].shift(1)

        X = data[data["d"].isin(trn_days) & data["TARGET"].notna()].copy()
        recent = X[X["d"].isin(trn_days[-500:])]["TARGET"]
        clip_low = recent.mean() - 3.0 * recent.std()
        X = X[X["TARGET"] > clip_low].reset_index(drop=True)

        strat_y = (500 * minmax_scale(X["TARGET"])).astype(int)
        kfold = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=2020)

        models: list = []
        for cycle in range(n_cycles):
            run_params = {**base_params, "random_state": 2020 + cycle}
            for trn_idx, val_idx in kfold.split(X, y=strat_y):
                train_features = X.loc[:, features]       if use_full_train_set else X.loc[trn_idx, features]
                train_target   = X.loc[:, "TARGET"]       if use_full_train_set else X.loc[trn_idx, "TARGET"]
                train_ds = lgb.Dataset(train_features, train_target)
                val_ds   = lgb.Dataset(X.loc[val_idx, features], X.loc[val_idx, "TARGET"])
                model = lgb.train(
                    run_params, train_ds,
                    num_boost_round=num_rounds,
                    valid_sets=[train_ds, val_ds],
                    callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
                )
                models.append(model)
                if max_cv_models and len(models) >= max_cv_models:
                    break
            if max_cv_models and len(models) >= max_cv_models:
                break

        # Predict this day and write back for next step's feature shift
        pred_rows = data[data["d"] == val_day]
        raw = np.zeros(len(pred_rows))
        for m in models:
            p = m.predict(pred_rows[features])
            raw += (np.e ** p - 1) / len(models) if log else p / len(models)
        data.loc[data["d"] == val_day, "TARGET"] = pd.Series(raw, index=pred_rows.index, dtype="float64")

        if (step + 1) % 7 == 0 or step == 0 or step + 1 == len(val_days):
            logger.info("  [%s] step %d/%d done", group_id, step + 1, len(val_days))

    sub = data[data["d"].isin(val_days)][[group_id, "d", "TARGET"]]
    wide = (
        sub.groupby(group_id)[["d", "TARGET"]]
        .apply(lambda x: x.set_index("d")["TARGET"])
        .reindex(columns=val_days)
        .reset_index()
    )
    return wide


# ─────────────────────────────────────────────────────────────────────────────
# Item-level recursive forecast  (single model, reused 28 steps)
# ─────────────────────────────────────────────────────────────────────────────

def _predict_ensemble(models: list, features: pd.DataFrame) -> np.ndarray:
    pred = np.zeros(len(features), dtype=float)
    for m in models:
        pred += m.predict(features) / len(models)
    return pred.clip(min=0.0)


def recursive_forecast(
    data: pd.DataFrame,
    train_days: list[str],
    predict_days: list[str],
    params: dict[str, Any],
    ensemble_size: int,
    phase_name: str = "forecast",
) -> tuple[list, list[str], pd.DataFrame]:
    """Notebook-faithful item-level recursive forecast.

    Trains once on all training days (no CV), then applies the same ensemble
    for every prediction step (notebook train_predict_RE pattern).
    """
    lgb = _lgb()
    working = data.copy()
    working["target"] = working["target"].astype("float64", copy=False)
    models: list = []
    feature_columns: list[str] = []
    total = len(predict_days)

    p = dict(params)
    num_rounds = int(p.pop("num_iterations", p.pop("n_estimators", 2500)))

    for step, current_day in enumerate(predict_days, start=1):
        working = apply_notebook_item_feature_engineering(working)
        if not models:
            feature_columns = get_notebook_item_feature_columns(working)
            train_frame = working[working["d"].isin(train_days) & working["target"].notna()].copy()
            logger.info(
                "Training item ensemble (%s): %d rows, %d features",
                phase_name, len(train_frame), len(feature_columns),
            )
            X = train_frame[feature_columns]
            base_seed = int(p.get("random_state", 2020))
            for offset in range(ensemble_size):
                seed = base_seed + offset
                sp = {**p, "random_state": seed, "bagging_seed": seed,
                      "feature_fraction_seed": seed, "data_random_seed": seed,
                      "verbosity": -1}
                models.append(
                    lgb.train(
                        sp,
                        lgb.Dataset(X, label=train_frame["target"].to_numpy(dtype=float)),
                        num_boost_round=num_rounds,
                    )
                )

        mask = working["d"] == current_day
        working.loc[mask, "target"] = _predict_ensemble(
            models, working.loc[mask, feature_columns]
        ).astype("float64")

        if step == 1 or step == total or step % 7 == 0:
            logger.info("  [item/%s] %d/%d days done", phase_name, step, total)

    output_cols = [c for c in ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "d", "price", "target"]
                   if c in working.columns]
    forecast_frame = (
        working[working["d"].isin(predict_days)][output_cols]
        .rename(columns={"target": "forecast"})
        .reset_index(drop=True)
    )
    return models, feature_columns, forecast_frame


# ─────────────────────────────────────────────────────────────────────────────
# Group-level data builder  (notebook make_data_* family)
# ─────────────────────────────────────────────────────────────────────────────

def _build_group_data(
    group_id: str,
    trn_d_cols: list[str],
    dollar_train_wide: pd.DataFrame,   # FIX [CRITICAL-1]: must be dollar-weighted
    price_wide: pd.DataFrame,
    calendar: pd.DataFrame,
    log: bool = False,
    map_cols: list[str] | None = None,
    lag_cols: list[str] | None = None,
    add_snap: bool = False,
    add_cross_group_sales: bool = False,
    cross_group: str = "cat_id",
) -> pd.DataFrame:
    """Build long training frame for a single group level.

    FIX [CRITICAL-1]: ``dollar_train_wide`` must already be dollar-weighted
        (unit_sales × price), matching the notebook's M5_Data.train attribute.
        Use ``_build_dollar_train_wide()`` before calling this function.
    """
    # Dollar-weighted aggregated sales
    data = (
        dollar_train_wide.groupby(group_id)[trn_d_cols]
        .sum(min_count=1).T
        .pipe(_stack_frame)
        .reset_index()
        .rename(columns={"level_0": "d", 0: "TARGET"})
    )

    # Active SKU count (from price_wide, not dollar_train_wide)
    cnt = (
        price_wide.replace(0, np.nan).groupby(group_id)[trn_d_cols]
        .count().T
        .pipe(_stack_frame)
        .reset_index()
        .rename(columns={"level_0": "d", 0: "cnt"})
    )
    data = data.merge(cnt, on=["d", group_id])

    # Cross-group context features (notebook sale_cnt_by_group)
    if add_cross_group_sales and cross_group in dollar_train_wide.columns:
        for sub_id in dollar_train_wide[cross_group].unique():
            sub_mask = dollar_train_wide[cross_group] == sub_id
            f = (
                dollar_train_wide[sub_mask].groupby(group_id)[trn_d_cols]
                .sum(min_count=1).T
                .pipe(_stack_frame)
                .reset_index()
                .rename(columns={"level_0": "d", 0: f"TARGET_{sub_id}"})
            )
            data = data.merge(f, on=["d", group_id])
            fc = (
                price_wide[price_wide[cross_group] == sub_id]
                .replace(0, np.nan).groupby(group_id)[trn_d_cols]
                .count().T
                .pipe(_stack_frame)
                .reset_index()
                .rename(columns={"level_0": "d", 0: f"cnt_{sub_id}"})
            )
            data = data.merge(fc, on=["d", group_id])

    data = fe_group(data, group_id=group_id, log=log)

    if map_cols is None:
        map_cols = ["quarter", "wday", "month", "year",
                    "new_event_name_1", "new_event_type_1",
                    "event_name_1", "event_type_1"]
    if lag_cols is None:
        lag_cols = ["event_name_1", "event_type_1"]

    data = map_calendar_data(data, group_id, calendar, map_cols, lag_cols)

    if add_snap:
        data = make_snap_data(data, group_id, calendar)

    # FIX [HIGH-1]: pandas-version-safe dtype check
    for col in data.columns:
        if col in {group_id, "d"}:
            continue
        if pd.api.types.is_numeric_dtype(data[col]) or pd.api.types.is_bool_dtype(data[col]):
            continue
        codes, _ = pd.factorize(data[col], use_na_sentinel=True)
        data[col] = pd.Series(codes, index=data.index, dtype="float64").replace(-1, np.nan)

    data[f"f_{group_id}"] = pd.factorize(data[group_id])[0]
    # Drop warmup rows that lack complete lag features
    data = data[data["d"].isin(trn_d_cols[28:])]
    return data


# ─────────────────────────────────────────────────────────────────────────────
# Run all group levels  (notebook all_flow_group)
# ─────────────────────────────────────────────────────────────────────────────

def _run_all_group_levels(
    unit_train_wide: pd.DataFrame,    # FIX [CRITICAL-1]: raw unit sales (will be converted internally)
    price_wide: pd.DataFrame,
    calendar: pd.DataFrame,
    trn_d_cols_short: list[str],      # 200 days  — item_id
    trn_d_cols_mid: list[str],        # 730 days  — dept/cat/store/state/2-id
    trn_d_cols_long: list[str],       # 900 days  — all_id
    forecast_horizon: int,
) -> dict[str, pd.DataFrame]:
    """Train all group levels.

    FIX [CRITICAL-1]: Builds a dollar-weighted train frame once per window length
        and passes it to _build_group_data.  The notebook's M5_Data.train is
        unit_sales * price_data, so group aggregations are dollar-weighted.
    """
    results: dict[str, pd.DataFrame] = {}

    # Pre-build dollar-weighted frames for each window length to avoid
    # re-computing the multiplication repeatedly.
    def _dollar_wide(d_cols: list[str]) -> pd.DataFrame:
        return _build_dollar_train_wide(unit_train_wide, price_wide, d_cols)

    dollar_short = _dollar_wide(trn_d_cols_short)
    dollar_mid   = _dollar_wide(trn_d_cols_mid)
    dollar_long  = _dollar_wide(trn_d_cols_long)

    def _run(gid: str, dollar_tw: pd.DataFrame, d_cols: list[str], **kw) -> pd.DataFrame:
        logger.info("Group level: %s", gid)
        n_cycles         = kw.pop("n_cycles", 3)
        max_cv_models    = kw.pop("max_cv_models", None)
        use_full_train   = kw.pop("use_full_train_set", False)
        log_mode         = kw.get("log", False)
        group_data = _build_group_data(gid, d_cols, dollar_tw, price_wide, calendar, **kw)
        return _train_predict_cv(
            group_data,
            group_id=gid,
            params=dict(PARAMS_GROUP[gid]),
            forecast_horizon=forecast_horizon,
            n_splits=5,
            log=log_mode,
            max_cv_models=max_cv_models,
            n_cycles=n_cycles,
            use_full_train_set=use_full_train,
        )

    # Calendar column sets (matching notebook map_* calls per level)
    map_full = ["quarter", "wday", "month", "year",
                "new_event_name_1", "new_event_type_1",
                "event_name_1", "event_type_1",
                "snap_CA", "snap_WI", "snap_TX"]
    lag_full = ["event_name_1", "event_type_1", "snap_CA", "snap_WI", "snap_TX"]
    map_base = ["quarter", "wday", "month", "year",
                "new_event_name_1", "new_event_type_1",
                "event_name_1", "event_type_1"]
    lag_base = ["event_name_1", "event_type_1"]
    map_item = ["quarter", "wday", "new_event_name_1", "new_event_type_1",
                "event_name_1", "event_type_1",
                "snap_CA", "snap_WI", "snap_TX"]
    lag_item = ["event_name_1", "event_type_1", "snap_CA", "snap_WI", "snap_TX"]

    # item_id — 200 days, tweedie, max 3 CV models
    results["item_id"] = _run(
        "item_id", dollar_short, trn_d_cols_short,
        log=False, map_cols=map_item, lag_cols=lag_item,
        add_snap=False, n_cycles=1, max_cv_models=3,
    )

    # Build cross-product IDs on both unit_train_wide (for id tracking) and dollar frames
    for id1 in ["dept_id", "cat_id"]:
        for id2 in ["store_id", "state_id"]:
            cross_id = f"{id1}X{id2}"
            if cross_id not in unit_train_wide.columns:
                cross_col = unit_train_wide[id1].astype(str) + "X" + unit_train_wide[id2].astype(str)
                unit_train_wide = pd.concat(
                    [unit_train_wide, cross_col.rename(cross_id)], axis=1
                )
                for dw in [dollar_short, dollar_mid, dollar_long]:
                    cross_col_dw = dw[id1].astype(str) + "X" + dw[id2].astype(str)
                    dw[cross_id] = cross_col_dw
                price_wide_cross = price_wide[id1].astype(str) + "X" + price_wide[id2].astype(str)
                price_wide = pd.concat(
                    [price_wide, price_wide_cross.rename(cross_id)], axis=1
                )

    # 2-id cross levels — 730 days, log=True
    for id1 in ["dept_id", "cat_id"]:
        for id2 in ["store_id", "state_id"]:
            cross_id = f"{id1}X{id2}"
            results[cross_id] = _run(
                cross_id, dollar_mid, trn_d_cols_mid,
                log=True, map_cols=map_base, lag_cols=lag_base,
                add_snap=True, n_cycles=3,
            )

    # dept_id / cat_id — 730 days, log=True, cross=state_id
    for gid in ["dept_id", "cat_id"]:
        results[gid] = _run(
            gid, dollar_mid, trn_d_cols_mid,
            log=True, map_cols=map_full, lag_cols=lag_full,
            add_snap=False, add_cross_group_sales=True, cross_group="state_id",
            n_cycles=3,
        )

    # store_id / state_id — 730 days, log=False, cross=cat_id
    for gid in ["store_id", "state_id"]:
        results[gid] = _run(
            gid, dollar_mid, trn_d_cols_mid,
            log=False, map_cols=map_base, lag_cols=lag_base,
            add_snap=True, add_cross_group_sales=True, cross_group="cat_id",
            n_cycles=3,
        )

    # all_id — 900 days, log=False, cross=state_id
    results["all_id"] = _run(
        "all_id", dollar_long, trn_d_cols_long,
        log=False, map_cols=map_base, lag_cols=lag_base,
        add_snap=False, add_cross_group_sales=True, cross_group="state_id",
        n_cycles=2, use_full_train_set=True,
    )

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Blend  (notebook formula, exact weights)
# ─────────────────────────────────────────────────────────────────────────────

def _blend_predictions(
    item_preds: pd.DataFrame,
    group_preds: dict[str, pd.DataFrame],
    val_days: list[str],
) -> pd.DataFrame:
    """Blend item + group predictions with notebook fixed weights.

    item_preds columns: id, item_id, dept_id, cat_id, store_id, state_id, d, forecast, price
    group_preds: {level_id -> wide DataFrame (level_id + d_* cols)}

    Notebook blend formula (cell 21):
        TARGET_2 = p2*dept_idXstore_id + p2*cat_idXstore_id
                 + p1*dept_id + p1*dept_idXstate_id
                 + p1*store_id + p1*store_id          (store_id appears twice in notebook!)
                 + p1*cat_id + p1*all_id
                 + p1*TARGET  (item model dollar)
                 + p1*item_id_preds
        then divided by price to get unit sales.
    """
    all_preds = item_preds.copy()
    all_preds["all_id"] = "all_id"
    for id1 in ["dept_id", "cat_id"]:
        for id2 in ["store_id", "state_id"]:
            cross = f"{id1}X{id2}"
            if cross not in all_preds.columns:
                all_preds[cross] = all_preds[id1].astype(str) + "X" + all_preds[id2].astype(str)

    # Notebook: TARGET_original = forecast * price  (raw dollar, no clip)
    # Notebook: TARGET = (clip 0.05) * price        (dollar with small-value clip)
    all_preds["forecast_raw_dollar"]   = (all_preds["forecast"] * all_preds["price"]).clip(lower=0)
    all_preds["forecast_share_dollar"] = (
        all_preds["forecast"].apply(lambda x: 0.0 if x < 0.05 else x) * all_preds["price"]
    ).clip(lower=0)

    for level_id, wide in group_preds.items():
        long = wide.melt(
            id_vars=[level_id], value_vars=val_days,
            var_name="d", value_name=f"{level_id}_preds",
        )
        all_preds = all_preds.merge(long, on=["d", level_id])

        # Disaggregate group prediction to item level by dollar-share
        share_base = "forecast_raw_dollar" if level_id == "item_id" else "forecast_share_dollar"
        group_total = all_preds.groupby(["d", level_id])[share_base].transform("sum")
        share = (all_preds[share_base] / group_total.replace(0, np.nan)).fillna(0)
        all_preds[f"{level_id}_preds"] = all_preds[f"{level_id}_preds"] * share

    # Exact notebook blend (store_id added twice — intentional in the original)
    blended = (
        _P2 * all_preds["dept_idXstore_id_preds"]
        + _P2 * all_preds["cat_idXstore_id_preds"]
        + _P1 * all_preds["dept_id_preds"]
        + _P1 * all_preds["dept_idXstate_id_preds"]
        + _P1 * all_preds["store_id_preds"]
        + _P1 * all_preds["store_id_preds"]           # intentional duplicate
        + _P1 * all_preds["cat_id_preds"]
        + _P1 * all_preds["all_id_preds"]
        + _P1 * all_preds["forecast_share_dollar"]
        + _P1 * all_preds["item_id_preds"]
    )

    # Convert blended dollar prediction back to unit sales
    all_preds["forecast"] = (
        blended / all_preds["price"].replace(0, np.nan)
    ).fillna(0).clip(lower=0)

    output_cols = [c for c in ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "d", "forecast"]
                   if c in all_preds.columns]
    return all_preds[output_cols].reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# WRMSSE
# ─────────────────────────────────────────────────────────────────────────────

def _compute_wrmsse(
    backtest_eval_frame: pd.DataFrame,
    tables: Any,
) -> tuple[float, list[Any], list[float]]:
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    try:
        horizon = int(backtest_eval_frame["d"].astype(str).nunique())
        if horizon != 28:
            logger.warning(
                "Skipping WRMSSE because the backtest horizon is %d days; M5 WRMSSE is only comparable on 28-day runs.",
                horizon,
            )
            return float("nan"), [], []
        if not hasattr(tables, "train_wide") or tables.train_wide is None:
            logger.warning("tables.train_wide not available — skipping WRMSSE.")
            return float("nan"), [], []

        def _to_wide(df: pd.DataFrame, val_col: str) -> pd.DataFrame:
            wide = df.pivot_table(index=id_cols, columns="d", values=val_col, aggfunc="first")
            wide.columns.name = None
            return wide.reset_index()

        actual_wide = _to_wide(backtest_eval_frame, "actual")
        pred_wide   = _to_wide(backtest_eval_frame, "forecast")
        d_cols = [c for c in actual_wide.columns if str(c).startswith("d_")]
        pred_values = np.clip(pred_wide[d_cols].to_numpy(dtype=float), 0.0, None)

        evaluator = WRMSSEEvaluator(
            train_df=tables.train_wide,
            valid_df=actual_wide,
            calendar=tables.calendar,
            prices=tables.prices,
        )
        group_ids, level_scores = evaluator.score(pred_values)
        scalar = float(np.mean(level_scores))
        logger.info(
            "WRMSSE=%.4f  levels: %s",
            scalar, ", ".join(f"{s:.4f}" for s in level_scores),
        )
        return scalar, group_ids, level_scores
    except Exception as exc:
        logger.warning("WRMSSE computation failed: %s", exc)
        return float("nan"), [], []


def _attach_baseline_wrmsse(
    baseline_metrics: dict[str, dict[str, float]],
    baseline_frame: pd.DataFrame,
    actual_backtest: pd.DataFrame,
    tables: Any,
) -> dict[str, dict[str, float]]:
    if not baseline_metrics:
        return baseline_metrics
    baseline_forecasts = build_all_baseline_forecasts(
        baseline_frame,
        id_col="id", target_col="target", day_col="d",
        horizon=int(actual_backtest["d"].astype(str).nunique()),
        id_columns=["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"],
    )
    merge_keys = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "d"]
    for baseline_name, forecast_frame in baseline_forecasts.items():
        baseline_eval = forecast_frame.merge(actual_backtest, on=merge_keys, how="left", validate="one_to_one")
        wrmsse_scalar, wrmsse_group_ids, wrmsse_level_scores = _compute_wrmsse(baseline_eval, tables)
        metrics = baseline_metrics.setdefault(baseline_name, {})
        metrics["WRMSSE"] = wrmsse_scalar
        metrics["WRMSSE_levels"] = (
            {str(g): float(s) for g, s in zip(wrmsse_group_ids, wrmsse_level_scores)}
            if wrmsse_group_ids else {}
        )
        logger.info(
            "[%s] WRMSSE=%.4f | RMSE=%.4f | RMSE_log=%.4f | SMAPE=%.2f%% | MAE=%.4f",
            baseline_name, wrmsse_scalar,
            metrics["RMSE"], metrics["RMSE_log"], metrics["SMAPE (%)"], metrics["MAE"],
        )
    return baseline_metrics


# ─────────────────────────────────────────────────────────────────────────────
# Price-wide builder
# ─────────────────────────────────────────────────────────────────────────────

def _build_price_wide(tables: Any, all_d_cols: list[str]) -> pd.DataFrame:
    """Wide price frame aligned with train_wide (same row order)."""
    cal = tables.calendar.set_index("d")["wm_yr_wk"].to_dict()
    prices = tables.prices.set_index(["store_id", "item_id", "wm_yr_wk"])["sell_price"]

    tw = tables.train_wide
    price_wide = tw[["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]].copy()
    item_pairs = list(price_wide[["store_id", "item_id"]].itertuples(index=False, name=None))
    day_columns: dict[str, list[float]] = {}
    for d in all_d_cols:
        week = cal.get(d)
        if week is None:
            day_columns[d] = [0.0] * len(price_wide)
            continue
        day_columns[d] = [
            prices.get((store_id, item_id, week), 0.0)
            for store_id, item_id in item_pairs
        ]
    if day_columns:
        price_wide = pd.concat([price_wide, pd.DataFrame(day_columns, index=price_wide.index)], axis=1)
    price_wide["all_id"] = "all_id"
    return price_wide


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def train_pipeline(
    config_path: str | Path | None = None,
    data_path: str | Path | None = None,
    output_model: str | Path | None = None,
) -> ForecastArtifact:
    settings = load_settings(config_path)
    data_dir = Path(data_path) if data_path is not None else get_data_dir(settings)
    artifact_path = get_artifact_path(settings, output_model)
    item_model_params = resolve_item_model_params(settings)
    enable_group_models = bool(getattr(settings.model, "enable_group_models", True))

    tables = load_m5_tables(data_dir, settings)
    horizon = settings.project.forecast_horizon

    # FIX [CRITICAL-2]: item window must include the warmup buffer so that after
    # dropping the first _ITEM_WARMUP_DAYS rows there are still lookback_item
    # usable training rows for the model.
    item_window_days = max(
        settings.data.lookback_item + _ITEM_WARMUP_DAYS,
        _ITEM_WARMUP_DAYS + horizon + 1,
    )
    backtest_item_window_days = _select_trailing_days(tables.observed_days, item_window_days)
    future_days = tables.future_days[:horizon]

    logger.info(
        "Observed: %d total days | Item window: %d days (incl. %d warmup) | Future: %d days",
        len(tables.observed_days), len(backtest_item_window_days), _ITEM_WARMUP_DAYS, len(future_days),
    )

    # Calendar preprocessing (notebook pattern — adds quarter + lookahead events)
    calendar = preprocess_calendar(tables.calendar)

    # Baselines
    baseline_frame = build_item_frame(tables, history_days=backtest_item_window_days)
    baseline_metrics = run_all_baselines(baseline_frame, target_col="target", horizon=horizon)
    catalog_frame = item_catalog(tables).set_index("id")
    catalog_columns = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]

    # Backtest split
    history_frame = _build_notebook_item_frame(tables, backtest_item_window_days, calendar)
    history_days  = _sort_d_cols(history_frame["d"].astype(str).unique().tolist())
    backtest_days = history_days[-horizon:]
    fit_days      = history_days[:-horizon]
    logger.info("Backtest: %d holdout days | Item train days: %d", len(backtest_days), len(fit_days))

    actual_backtest = (
        history_frame[history_frame["d"].isin(backtest_days)][
            ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "d", "target"]
        ]
        .rename(columns={"target": "actual"})
        .reset_index(drop=True)
    )
    for col in catalog_columns:
        actual_backtest[col] = actual_backtest["id"].map(catalog_frame[col])
    baseline_metrics = _attach_baseline_wrmsse(baseline_metrics, baseline_frame, actual_backtest, tables)

    # ── Group-level training ───────────────────────────────────────────────
    has_train_wide = enable_group_models and tables.train_wide is not None and not tables.train_wide.empty
    train_wide_prod: pd.DataFrame | None = None
    price_wide_prod: pd.DataFrame | None = None

    if has_train_wide:
        observed_group_days = _sort_d_cols(
            [c for c in tables.train_wide.columns if str(c).startswith("d_")]
        )
        train_wide_backtest = _extend_wide_frame(tables.train_wide.copy(), observed_group_days)
        train_wide_backtest["all_id"] = "all_id"
        price_wide_backtest = _build_price_wide(tables, observed_group_days)

        logger.info("=== Group-level backtest training ===")
        group_preds_backtest = _run_all_group_levels(
            unit_train_wide=train_wide_backtest,
            price_wide=price_wide_backtest,
            calendar=calendar,
            trn_d_cols_short=_select_trailing_days(observed_group_days, _GROUP_SHORT_WINDOW),
            trn_d_cols_mid  =_select_trailing_days(observed_group_days, _GROUP_MID_WINDOW),
            trn_d_cols_long =_select_trailing_days(observed_group_days, _GROUP_LONG_WINDOW),
            forecast_horizon=horizon,
        )
        logger.info("=== Group-level backtest training complete ===")

        if future_days:
            production_group_days = _sort_d_cols(observed_group_days + future_days)
            train_wide_prod = _extend_wide_frame(tables.train_wide.copy(), production_group_days)
            train_wide_prod["all_id"] = "all_id"
            price_wide_prod = _build_price_wide(tables, production_group_days)
        gc.collect()
    else:
        reason = "disabled via config" if not enable_group_models else "train_wide unavailable"
        logger.warning("Group-level models skipped: %s.", reason)
        group_preds_backtest = {}

    # ── Item-level backtest ────────────────────────────────────────────────
    logger.info("=== Item-level backtest ===")
    _, feature_columns, item_backtest = recursive_forecast(
        data=history_frame,
        train_days=fit_days,
        predict_days=backtest_days,
        params=dict(item_model_params),
        ensemble_size=settings.model.ensemble_size,
        phase_name="backtest",
    )
    for col in catalog_columns:
        item_backtest[col] = item_backtest["id"].map(catalog_frame[col])

    # ── Blend ──────────────────────────────────────────────────────────────
    val_days_sorted = _sort_d_cols(backtest_days)
    if group_preds_backtest:
        backtest_forecast = _blend_predictions(item_backtest, group_preds_backtest, val_days_sorted)
    else:
        backtest_forecast = item_backtest

    merge_keys = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "d"]
    backtest_eval = backtest_forecast.merge(actual_backtest, on=merge_keys, how="left", validate="one_to_one")

    # ── WRMSSE ────────────────────────────────────────────────────────────
    wrmsse_scalar, wrmsse_group_ids, wrmsse_level_scores = _compute_wrmsse(backtest_eval, tables)

    # ── Secondary metrics ─────────────────────────────────────────────────
    backtest_metrics = evaluate_predictions(
        backtest_eval["actual"].to_numpy(dtype=float),
        backtest_eval["forecast"].to_numpy(dtype=float),
        label="blended_backtest",
    )
    backtest_metrics["WRMSSE"] = wrmsse_scalar
    backtest_metrics["WRMSSE_levels"] = (
        {str(g): float(s) for g, s in zip(wrmsse_group_ids, wrmsse_level_scores)}
        if wrmsse_group_ids else {}
    )
    logger.info(
        "[backtest] WRMSSE=%.4f | RMSE=%.4f | RMSE_log=%.4f | SMAPE=%.2f%% | MAE=%.4f",
        wrmsse_scalar, backtest_metrics["RMSE"], backtest_metrics["RMSE_log"],
        backtest_metrics["SMAPE (%)"], backtest_metrics["MAE"],
    )

    backtest_frame_for_artifact = backtest_eval.copy()
    del actual_backtest, item_backtest, backtest_eval
    del baseline_frame, history_frame
    gc.collect()

    # ── Production forecast ────────────────────────────────────────────────
    if future_days:
        logger.info("=== Production: %d future days ===", len(future_days))
        production_observed_days = _select_trailing_days(
            tables.observed_days,
            max(item_window_days - len(future_days), 1),
        )
        production_window_days = production_observed_days + future_days
        production_dataset = _build_notebook_item_frame(tables, production_window_days, calendar)
        production_days = _sort_d_cols(production_dataset["d"].astype(str).unique().tolist())
        production_predict_days = production_days[-len(future_days):]
        production_train_days   = production_days[:-len(future_days)]
        gc.collect()

        if train_wide_prod is not None and price_wide_prod is not None and group_preds_backtest:
            logger.info("=== Group-level production training ===")
            all_prod_days = _sort_d_cols(tables.observed_days + future_days)
            group_preds_prod = _run_all_group_levels(
                unit_train_wide=train_wide_prod,
                price_wide=price_wide_prod,
                calendar=calendar,
                trn_d_cols_short=_select_trailing_days(all_prod_days, _GROUP_SHORT_WINDOW),
                trn_d_cols_mid  =_select_trailing_days(all_prod_days, _GROUP_MID_WINDOW),
                trn_d_cols_long =_select_trailing_days(all_prod_days, _GROUP_LONG_WINDOW),
                forecast_horizon=len(future_days),
            )
            gc.collect()
        else:
            group_preds_prod = {}

        models, _, item_prod = recursive_forecast(
            data=production_dataset,
            train_days=production_train_days,
            predict_days=production_predict_days,
            params=dict(item_model_params),
            ensemble_size=settings.model.ensemble_size,
            phase_name="production",
        )
        for col in catalog_columns:
            item_prod[col] = item_prod["id"].map(catalog_frame[col])

        if group_preds_prod:
            production_forecast = _blend_predictions(item_prod, group_preds_prod, production_predict_days)
        else:
            production_forecast = item_prod

        del production_dataset
        gc.collect()
        forecast_mode = "future"
    else:
        logger.warning("No future days — serving backtest horizon as production forecast.")
        models = []
        production_forecast = backtest_frame_for_artifact.copy()
        forecast_mode = "holdout"

    # ── Artifact ───────────────────────────────────────────────────────────
    artifact = ForecastArtifact(
        created_at=utc_now_iso(),
        project_name=settings.project.name,
        project_version=settings.project.version,
        forecast_mode=forecast_mode,
        config=settings.model_dump(mode="python"),
        training_summary={
            "data_path": str(data_dir),
            "observed_days": len(tables.observed_days),
            "item_window_days": len(backtest_item_window_days),
            "item_warmup_days": _ITEM_WARMUP_DAYS,
            "item_training_days": len(fit_days),
            "future_days": len(future_days),
            "forecast_horizon": horizon,
            "feature_count": len(feature_columns),
            "group_levels_trained": list(group_preds_backtest.keys()),
        },
        baseline_metrics=baseline_metrics,
        backtest_metrics=backtest_metrics,
        feature_columns=feature_columns,
        models=models,
        forecast_frame=production_forecast,
        backtest_frame=backtest_frame_for_artifact,
        item_catalog=catalog_frame.reset_index(),
    )
    save_artifact(artifact, artifact_path)
    logger.info("Artifact saved to %s", artifact_path)

    append_jsonl(
        get_metrics_path(settings),
        {
            "timestamp": artifact.created_at,
            "forecast_mode": forecast_mode,
            "backtest_wrmsse": wrmsse_scalar,
            "backtest_wrmsse_levels": backtest_metrics.get("WRMSSE_levels", {}),
            "backtest_rmse": backtest_metrics["RMSE"],
            "backtest_rmse_log": backtest_metrics["RMSE_log"],
            "backtest_smape": backtest_metrics["SMAPE (%)"],
            "backtest_mae": backtest_metrics["MAE"],
            "baseline_metrics": baseline_metrics,
        },
    )
    return artifact


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train the M5 forecasting artifact")
    p.add_argument("--data_path",    default=None)
    p.add_argument("--output_model", default=None)
    p.add_argument("--config",       default=None)
    return p


def main() -> None:
    configure_logging()
    args = build_parser().parse_args()
    train_pipeline(
        config_path=args.config,
        data_path=args.data_path,
        output_model=args.output_model,
    )