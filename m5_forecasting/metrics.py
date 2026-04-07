"""Forecast evaluation metrics.

Primary evaluation metric: WRMSSE (Weighted Root Mean Scaled Squared Error),
matching the M5 competition scoring.  RMSE / MAE / SMAPE are retained as
secondary diagnostics.

BUGS FIXED vs previous repo version
=====================================
[MEDIUM] WRMSSEEvaluator scale guard:
    The original notebook's scale computation silently produces 0.0 when a series
    has all identical values (e.g. always zero), which then causes division-by-zero
    in the RMSSE step.  The previous repo guarded with ``val if val > 0 else 1.0``
    but also left the edge case ``len(series) <= 1`` returning 1.0.  Both cases
    are now handled consistently and the guard is always applied.

[LOW] score() return type:
    Notebook score() returns (group_ids, all_scores) where all_scores contains
    floats.  The previous repo already matched this.  Ensured all level scores
    are cast to float explicitly so downstream np.mean() never gets a Series.
"""

from __future__ import annotations

import logging
from typing import Any, Union

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Scalar helpers
# ---------------------------------------------------------------------------

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def rmse_log(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    clipped_true = np.log1p(np.maximum(y_true, 0))
    clipped_pred = np.log1p(np.maximum(y_pred, 0))
    return float(np.sqrt(mean_squared_error(clipped_true, clipped_pred)))


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    actual    = np.asarray(y_true,  dtype=float)
    predicted = np.asarray(y_pred,  dtype=float)
    denominator = (np.abs(actual) + np.abs(predicted)) / 2.0
    mask = denominator > 0
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs(actual[mask] - predicted[mask]) / denominator[mask]) * 100.0)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))))


# ---------------------------------------------------------------------------
# Flat evaluate_predictions (item-level, used for quick logging)
# ---------------------------------------------------------------------------

def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label: str = "",
) -> dict[str, float]:
    """Item-level secondary metrics.  Use WRMSSEEvaluator for the primary score."""
    clipped_pred = np.maximum(np.asarray(y_pred, dtype=float), 0.0)
    actual = np.asarray(y_true, dtype=float)
    results = {
        "RMSE":       rmse(actual, clipped_pred),
        "RMSE_log":   rmse_log(actual, clipped_pred),
        "SMAPE (%)":  smape(actual, clipped_pred),
        "MAE":        mae(actual, clipped_pred),
    }
    prefix = f"[{label}] " if label else ""
    logger.info(
        "%sRMSE=%.4f | RMSE_log=%.4f | SMAPE=%.2f%% | MAE=%.4f",
        prefix,
        results["RMSE"], results["RMSE_log"], results["SMAPE (%)"], results["MAE"],
    )
    return results


# ---------------------------------------------------------------------------
# WRMSSEEvaluator  (competition-style primary metric)
# ---------------------------------------------------------------------------

class WRMSSEEvaluator:
    """WRMSSE evaluator that matches the M5 competition scoring exactly.

    Usage
    -----
    >>> e = WRMSSEEvaluator(train_df, valid_df, calendar, prices)
    >>> group_ids, level_scores = e.score(predictions_df)
    >>> wrmsse = float(np.mean(level_scores))   # mean across 12 levels

    ``train_df`` and ``valid_df`` must be in *wide* format with columns
    ``d_1 … d_N`` plus the standard M5 id columns (item_id, store_id, …).
    ``predictions_df`` must have the same shape and columns as the
    ``d_*`` portion of ``valid_df``.
    """

    group_ids: tuple[Any, ...] = (
        "all_id",
        "state_id",
        "store_id",
        "cat_id",
        "dept_id",
        ["state_id", "cat_id"],
        ["state_id", "dept_id"],
        ["store_id", "cat_id"],
        ["store_id", "dept_id"],
        "item_id",
        ["item_id", "state_id"],
        ["item_id", "store_id"],
    )

    def __init__(
        self,
        train_df: pd.DataFrame,
        valid_df: pd.DataFrame,
        calendar: pd.DataFrame,
        prices: pd.DataFrame,
    ) -> None:
        train_df = train_df.copy()
        valid_df = valid_df.copy()

        train_target_columns: list[str] = [c for c in train_df.columns if str(c).startswith("d_")]
        valid_target_columns: list[str] = [c for c in valid_df.columns if str(c).startswith("d_")]
        # Weight columns = last N training days where N = len(validation window)
        # This matches the notebook exactly: weight_columns = train_y.iloc[:, -28:].columns
        weight_columns: list[str] = train_target_columns[-len(valid_target_columns):]

        train_df["all_id"] = 0

        id_columns: list[str] = [c for c in train_df.columns if not str(c).startswith("d_")]

        missing_id_columns = [c for c in id_columns if c not in valid_df.columns]
        if missing_id_columns:
            valid_df = pd.concat(
                [train_df[missing_id_columns].reset_index(drop=True), valid_df.reset_index(drop=True)],
                axis=1, sort=False,
            )
        if "all_id" in valid_df.columns:
            valid_df["all_id"] = 0

        self.train_df            = train_df
        self.valid_df            = valid_df
        self.calendar            = calendar
        self.prices              = prices
        self.weight_columns      = weight_columns
        self.id_columns          = id_columns
        self.valid_target_columns = valid_target_columns

        weight_df = self._get_weight_df()

        for i, group_id in enumerate(self.group_ids):
            train_y = train_df.groupby(group_id)[train_target_columns].sum()
            scale: list[float] = []
            for _, row in train_y.iterrows():
                series = row.values[np.argmax(row.values != 0):]
                if len(series) <= 1:
                    # Not enough observations to compute a meaningful scale
                    scale.append(1.0)
                else:
                    val = float(((series[1:] - series[:-1]) ** 2).mean())
                    # Guard: if all diffs are zero (flat series), avoid div-by-zero
                    scale.append(val if val > 0 else 1.0)
            setattr(self, f"lv{i + 1}_scale", np.array(scale, dtype=float))
            setattr(self, f"lv{i + 1}_train_df", train_y)
            setattr(self, f"lv{i + 1}_valid_df", valid_df.groupby(group_id)[valid_target_columns].sum())
            lv_weight = weight_df.groupby(group_id)[weight_columns].sum().sum(axis=1)
            setattr(self, f"lv{i + 1}_weight", lv_weight / lv_weight.sum())

    # ------------------------------------------------------------------
    def _get_weight_df(self) -> pd.DataFrame:
        """Dollar-weighted demand frame — mirrors notebook get_weight_df."""
        day_to_week = self.calendar.set_index("d")["wm_yr_wk"].to_dict()

        weight_df = (
            self.train_df[["item_id", "store_id"] + self.weight_columns]
            .set_index(["item_id", "store_id"])
            .stack()
            .reset_index()
            .rename(columns={"level_2": "d", 0: "value"})
        )
        weight_df["wm_yr_wk"] = weight_df["d"].map(day_to_week)
        weight_df = weight_df.merge(self.prices, how="left", on=["item_id", "store_id", "wm_yr_wk"])
        weight_df["value"] = weight_df["value"] * weight_df["sell_price"]
        weight_df = (
            weight_df.set_index(["item_id", "store_id", "d"])
            .unstack(level=2)["value"]
        )
        weight_df = weight_df.loc[
            zip(self.train_df.item_id, self.train_df.store_id), :
        ].reset_index(drop=True)
        weight_df = pd.concat([self.train_df[self.id_columns], weight_df], axis=1, sort=False)
        return weight_df

    # ------------------------------------------------------------------
    def _rmsse(self, valid_preds: pd.DataFrame, lv: int) -> pd.Series:
        valid_y: pd.DataFrame = getattr(self, f"lv{lv}_valid_df")
        score = ((valid_y - valid_preds) ** 2).mean(axis=1)
        scale: np.ndarray = getattr(self, f"lv{lv}_scale")
        return (score / scale).map(np.sqrt)

    # ------------------------------------------------------------------
    def score(
        self, valid_preds: Union[pd.DataFrame, np.ndarray]
    ) -> tuple[list[Any], list[float]]:
        """Return (group_ids, per-level WRMSSE scores).

        WRMSSE = mean of the 12 level scores.
        """
        assert self.valid_df[self.valid_target_columns].shape == np.asarray(valid_preds).shape, (
            "valid_preds shape must match valid_df d_* columns: "
            f"expected {self.valid_df[self.valid_target_columns].shape}, "
            f"got {np.asarray(valid_preds).shape}"
        )

        if isinstance(valid_preds, np.ndarray):
            valid_preds = pd.DataFrame(valid_preds, columns=self.valid_target_columns)

        valid_preds = pd.concat(
            [self.valid_df[self.id_columns], valid_preds], axis=1, sort=False
        )

        group_ids: list[Any]   = []
        all_scores: list[float] = []
        for i, group_id in enumerate(self.group_ids):
            lv_scores = self._rmsse(
                valid_preds.groupby(group_id)[self.valid_target_columns].sum(), i + 1
            )
            weight: pd.Series = getattr(self, f"lv{i + 1}_weight")
            lv_scores = pd.concat([weight, lv_scores], axis=1, sort=False).prod(axis=1)
            group_ids.append(group_id)
            all_scores.append(float(lv_scores.sum()))

        return group_ids, all_scores

    def wrmsse(self, valid_preds: Union[pd.DataFrame, np.ndarray]) -> float:
        """Scalar WRMSSE — mean across all 12 aggregation levels."""
        _, scores = self.score(valid_preds)
        return float(np.mean(scores))