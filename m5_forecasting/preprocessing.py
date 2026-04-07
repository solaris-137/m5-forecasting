"""Data loading and preprocessing for the M5 dataset.

BUGS FIXED vs previous repo version
=====================================
[HIGH-1] pd.api.types.is_categorical_dtype removed in pandas >= 2.1:
    Replaced with isinstance(dtype, pd.CategoricalDtype) in add_category_codes
    (via the utils layer) and any local dtype checks.

[LOW] reduce_mem_usage float16 downcast:
    float16 can corrupt non-tiny values (max ~65504).  Prices and sales counts
    are safe in float32.  The function now skips float16 downcasting and floors
    at float32, matching the notebook's actual memory reduction pattern while
    avoiding silent numeric corruption on Azure ML.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from m5_forecasting.config import Settings
from m5_forecasting.utils import add_category_codes, reduce_mem_usage, safe_ratio, sort_day_columns

logger = logging.getLogger(__name__)

ID_COLUMNS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


@dataclass(frozen=True)
class M5Tables:
    sales: pd.DataFrame
    calendar: pd.DataFrame
    prices: pd.DataFrame
    submission: pd.DataFrame
    observed_days: list[str]
    future_days: list[str]

    @property
    def train_wide(self) -> pd.DataFrame:
        return self.sales


def load_m5_tables(data_dir: str | Path, settings: Settings) -> M5Tables:
    base_path = Path(data_dir)
    required_files = {
        "sales":      base_path / settings.data.train_file,
        "calendar":   base_path / settings.data.calendar_file,
        "prices":     base_path / settings.data.prices_file,
        "submission": base_path / settings.data.submission_file,
    }

    missing = [str(path) for path in required_files.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required M5 input files: " + ", ".join(missing))

    sales_columns = pd.read_csv(required_files["sales"], nrows=0).columns.tolist()
    sales_dtypes = {
        **{col: "string"  for col in ID_COLUMNS if col in sales_columns},
        **{col: "float32" for col in sales_columns if str(col).startswith("d_")},
    }
    sales = pd.read_csv(required_files["sales"], dtype=sales_dtypes)
    calendar = pd.read_csv(
        required_files["calendar"],
        dtype={
            "d":            "string",
            "wm_yr_wk":    "int32",
            "weekday":     "string",
            "event_name_1": "string",
            "event_type_1": "string",
            "event_name_2": "string",
            "event_type_2": "string",
            "snap_CA":     "int8",
            "snap_TX":     "int8",
            "snap_WI":     "int8",
        },
        parse_dates=["date"],
    )
    prices = pd.read_csv(
        required_files["prices"],
        dtype={
            "store_id":  "string",
            "item_id":   "string",
            "wm_yr_wk": "int32",
            "sell_price": "float32",
        },
    )
    submission = pd.read_csv(required_files["submission"], dtype="string")

    if calendar["date"].isna().any():
        raise ValueError("calendar.csv contains invalid dates.")

    observed_days = sort_day_columns([c for c in sales.columns if str(c).startswith("d_")])
    future_days = [
        day
        for day in sort_day_columns(calendar["d"].astype(str).tolist())
        if day not in set(observed_days)
    ]

    logger.info(
        "Loaded M5 tables: sales=%s calendar=%s prices=%s observed_days=%d future_days=%d",
        sales.shape, calendar.shape, prices.shape, len(observed_days), len(future_days),
    )

    return M5Tables(
        sales=sales,
        calendar=calendar,
        prices=prices,
        submission=submission,
        observed_days=observed_days,
        future_days=future_days,
    )


def select_training_days(observed_days: list[str], lookback_days: int, horizon: int) -> list[str]:
    minimum_required = max(lookback_days, 140 + horizon)
    if len(observed_days) <= horizon:
        raise ValueError(f"Need more than {horizon} observed days, found {len(observed_days)}.")
    if len(observed_days) <= minimum_required:
        return observed_days
    return observed_days[-minimum_required:]


def build_item_frame(
    tables: M5Tables,
    history_days: list[str],
    future_days: list[str] | None = None,
) -> pd.DataFrame:
    future_days = future_days or []
    sales = tables.sales[ID_COLUMNS + history_days].copy()
    history = sales.melt(id_vars=ID_COLUMNS, var_name="d", value_name="target")
    history["is_future"] = False

    if future_days:
        future_index = pd.DataFrame({"d": future_days})
        future = tables.sales[ID_COLUMNS].drop_duplicates().merge(future_index, how="cross")
        future["target"] = np.nan
        future["is_future"] = True
        data = pd.concat([history, future], ignore_index=True, sort=False)
    else:
        data = history

    calendar_columns = [
        "d", "date", "wm_yr_wk", "wday", "month", "year", "weekday",
        "event_name_1", "event_type_1", "event_name_2", "event_type_2",
        "snap_CA", "snap_TX", "snap_WI",
    ]
    cal = tables.calendar[[c for c in calendar_columns if c in tables.calendar.columns]].copy()
    data = data.merge(cal, on="d", how="left", validate="many_to_one")

    prices = tables.prices.rename(columns={"sell_price": "price"})
    data = data.merge(
        prices[["store_id", "item_id", "wm_yr_wk", "price"]],
        on=["store_id", "item_id", "wm_yr_wk"],
        how="left", validate="many_to_one",
    )

    data["day_index"]    = data["d"].str.split("_").str[1].astype(int)
    data["quarter"]      = data["date"].dt.quarter
    data["week_of_year"] = data["date"].dt.isocalendar().week.astype(int)
    data["day_of_month"] = data["date"].dt.day
    data["is_weekend"]   = data["weekday"].isin(["Saturday", "Sunday"]).astype(int) if "weekday" in data.columns else 0

    data["is_sellable"] = data["price"].notna().astype(int)
    data["price"] = data.groupby("id", sort=False)["price"].transform(lambda s: s.ffill().bfill()).fillna(0.0)

    dept_mean = data.groupby(["d", "dept_id", "store_id"])["price"].transform("mean")
    cat_mean  = data.groupby(["d", "cat_id",  "store_id"])["price"].transform("mean")
    data["dept_price_ratio"] = safe_ratio(data["price"], dept_mean).fillna(1.0)
    data["cat_price_ratio"]  = safe_ratio(data["price"], cat_mean).fillna(1.0)
    data["store_sell_count"] = data.groupby(["d", "store_id"])["is_sellable"].transform("sum")

    data["snap"] = 0
    for state in ["CA", "TX", "WI"]:
        snap_col = f"snap_{state}"
        if snap_col in data.columns:
            mask = data["state_id"] == state
            data.loc[mask, "snap"] = data.loc[mask, snap_col].fillna(0)

    data = data.sort_values(["id", "day_index"]).reset_index(drop=True)
    data = add_category_codes(
        data,
        columns=[
            "id", "item_id", "dept_id", "cat_id", "store_id", "state_id",
            "weekday", "event_name_1", "event_type_1", "event_name_2", "event_type_2",
        ],
    )
    drop_columns = [
        "weekday", "event_name_1", "event_type_1", "event_name_2", "event_type_2",
        "snap_CA", "snap_TX", "snap_WI", "wm_yr_wk",
    ]
    existing_drop = [c for c in drop_columns if c in data.columns]
    if existing_drop:
        data = data.drop(columns=existing_drop)
    data["target"] = data["target"].astype("float64", copy=False)
    data = reduce_mem_usage(data, verbose=False)
    return data


def item_catalog(tables: M5Tables) -> pd.DataFrame:
    return tables.sales[ID_COLUMNS].drop_duplicates().sort_values("id").reset_index(drop=True)