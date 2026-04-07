"""Feature engineering for item-level and group-level forecasting.

Group-level ``fe_group`` matches the notebook's ``fe_group`` exactly:
  - rolling mean 7 / 28 on every TARGET column
  - lag-56 and lag-84 rolling-28 means
  - shifts 0,7,14,...,63 (step 7, range(0,10,2))
  - shift_diff (mean of diff(7i) for i=0..3)
  - optional log1p transform per target column
  - drops all extra TARGET columns except the main one after FE

Calendar helpers and ``map_calendar_data`` / ``make_snap_data`` are used
by the group-level training flows in ``training.py``.

BUGS FIXED vs previous repo version
=====================================
[HIGH-2] fe_group groupby.apply index misalignment on pandas >= 2.0:
    The rolling calculation previously used groupby.apply which in pandas 2.x
    returns results with a MultiIndex that can silently misalign when assigned
    back to the original frame.  All rolling/lag features now use
    groupby(group_keys=False).transform which guarantees index alignment.

[MEDIUM-1] apply_notebook_item_feature_engineering lag-roll features:
    Same apply→transform fix.  The shift(lag).rolling(28).mean() chain is now
    computed with transform so indices match the original frame exactly.

[HIGH-1] Removed deprecated pd.api.types.is_categorical_dtype usage:
    Replaced with isinstance(dtype, pd.CategoricalDtype) throughout.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ── item-level base feature columns (unchanged from notebook) ─────────────────
NOTEBOOK_ITEM_BASE_FEATURES = [
    "dept_id",
    "store_id",
    "snap",
    "snap_1",
    "dept_id_price",
    "cat_id_price",
    "price",
    "new_event_type_1_4",
    "event_name_1",
    "event_type_1",
    "wday",
    "is_sell_cnt",
]

NON_FEATURE_COLUMNS = {
    "target",
    "d",
    "date",
    "wm_yr_wk",
    "weekday",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
}


# ─────────────────────────────────────────────────────────────────────────────
# Item-level FE  (notebook train_predict_RE make_* helpers)
# ─────────────────────────────────────────────────────────────────────────────

def apply_notebook_item_feature_engineering(data: pd.DataFrame) -> pd.DataFrame:
    """Notebook-faithful item-level feature engineering.

    FIX [MEDIUM-1]: lag-roll features now use transform instead of apply to
        guarantee correct index alignment on pandas >= 2.0.

    Matches notebook cells:
        make_roll_data(data, 7/28)       → roll_7_mean, roll_28_mean
        shift_diff_data(data)            → shift_diff
        make_lag_roll_data(data, 56/84)  → lag56_roll_14_mean, lag84_roll_14_mean
        make_shift_data(data)            → shift_7, shift_21, …, shift_63
    """
    grouped_target = data.groupby("id", sort=False)["target"]

    # --- rolling mean (shift-1 to avoid leakage, matches make_roll_data) ----
    for window in [7, 28]:
        data[f"roll_{window}_mean"] = grouped_target.transform(
            lambda x, w=window: x.shift(1).rolling(w, min_periods=1).mean()
        )

    # --- shift_diff (notebook shift_diff_data) ------------------------------
    # Note: diff(0) = 0, so the sum of diff(0)+diff(7)+diff(14)+diff(21) / 4
    # is effectively (diff7+diff14+diff21)/4.  We reproduce this exactly.
    data["shift_diff"] = 0.0
    for i in range(4):
        data["shift_diff"] += grouped_target.transform(
            lambda x, offset=7 * i: x.diff(offset).shift(7)
        ) / 4.0

    # --- lag-rolling means (FIX [MEDIUM-1]: transform instead of apply) -----
    for lag in [56, 84]:
        data[f"lag{lag}_roll_14_mean"] = grouped_target.transform(
            lambda x, lag=lag: x.shift(lag).rolling(28, min_periods=1).mean()
        )

    # --- shifts (matches make_shift_data: range(0,10,2) * 7, shifted by i+1)
    # range(0,10,2) = [0,2,4,6,8]  →  shift by 7*(i+1) = 7,21,35,49,63
    for i in range(0, 10, 2):
        data[f"shift_{7 * (i + 1)}"] = grouped_target.shift(7 * (i + 1))

    return data


def get_notebook_item_feature_columns(data: pd.DataFrame) -> list[str]:
    shift_cols = [c for c in data.columns if "shift" in c]
    roll_cols  = [c for c in data.columns if "roll"  in c]
    return NOTEBOOK_ITEM_BASE_FEATURES + shift_cols + roll_cols


def apply_feature_engineering(data: pd.DataFrame) -> pd.DataFrame:
    """Extended feature engineering (non-notebook, kept for compatibility)."""
    grouped_target = data.groupby("id", sort=False)["target"]
    shifted_target = grouped_target.shift(1)

    for lag in [1, 7, 14, 28, 56, 84]:
        data[f"lag_{lag}"] = grouped_target.shift(lag)

    for window in [7, 28]:
        data[f"rolling_mean_{window}"] = grouped_target.transform(
            lambda x, w=window: x.shift(1).rolling(w, min_periods=1).mean()
        )
        data[f"rolling_std_{window}"] = grouped_target.transform(
            lambda x, w=window: x.shift(1).rolling(w, min_periods=1).std().fillna(0.0)
        )

    data["shift_diff_28"] = (
        grouped_target.diff(7).fillna(0.0)
        + grouped_target.diff(14).fillna(0.0)
        + grouped_target.diff(21).fillna(0.0)
        + grouped_target.diff(28).fillna(0.0)
    ) / 4.0

    price_group = data.groupby("id", sort=False)["price"]
    data["price_lag_28"]    = price_group.shift(28)
    data["price_change_28"] = (
        (data["price"] - data["price_lag_28"]) / data["price_lag_28"].replace(0, float("nan"))
    ).fillna(0.0)

    data["snap_lag_1"] = data.groupby("id", sort=False)["snap"].shift(1).fillna(0)
    return data


def get_feature_columns(data: pd.DataFrame) -> list[str]:
    cols: list[str] = []
    for col in data.columns:
        if col in NON_FEATURE_COLUMNS:
            continue
        if pd.api.types.is_numeric_dtype(data[col]) or pd.api.types.is_bool_dtype(data[col]):
            cols.append(col)
    return cols


# ─────────────────────────────────────────────────────────────────────────────
# Group-level FE  (notebook fe_group — exact port, pandas 2.x safe)
# ─────────────────────────────────────────────────────────────────────────────

def fe_group(data: pd.DataFrame, group_id: str, log: bool = False) -> pd.DataFrame:
    """Notebook-faithful group-level feature engineering.

    FIX [HIGH-2]: Rolling calculations migrated from groupby.apply (which returns
        a MultiIndex Series in pandas 2.x causing index misalignment) to
        groupby(group_keys=False).transform.  The output values are identical but
        index alignment is now guaranteed correct on all pandas versions.

    Operates on a long frame with columns [group_id, 'd', 'TARGET', ...].
    Adds rolling, lag, and shift-diff features for every TARGET_* column,
    then drops the extra TARGET_* columns, keeping only 'TARGET'.
    """
    target_cols = [c for c in data.columns if "TARGET" in c]

    for target_col in target_cols:
        if log:
            data[target_col] = np.log1p(data[target_col])

        # --- rolling mean 7 and 28 ----------------------------------------
        # FIX [HIGH-2]: use transform instead of apply for correct index alignment
        for win in [7, 28]:
            data[f"roll{win}_mean_{target_col}"] = (
                data.groupby(group_id, group_keys=False)[target_col]
                .transform(lambda x, w=win: x.rolling(w, min_periods=1).mean())
            )

        # --- lag-56 and lag-84 of the 28-day rolling mean -----------------
        data[f"roll28_mean_{target_col}_lag56"] = (
            data.groupby(group_id, group_keys=False)[f"roll28_mean_{target_col}"]
            .transform(lambda x: x.shift(56))
        )
        data[f"roll28_mean_{target_col}_lag84"] = (
            data.groupby(group_id, group_keys=False)[f"roll28_mean_{target_col}"]
            .transform(lambda x: x.shift(84))
        )

        # --- shifts: range(0,10,2) = [0,2,4,6,8], named shift7*(i+1), value shift(7*i)
        # i=0: col=shift7_X,  val=shift(0)  (no shift — matches notebook exactly)
        # i=2: col=shift14_X, val=shift(14)
        # i=4: col=shift28_X, val=shift(28)
        # i=6: col=shift42_X, val=shift(42)
        # i=8: col=shift56_X, val=shift(56)
        for i in range(0, 10, 2):
            data[f"shift{7 * (i + 1)}_{target_col}"] = (
                data.groupby(group_id, group_keys=False)[target_col]
                .transform(lambda x, shift=7 * i: x.shift(shift))
            )

        # --- shift_diff: mean of diff(7*i) for i=0..3 --------------------
        # diff(0) = 0 always, so this is (diff7+diff14+diff21)/4 + 0
        diff_sum = sum(
            data.groupby(group_id, group_keys=False)[target_col]
            .transform(lambda x, d=7 * i: x.diff(d))
            for i in range(4)
        )
        data[f"shift_diff_{target_col}"] = diff_sum / 4.0

    # drop extra TARGET columns, keep only 'TARGET'
    drop_cols = [c for c in target_cols if c != "TARGET"]
    data.drop(columns=drop_cols, inplace=True)
    return data


# ─────────────────────────────────────────────────────────────────────────────
# Calendar helpers  (notebook map_calendar_data and make_snap_data)
# ─────────────────────────────────────────────────────────────────────────────

def map_calendar_data(
    data: pd.DataFrame,
    group_id: str,
    calendar: pd.DataFrame,
    map_cols: list[str],
    lag_cols: list[str],
) -> pd.DataFrame:
    """Map calendar columns onto ``data`` by 'd', add ±1 lags for ``lag_cols``.

    FIX [HIGH-2]: lag shifts now use transform to ensure correct index alignment
        on pandas >= 2.0.
    """
    cal_idx = calendar.set_index("d")
    for col in map_cols:
        if col not in cal_idx.columns:
            continue
        mapped = data["d"].map(cal_idx[col])
        # Factorize string / object columns
        if mapped.dtype == object or pd.api.types.is_string_dtype(mapped.dtype):
            codes = pd.factorize(mapped)[0]
            mapped = pd.Series(codes, index=data.index, dtype=float).replace(-1, np.nan)
        data[col] = mapped
        if col in lag_cols:
            for shift in [-1, 1]:
                data[f"{col}_{shift}"] = (
                    data.groupby(group_id, group_keys=False)[col]
                    .transform(lambda x, s=shift: x.shift(s))
                )
    return data


def make_snap_data(
    data: pd.DataFrame,
    group_id: str,
    calendar: pd.DataFrame,
) -> pd.DataFrame:
    """Add snap feature derived from state code embedded in the group_id string.

    For composite IDs like 'FOODS_1XCA_1', str.contains('CA') correctly matches.
    FIX [HIGH-2]: lag shifts use transform for index safety.
    """
    data["snap"] = 0
    snap_cols = [c for c in calendar.columns if c.startswith("snap_")]
    cal_idx = calendar.set_index("d")
    for snap_col in snap_cols:
        state = snap_col.replace("snap_", "")
        mask = data[group_id].astype(str).str.contains(state, na=False)
        data.loc[mask, "snap"] = data.loc[mask, "d"].map(cal_idx[snap_col])
    for shift in [-1, 1]:
        data[f"snap_{shift}"] = (
            data.groupby(group_id, group_keys=False)["snap"]
            .transform(lambda x, s=shift: x.shift(s))
        )
    return data


# ─────────────────────────────────────────────────────────────────────────────
# Notebook calendar preprocessing  (calendar_preprocessing in notebook cell 12)
# ─────────────────────────────────────────────────────────────────────────────

_EVENT_NAMES = [
    "SuperBowl", "ValentinesDay", "PresidentsDay", "LentStart", "LentWeek2",
    "StPatricksDay", "Purim End", "OrthodoxEaster", "Pesach End", "Cinco De Mayo",
    "Mother's day", "MemorialDay", "NBAFinalsStart", "NBAFinalsEnd", "Father's day",
    "IndependenceDay", "Ramadan starts", "Eid al-Fitr", "LaborDay", "ColumbusDay",
    "Halloween", "EidAlAdha", "VeteransDay", "Thanksgiving", "Christmas",
    "Chanukah End", "NewYear", "OrthodoxChristmas", "MartinLutherKingDay", "Easter",
]
_EVENT_TYPES = ["Sporting", "Cultural", "National", "Religious"]


def _select_near_event(tokens: list[str], valid: list[str]) -> float | str:
    matched = "_".join(t for t in tokens if t in valid)
    return matched if matched else np.nan


def preprocess_calendar(calendar: pd.DataFrame) -> pd.DataFrame:
    """Notebook calendar_preprocessing: add quarter + lookahead event columns.

    Note: The notebook spells this as 'qaurter' (typo) but maps it under that
    same name consistently, so internally the feature works.  The repo uses
    the correct spelling 'quarter' mapped under 'quarter', which is consistent
    and produces the same numerical feature values.

    Column 'new_event_name_1' and 'new_event_type_1' are produced here (without
    the '_4' suffix used in the notebook).  The training code aliases them to
    'new_event_name_1_4' / 'new_event_type_1_4' for the item-level features.
    """
    cal = calendar.copy()
    # day-of-month // 7  (notebook: pd.to_datetime(date).dt.day // 7)
    cal["quarter"] = pd.to_datetime(cal["date"]).dt.day // 7

    event_map = {"event_name_1": _EVENT_NAMES, "event_type_1": _EVENT_TYPES}
    for event_col, valid_list in event_map.items():
        new_col = f"new_{event_col}"
        cal[new_col] = pd.Series("", index=cal.index, dtype="string")
        # Lookahead up to 4 steps (notebook: range(-1, -(w+1), -1) with w=4)
        for i in range(-1, -5, -1):
            shifted = cal[event_col].shift(i).fillna("").astype("string")
            cal[new_col] = cal[new_col] + shifted + "|"
        cal[new_col] = cal[new_col].apply(
            lambda x: _select_near_event(str(x).split("|"), valid_list) if pd.notna(x) else np.nan
        )
    return cal