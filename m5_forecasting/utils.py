"""Utility helpers for data handling and persistence."""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def day_to_int(day: str) -> int:
    return int(str(day).split("_")[1])


def sort_day_columns(columns: Iterable[str]) -> list[str]:
    return sorted(columns, key=day_to_int)


def reduce_mem_usage(df: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """Down-cast numeric columns while avoiding aggressive float16 loss."""
    start_mb = df.memory_usage(deep=True).sum() / (1024 ** 2)

    for column in df.columns:
        series = df[column]
        if pd.api.types.is_integer_dtype(series):
            df[column] = pd.to_numeric(series, downcast="integer")
        elif pd.api.types.is_float_dtype(series):
            df[column] = pd.to_numeric(series, downcast="float")

    if verbose:
        end_mb = df.memory_usage(deep=True).sum() / (1024 ** 2)
        reduction = 0.0 if start_mb == 0 else ((start_mb - end_mb) / start_mb) * 100
        logger.info("RAM %.2fMB -> %.2fMB (%.1f%% reduction)", start_mb, end_mb, reduction)
    return df


def add_category_codes(
    df: pd.DataFrame,
    columns: Iterable[str] | None = None,
    suffix: str = "_code",
) -> pd.DataFrame:
    """Preserve raw labels while creating integer feature columns."""
    selected_columns = list(columns or df.select_dtypes(include=["object", "category"]).columns)
    for column in selected_columns:
        if column not in df.columns:
            continue
        codes = pd.Categorical(df[column]).codes.astype("int32")
        df[f"{column}{suffix}"] = codes
    return df


def ensure_parent_dir(path: str | Path) -> Path:
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def save_pickle(obj: Any, path: str | Path) -> Path:
    resolved = ensure_parent_dir(path)
    with resolved.open("wb") as handle:
        pickle.dump(obj, handle)
    return resolved


def load_pickle(path: str | Path) -> Any:
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def append_jsonl(path: str | Path, record: dict[str, Any]) -> Path:
    resolved = ensure_parent_dir(path)
    with resolved.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, default=str) + "\n")
    return resolved


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    resolved = Path(path)
    if not resolved.exists():
        return []

    rows: list[dict[str, Any]] = []
    with resolved.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("Skipping invalid JSONL row in %s", resolved)
    return rows


def utc_now_iso() -> str:
    return pd.Timestamp.utcnow().isoformat()


def safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = denominator.replace(0, np.nan)
    return numerator.divide(denominator).replace([np.inf, -np.inf], np.nan)
