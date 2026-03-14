"""
data_cleaner.py  –  DataLens AI Engine  (v2)
Automatically cleans a DataFrame:
  • strips whitespace
  • removes duplicates
  • drops high-missing columns
  • parses date-like object columns
  • smart imputation (median for numeric, mode for categorical,
    forward-fill for time-sorted datetime context)
  • preserves all original API compatibility
"""

import pandas as pd
import numpy as np
import logging
from typing import Any

logger = logging.getLogger(__name__)

_MISSING_DROP_THRESHOLD = 0.80   # drop column if >80% missing


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Cleans the DataFrame and returns (cleaned_df, cleaning_report).
    The cleaning_report is JSON-serializable.
    """
    report: dict[str, Any] = {
        "original_shape": list(df.shape),
        "actions": [],
        "imputation_strategy": {},
    }

    df = df.copy()
    original_rows = len(df)
    original_cols = df.shape[1]

    # ── 1. Column name normalisation ──────────────────────────────────────
    df.columns = [str(c).strip() for c in df.columns]

    # ── 2. Strip whitespace from string columns ────────────────────────────
    str_cols = df.select_dtypes(include="object").columns.tolist()
    if str_cols:
        for col in str_cols:
            df[col] = df[col].astype(str).str.strip()
            df[col] = df[col].replace({"nan": np.nan, "None": np.nan, "": np.nan})
        report["actions"].append(f"Stripped whitespace from {len(str_cols)} string column(s).")

    # ── 3. Remove fully duplicate rows ────────────────────────────────────
    dups = int(df.duplicated().sum())
    if dups > 0:
        df = df.drop_duplicates()
        report["actions"].append(f"Removed {dups} duplicate row(s).")

    # ── 4. Drop columns with >80% missing ─────────────────────────────────
    high_missing = [c for c in df.columns if df[c].isna().mean() > _MISSING_DROP_THRESHOLD]
    if high_missing:
        df = df.drop(columns=high_missing)
        report["actions"].append(
            f"Dropped {len(high_missing)} column(s) with >{_MISSING_DROP_THRESHOLD*100:.0f}% missing: {high_missing}."
        )

    # ── 5. Parse date-like object columns ─────────────────────────────────
    obj_cols = df.select_dtypes(include="object").columns.tolist()
    parsed_dates = []
    for col in obj_cols:
        try:
            converted = pd.to_datetime(df[col], infer_datetime_format=True, errors="coerce")
            if converted.notna().mean() > 0.60:
                df[col] = converted
                parsed_dates.append(col)
        except Exception:
            pass
    if parsed_dates:
        report["actions"].append(f"Parsed {len(parsed_dates)} column(s) as datetime: {parsed_dates}.")

    # ── 6. Smart imputation ───────────────────────────────────────────────
    #   • Numeric     → median
    #   • Categorical → mode
    #   • Datetime    → forward-fill then backward-fill
    numeric_cols  = df.select_dtypes(include=[np.number]).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()
    cat_cols      = df.select_dtypes(include="object").columns.tolist()

    filled_numeric, filled_cat, filled_dt = [], [], []

    for col in numeric_cols:
        missing = int(df[col].isna().sum())
        if missing > 0:
            missing_pct = df[col].isna().mean() * 100
            strategy    = "median"
            df[col]     = df[col].fillna(df[col].median())
            filled_numeric.append(col)
            report["imputation_strategy"][col] = strategy

    if filled_numeric:
        report["actions"].append(f"Imputed {len(filled_numeric)} numeric column(s) with median: {filled_numeric}.")

    for col in cat_cols:
        missing = int(df[col].isna().sum())
        if missing > 0:
            mode = df[col].mode()
            fill = mode.iloc[0] if not mode.empty else "Unknown"
            df[col] = df[col].fillna(fill)
            filled_cat.append(col)
            report["imputation_strategy"][col] = "mode"

    if filled_cat:
        report["actions"].append(f"Imputed {len(filled_cat)} categorical column(s) with mode: {filled_cat}.")

    for col in datetime_cols:
        if df[col].isna().sum() > 0:
            df[col] = df[col].ffill().bfill()
            filled_dt.append(col)
            report["imputation_strategy"][col] = "forward_fill"

    if filled_dt:
        report["actions"].append(f"Forward-filled {len(filled_dt)} datetime column(s): {filled_dt}.")

    # ── 7. Reset index ────────────────────────────────────────────────────
    df = df.reset_index(drop=True)

    report["cleaned_shape"]  = list(df.shape)
    report["rows_removed"]   = original_rows - len(df)
    report["cols_removed"]   = original_cols - df.shape[1]
    report["actions_count"]  = len(report["actions"])

    logger.info("Cleaning complete: %d action(s).", len(report["actions"]))
    return df, report
