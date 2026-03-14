"""
data_profiler.py  –  DataLens AI Engine  (v2)
Profiles a loaded DataFrame and returns a fully structured summary dict.
Includes missing-value classification, outlier flags, and per-column
analysis recommendations – all ready for insight generation.
"""

import pandas as pd
import numpy as np
from typing import Any


# ── Constants ─────────────────────────────────────────────────────────────────

MISSING_LOW      = 5.0   # < 5 %  → low
MISSING_MODERATE = 30.0  # 5–30 % → moderate
# > 30 % → severe

TARGET_KEYWORDS = {
    "target", "label", "outcome", "sales", "price", "revenue",
    "churn", "profit", "class", "y", "output", "result", "score",
    "rating", "converted", "clicked", "purchased",
}


# ── Public API ────────────────────────────────────────────────────────────────

def profile_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """
    Returns a full, enriched profile of the DataFrame.
    Shape, dtypes, missing-value analysis, outlier flags,
    target detection, and per-column statistics.
    """
    # Sample very large datasets for performance
    df_sample = _sample(df)
    rows, cols = df_sample.shape

    # Per-column analysis
    columns = []
    for col in df_sample.columns:
        columns.append(_profile_column(df_sample, col, rows))

    # Column lists by type
    numeric_cols   = [c["name"] for c in columns if c["is_numeric"]]
    categorical_cols = [c["name"] for c in columns if not c["is_numeric"] and not c["is_datetime"]]
    datetime_cols  = [c["name"] for c in columns if c["is_datetime"]]

    # Dataset-level stats
    total_missing  = int(df_sample.isna().sum().sum())
    total_cells    = rows * cols
    missing_pct    = round(total_missing / total_cells * 100, 2) if total_cells else 0
    duplicate_rows = int(df_sample.duplicated().sum())
    memory_mb      = round(df_sample.memory_usage(deep=True).sum() / (1024 ** 2), 3)

    # Missing value severity counts
    missing_low      = sum(1 for c in columns if 0 < c["missing_pct"] <= MISSING_LOW)
    missing_moderate = sum(1 for c in columns if MISSING_LOW < c["missing_pct"] <= MISSING_MODERATE)
    missing_severe   = sum(1 for c in columns if c["missing_pct"] > MISSING_MODERATE)

    # Target variable detection
    target_col = _detect_target(columns, numeric_cols, categorical_cols)

    # High-cardinality categoricals
    high_card_cols = [
        c["name"] for c in columns
        if not c["is_numeric"] and not c["is_datetime"] and c["unique"] > 50
    ]

    # Correlation matrix (raw, for insight generator)
    corr_matrix = _compute_corr(df_sample, numeric_cols)

    # Summary text (human-readable)
    summary_text = _build_summary_text(
        rows, cols, numeric_cols, categorical_cols, datetime_cols,
        total_missing, missing_pct, duplicate_rows,
        missing_severe, missing_moderate, high_card_cols, target_col,
    )

    return {
        "shape":                 [rows, cols],
        "columns":               columns,
        "numeric_columns":       numeric_cols,
        "categorical_columns":   categorical_cols,
        "datetime_columns":      datetime_cols,
        "missing_total":         total_missing,
        "missing_pct_overall":   missing_pct,
        "missing_low_cols":      missing_low,
        "missing_moderate_cols": missing_moderate,
        "missing_severe_cols":   missing_severe,
        "duplicate_rows":        duplicate_rows,
        "memory_mb":             memory_mb,
        "target_column":         target_col,
        "high_cardinality_cols": high_card_cols,
        "correlation_matrix":    corr_matrix,
        "summary":               summary_text,
        "sampled":               len(df) != rows,
        "original_rows":         len(df),
    }


# ── Column profiler ──────────────────────────────────────────────────────────

def _profile_column(df: pd.DataFrame, col: str, total_rows: int) -> dict[str, Any]:
    series     = df[col]
    dtype_str  = str(series.dtype)
    is_numeric = pd.api.types.is_numeric_dtype(series)
    is_datetime= pd.api.types.is_datetime64_any_dtype(series)

    missing     = int(series.isna().sum())
    missing_pct = round(missing / total_rows * 100, 2) if total_rows else 0.0

    # Missing severity classification
    if missing_pct == 0:
        missing_severity = "none"
    elif missing_pct <= MISSING_LOW:
        missing_severity = "low"
    elif missing_pct <= MISSING_MODERATE:
        missing_severity = "moderate"
    else:
        missing_severity = "severe"

    # Missing value action recommendation
    if missing_severity == "none":
        missing_action = None
    elif missing_severity == "low":
        missing_action = "impute_median" if is_numeric else "impute_mode"
    elif missing_severity == "moderate":
        missing_action = "impute_median" if is_numeric else "impute_mode"
    else:
        missing_action = "drop_column"

    info: dict[str, Any] = {
        "name":             col,
        "dtype":            dtype_str,
        "display_name":     _clean_col_name(col),
        "non_null":         int(series.notna().sum()),
        "missing":          missing,
        "missing_pct":      missing_pct,
        "missing_severity": missing_severity,
        "missing_action":   missing_action,
        "unique":           int(series.nunique()),
        "is_numeric":       is_numeric,
        "is_datetime":      is_datetime,
    }

    if is_numeric:
        clean = series.dropna()
        info.update(_numeric_stats(clean, col))
    elif not is_datetime:
        top_values = series.value_counts().head(5).to_dict()
        info["top_values"] = {str(k): int(v) for k, v in top_values.items()}
        # Dominant category flag
        if total_rows > 0 and top_values:
            top_pct = list(top_values.values())[0] / total_rows * 100
            info["dominant_pct"] = round(top_pct, 1)
        else:
            info["dominant_pct"] = 0.0

    return info


def _numeric_stats(series: pd.Series, col: str) -> dict[str, Any]:
    if len(series) == 0:
        return {}

    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr    = q3 - q1

    # IQR-based outlier counts
    lower  = q1 - 1.5 * iqr
    upper  = q3 + 1.5 * iqr
    outlier_count = int(((series < lower) | (series > upper)).sum())
    outlier_pct   = round(outlier_count / len(series) * 100, 2)

    # Z-score extreme outliers (|z| > 3)
    mean, std = series.mean(), series.std()
    if std and std > 0:
        z_extreme = int((np.abs((series - mean) / std) > 3).sum())
    else:
        z_extreme = 0

    p95, p99 = series.quantile(0.95), series.quantile(0.99)

    return {
        "min":           _sv(series.min()),
        "max":           _sv(series.max()),
        "mean":          _sv(mean),
        "median":        _sv(series.median()),
        "std":           _sv(std),
        "q25":           _sv(q1),
        "q75":           _sv(q3),
        "p95":           _sv(p95),
        "p99":           _sv(p99),
        "iqr":           _sv(iqr),
        "skewness":      _sv(series.skew()),
        "kurtosis":      _sv(series.kurt()),
        "outlier_count": outlier_count,
        "outlier_pct":   outlier_pct,
        "z_extreme":     z_extreme,
        "range":         _sv(series.max() - series.min()),
        "cv":            _sv(abs(std / mean) * 100 if mean and mean != 0 else None),
    }


# ── Target detection ──────────────────────────────────────────────────────────

def _detect_target(
    columns: list[dict],
    numeric_cols: list[str],
    cat_cols: list[str],
) -> str | None:
    all_names = {c["name"].lower(): c["name"] for c in columns}

    # 1. Name-based heuristic
    for name_lower, name_orig in all_names.items():
        if name_lower in TARGET_KEYWORDS:
            return name_orig
        for kw in TARGET_KEYWORDS:
            if kw in name_lower:
                return name_orig

    # 2. Highest-variance numeric column (if no name match)
    best_cv, best_col = -1.0, None
    for c in columns:
        if c["is_numeric"]:
            cv = c.get("cv")
            if cv is not None and cv > best_cv:
                best_cv, best_col = cv, c["name"]

    return best_col


# ── Correlation ───────────────────────────────────────────────────────────────

def _compute_corr(df: pd.DataFrame, numeric_cols: list[str]) -> dict:
    if len(numeric_cols) < 2:
        return {}
    try:
        corr = df[numeric_cols].corr(numeric_only=True).round(3)
        labels = corr.columns.tolist()
        matrix = []
        for row_label in labels:
            row = {}
            for col_label in labels:
                v = corr.loc[row_label, col_label]
                row[col_label] = _sv(v)
            matrix.append(row)
        return {"labels": labels, "matrix": matrix}
    except Exception:
        return {}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _sample(df: pd.DataFrame, max_rows: int = 100_000) -> pd.DataFrame:
    if len(df) <= max_rows:
        return df
    return df.sample(n=max_rows, random_state=42)


def _clean_col_name(col: str) -> str:
    """Convert snake_case / camelCase to Title Case with special handling."""
    import re
    # Insert space before caps in camelCase
    col = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", col)
    # Replace underscores/hyphens/dots with spaces
    col = col.replace("_", " ").replace("-", " ").replace(".", " ")
    # Common abbreviations → uppercase
    abbrevs = {"usd": "USD", "id": "ID", "url": "URL", "ip": "IP", "qty": "Qty",
                "pct": "%", "num": "No.", "avg": "Avg", "yr": "Yr"}
    words = []
    for word in col.split():
        lower = word.lower()
        if lower in abbrevs:
            words.append(f"({abbrevs[lower]})" if lower in ("usd",) else abbrevs[lower])
        else:
            words.append(word.capitalize())
    return " ".join(words).strip()


def _build_summary_text(
    rows, cols, numeric_cols, categorical_cols, datetime_cols,
    total_missing, missing_pct, duplicate_rows,
    missing_severe, missing_moderate, high_card_cols, target_col,
) -> str:
    parts = [
        f"This dataset contains {rows:,} rows and {cols} columns "
        f"({len(numeric_cols)} numeric, {len(categorical_cols)} categorical"
        + (f", {len(datetime_cols)} datetime" if datetime_cols else "") + ")."
    ]
    if total_missing == 0:
        parts.append("The dataset is complete with no missing values.")
    else:
        severity_desc = []
        if missing_severe:
            severity_desc.append(f"{missing_severe} column(s) with severe (>30%) missing data")
        if missing_moderate:
            severity_desc.append(f"{missing_moderate} with moderate (5–30%) missing data")
        parts.append(
            f"There are {total_missing:,} missing values ({missing_pct:.1f}% overall)"
            + (f", including {', '.join(severity_desc)}" if severity_desc else "") + "."
        )
    if duplicate_rows:
        parts.append(f"Found {duplicate_rows:,} duplicate rows.")
    if high_card_cols:
        parts.append(
            f"{len(high_card_cols)} categorical feature(s) have high cardinality: "
            f"{', '.join(high_card_cols[:3])}{'…' if len(high_card_cols) > 3 else ''}."
        )
    if target_col:
        parts.append(f"Likely target variable detected: '{target_col}'.")
    return " ".join(parts)


def _sv(val: Any) -> Any:
    """Safe conversion: numpy → Python native, NaN/inf → None."""
    if val is None:
        return None
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        if np.isnan(val) or np.isinf(val):
            return None
        return round(float(val), 4)
    return val
