"""
quality_report.py  –  DataLens AI Engine  (v3)
Generates a structured dataset quality report with scoring,
per-dimension assessments, and human-readable insights.
"""

import pandas as pd
import numpy as np
from typing import Any
import logging

logger = logging.getLogger(__name__)


def build_quality_report(df: pd.DataFrame, profile: dict[str, Any]) -> dict[str, Any]:
    """
    Returns a comprehensive quality report dict.
    All fields are JSON-serializable.
    """
    rows, cols         = profile["shape"]
    missing_total      = profile["missing_total"]
    missing_pct        = profile["missing_pct_overall"]
    dup_rows           = profile["duplicate_rows"]
    numeric_cols       = profile["numeric_columns"]
    cat_cols           = profile["categorical_columns"]
    dt_cols            = profile["datetime_columns"]
    columns            = profile["columns"]
    high_card          = profile.get("high_cardinality_cols", [])

    # ── Per-column missing summary ────────────────────────────────────────
    missing_by_col = [
        {
            "col":      c["name"],
            "display":  c.get("display_name", c["name"]),
            "missing":  c["missing"],
            "pct":      c["missing_pct"],
            "severity": c.get("missing_severity", "none"),
            "action":   c.get("missing_action"),
        }
        for c in columns if c["missing"] > 0
    ]
    missing_by_col.sort(key=lambda x: -x["pct"])

    # ── Outlier summary ───────────────────────────────────────────────────
    outlier_cols = []
    for c in columns:
        if not c.get("is_numeric"):
            continue
        oc = c.get("outlier_count", 0)
        op = c.get("outlier_pct", 0.0)
        if oc > 0:
            outlier_cols.append({
                "col":     c["name"],
                "display": c.get("display_name", c["name"]),
                "count":   oc,
                "pct":     op,
            })
    outlier_cols.sort(key=lambda x: -x["pct"])

    # ── Constant / near-constant columns ─────────────────────────────────
    constant_cols = [
        c["name"] for c in columns if c["unique"] <= 1
    ]
    near_constant = [
        c["name"] for c in columns
        if 1 < c["unique"] <= 3 and not c.get("is_datetime")
    ]

    # ── All-unique columns (IDs) ──────────────────────────────────────────
    id_like_cols = [
        c["name"] for c in columns if c["unique"] == rows and rows > 1
    ]

    # ── Quality score (0–100) ─────────────────────────────────────────────
    score = _compute_quality_score(
        missing_pct=missing_pct,
        dup_pct=dup_rows / rows * 100 if rows else 0,
        severe_missing_cols=profile.get("missing_severe_cols", 0),
        outlier_pct_avg=float(np.mean([o["pct"] for o in outlier_cols])) if outlier_cols else 0,
        constant_cols=len(constant_cols),
        total_cols=cols,
    )

    grade = (
        "A" if score >= 90 else
        "B" if score >= 75 else
        "C" if score >= 60 else
        "D" if score >= 45 else "F"
    )

    return {
        "quality_score":     score,
        "quality_grade":     grade,
        "rows":              rows,
        "cols":              cols,
        "numeric_cols":      len(numeric_cols),
        "categorical_cols":  len(cat_cols),
        "datetime_cols":     len(dt_cols),
        "missing_total":     missing_total,
        "missing_pct":       missing_pct,
        "missing_by_col":    missing_by_col,
        "severe_missing":    profile.get("missing_severe_cols", 0),
        "moderate_missing":  profile.get("missing_moderate_cols", 0),
        "duplicate_rows":    dup_rows,
        "duplicate_pct":     round(dup_rows / rows * 100, 2) if rows else 0,
        "outlier_cols":      outlier_cols,
        "constant_cols":     constant_cols,
        "near_constant_cols":near_constant,
        "id_like_cols":      id_like_cols,
        "high_card_cols":    high_card,
        "memory_mb":         profile.get("memory_mb", 0),
        "sampled":           profile.get("sampled", False),
        "original_rows":     profile.get("original_rows", rows),
    }


def quality_insights(qr: dict[str, Any]) -> list[str]:
    """Return list of [TAG] insight strings from the quality report."""
    insights: list[str] = []

    score = qr["quality_score"]
    grade = qr["quality_grade"]
    rows  = qr["rows"]
    cols  = qr["cols"]

    # ── Overall summary ───────────────────────────────────────────────────
    insights.append(
        f"[INFO] Dataset contains {rows:,} rows and {cols} columns "
        f"({qr['numeric_cols']} numeric, {qr['categorical_cols']} categorical"
        + (f", {qr['datetime_cols']} datetime" if qr["datetime_cols"] else "")
        + f"). Quality grade: {grade} ({score}/100)."
    )

    # ── Missing values ────────────────────────────────────────────────────
    if qr["missing_total"] == 0:
        insights.append("[SUCCESS] Dataset is complete — zero missing values across all columns.")
    else:
        n_cols = len(qr["missing_by_col"])
        insights.append(
            f"[WARNING] {qr['missing_total']:,} missing values detected "
            f"({qr['missing_pct']:.1f}% overall) across {n_cols} column(s)."
        )
        for m in qr["missing_by_col"][:3]:
            sev = m["severity"]
            tag = "[WARNING]" if sev in ("severe", "moderate") else "[INFO]"
            action = {
                "drop_column":   "Recommend dropping this column.",
                "impute_median": "Suggest median imputation.",
                "impute_mode":   "Suggest mode imputation.",
            }.get(m["action"], "")
            insights.append(
                f"{tag} Column '{m['display']}' has {m['pct']:.1f}% missing values ({sev}). {action}"
            )

    # ── Duplicates ────────────────────────────────────────────────────────
    if qr["duplicate_rows"] > 0:
        insights.append(
            f"[WARNING] {qr['duplicate_rows']:,} duplicate rows "
            f"({qr['duplicate_pct']:.1f}%) were removed during cleaning."
        )
    else:
        insights.append("[SUCCESS] No duplicate rows — dataset has full row uniqueness.")

    # ── Outliers ──────────────────────────────────────────────────────────
    for o in qr["outlier_cols"][:3]:
        tag = "[WARNING]" if o["pct"] >= 5 else "[INFO]"
        insights.append(
            f"{tag} Column '{o['display']}' contains {o['count']:,} "
            f"outlier(s) ({o['pct']:.1f}%) beyond the IQR fence."
        )

    # ── Constant columns ──────────────────────────────────────────────────
    for c in qr["constant_cols"][:3]:
        insights.append(
            f"[WARNING] Column '{c}' has only one unique value — "
            "zero predictive signal, should be dropped."
        )

    # ── High cardinality ─────────────────────────────────────────────────
    for c in qr["high_card_cols"][:2]:
        insights.append(
            f"[INFO] Categorical column '{c}' has high cardinality. "
            "Consider target encoding or grouping rare values."
        )

    # ── ID-like columns ───────────────────────────────────────────────────
    for c in qr["id_like_cols"][:2]:
        insights.append(
            f"[INFO] Column '{c}' appears to be a unique identifier "
            "(all values distinct) — not useful as a feature."
        )

    # ── Memory / size ─────────────────────────────────────────────────────
    if qr["sampled"]:
        orig = qr["original_rows"]
        used = qr["rows"]
        insights.append(
            f"[INFO] Dataset has {orig:,} rows. "
            f"Analysis used a representative sample of {used:,} rows for performance."
        )

    if qr["memory_mb"] > 500:
        insights.append(
            f"[INFO] Dataset uses {qr['memory_mb']:.0f} MB in memory. "
            "Consider chunked processing for production pipelines."
        )

    return insights


# ── Helpers ───────────────────────────────────────────────────────────────────

def _compute_quality_score(
    missing_pct: float,
    dup_pct: float,
    severe_missing_cols: int,
    outlier_pct_avg: float,
    constant_cols: int,
    total_cols: int,
) -> int:
    score = 100.0
    score -= min(missing_pct * 1.5, 30)         # up to -30 for missing
    score -= min(dup_pct * 2, 15)                # up to -15 for duplicates
    score -= min(severe_missing_cols * 5, 20)    # up to -20 for severe-missing cols
    score -= min(outlier_pct_avg * 0.5, 10)      # up to -10 for outliers
    score -= min(constant_cols / max(total_cols, 1) * 100 * 0.1, 5)  # up to -5
    return max(0, min(100, round(score)))
