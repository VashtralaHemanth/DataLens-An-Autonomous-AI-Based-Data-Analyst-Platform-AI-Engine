"""
eda_analysis.py  –  DataLens AI Engine  (v2)
Full EDA on a cleaned DataFrame.  Returns chart-ready JSON data,
relationship analysis, target correlations, and groupby insights.
"""

import pandas as pd
import numpy as np
from typing import Any
from scipy import stats as scipy_stats


# ── Public API ────────────────────────────────────────────────────────────────

def run_eda(df: pd.DataFrame, profile: dict) -> dict[str, Any]:
    """
    Runs comprehensive EDA and returns a dict of chart datasets (JSON-serializable).
    """
    charts: dict[str, Any] = {}

    numeric_cols    = profile.get("numeric_columns", [])
    categorical_cols = profile.get("categorical_columns", [])
    datetime_cols   = profile.get("datetime_columns", [])
    target_col      = profile.get("target_column")

    # Sample if needed (for performance)
    df_eda = _sample(df)

    # ── 1. Correlation heatmap ─────────────────────────────────────────────
    if len(numeric_cols) >= 2:
        corr_df = df_eda[numeric_cols].corr(numeric_only=True).round(3)
        labels  = corr_df.columns.tolist()
        matrix  = []
        for row_label in labels:
            row = {}
            for col_label in labels:
                row[col_label] = _safe(corr_df.loc[row_label, col_label])
            matrix.append(row)
        charts["correlation_heatmap"] = {"labels": labels, "matrix": matrix}

        # Strong correlations as flat list (for quick reference)
        strong = []
        for i, a in enumerate(labels):
            for j, b in enumerate(labels):
                if j <= i:
                    continue
                v = corr_df.loc[a, b]
                if not np.isnan(v) and abs(v) >= 0.70:
                    strong.append({"col_a": a, "col_b": b, "r": round(float(v), 3)})
        charts["strong_correlations"] = sorted(strong, key=lambda x: -abs(x["r"]))

    # ── 2. Numeric distributions (histogram bins) – up to 10 ──────────────
    for col in numeric_cols[:10]:
        series = df_eda[col].dropna()
        if len(series) == 0:
            continue
        hist, bin_edges = np.histogram(series, bins=25)
        bin_centers = [round(float(bin_edges[i] + bin_edges[i+1]) / 2, 4) for i in range(len(hist))]
        charts[f"dist_{_slug(col)}"] = [
            {"name": bin_centers[i], "value": int(hist[i])}
            for i in range(len(hist))
        ]

    # ── 3. Categorical distributions (top 10 each) – up to 6 ─────────────
    for col in categorical_cols[:6]:
        vc = df_eda[col].value_counts().head(10)
        charts[f"cat_{_slug(col)}"] = [
            {"name": str(k), "value": int(v)} for k, v in vc.items()
        ]

    # ── 4. Time series (datetime × numeric) ───────────────────────────────
    for dt_col in datetime_cols[:2]:
        for num_col in numeric_cols[:4]:
            try:
                ts = (
                    df_eda.set_index(dt_col)[num_col]
                    .resample("M").mean().dropna().reset_index()
                )
                if len(ts) >= 2:
                    charts[f"timeseries_{_slug(num_col)}_by_{_slug(dt_col)}"] = [
                        {"name": str(row[dt_col])[:10], "value": _safe(row[num_col])}
                        for _, row in ts.iterrows()
                    ]
            except Exception:
                pass

    # ── 5. Scatter pairs (correlated pairs first) ─────────────────────────
    scatter_pairs = _pick_scatter_pairs(df_eda, numeric_cols, charts)
    for (c1, c2) in scatter_pairs[:4]:
        sample = df_eda[[c1, c2]].dropna().head(600)
        charts[f"scatter_{_slug(c1)}_vs_{_slug(c2)}"] = [
            {"x": _safe(row[c1]), "y": _safe(row[c2])}
            for _, row in sample.iterrows()
        ]

    # ── 6. Missing values bar ─────────────────────────────────────────────
    missing_data = [
        {"name": col, "value": int(df[col].isna().sum()), "pct": round(df[col].isna().mean() * 100, 1)}
        for col in df.columns if df[col].isna().sum() > 0
    ]
    if missing_data:
        charts["missing_values"] = sorted(missing_data, key=lambda x: -x["value"])[:20]

    # ── 7. Box-plot summary ────────────────────────────────────────────────
    box_data = []
    for col in numeric_cols[:10]:
        s = df_eda[col].dropna()
        if len(s) == 0:
            continue
        box_data.append({
            "name":   col,
            "min":    _safe(s.min()),
            "q1":     _safe(s.quantile(0.25)),
            "median": _safe(s.median()),
            "q3":     _safe(s.quantile(0.75)),
            "max":    _safe(s.max()),
            "mean":   _safe(s.mean()),
        })
    if box_data:
        charts["boxplot_summary"] = box_data

    # ── 8. Target-variable relationships ─────────────────────────────────
    if target_col and target_col in numeric_cols:
        # Numeric vs target correlation
        target_corrs = []
        for col in numeric_cols:
            if col == target_col:
                continue
            pair = df_eda[[col, target_col]].dropna()
            if len(pair) < 10:
                continue
            r, p = scipy_stats.pearsonr(pair[col], pair[target_col])
            if not (np.isnan(r) or np.isnan(p)):
                target_corrs.append({"col": col, "r": round(float(r), 3), "p": round(float(p), 5)})
        charts["target_correlations"] = sorted(target_corrs, key=lambda x: -abs(x["r"]))[:10]

        # Categorical → target groupby mean
        groupby_insights = []
        for cat_col in categorical_cols[:4]:
            try:
                group = (
                    df_eda.groupby(cat_col)[target_col]
                    .mean()
                    .sort_values(ascending=False)
                    .head(10)
                )
                if len(group) >= 2:
                    overall_mean = df_eda[target_col].mean()
                    best_cat  = str(group.index[0])
                    best_val  = float(group.iloc[0])
                    worst_cat = str(group.index[-1])
                    worst_val = float(group.iloc[-1])
                    diff_pct  = round((best_val - overall_mean) / overall_mean * 100, 1) if overall_mean else 0
                    groupby_insights.append({
                        "cat_col":  cat_col,
                        "target":   target_col,
                        "top_cat":  best_cat,
                        "top_mean": round(best_val, 3),
                        "low_cat":  worst_cat,
                        "low_mean": round(worst_val, 3),
                        "diff_pct": diff_pct,
                        "data": [{"name": str(k), "value": round(float(v), 3)} for k, v in group.items()],
                    })
                    charts[f"groupby_{_slug(cat_col)}_vs_{_slug(target_col)}"] = groupby_insights[-1]["data"]
            except Exception:
                pass
        if groupby_insights:
            charts["groupby_insights"] = groupby_insights

    # ── 9. Outlier summary ────────────────────────────────────────────────
    outlier_summary = []
    for col in numeric_cols:
        s = df_eda[col].dropna()
        if len(s) < 10:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr     = q3 - q1
        n_out   = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        if n_out > 0:
            outlier_summary.append({
                "col":     col,
                "count":   n_out,
                "pct":     round(n_out / len(s) * 100, 1),
                "lower":   round(float(q1 - 1.5 * iqr), 4),
                "upper":   round(float(q3 + 1.5 * iqr), 4),
            })
    if outlier_summary:
        charts["outlier_summary"] = sorted(outlier_summary, key=lambda x: -x["pct"])

    return charts


# ── Helpers ───────────────────────────────────────────────────────────────────

def _sample(df: pd.DataFrame, max_rows: int = 50_000) -> pd.DataFrame:
    if len(df) <= max_rows:
        return df
    return df.sample(n=max_rows, random_state=42)


def _pick_scatter_pairs(
    df: pd.DataFrame,
    numeric_cols: list[str],
    charts: dict,
) -> list[tuple[str, str]]:
    """Return strongly-correlated pairs first, then fall back to first two."""
    strong = charts.get("strong_correlations", [])
    pairs  = [(s["col_a"], s["col_b"]) for s in strong[:4]]
    if not pairs and len(numeric_cols) >= 2:
        pairs = [(numeric_cols[0], numeric_cols[1])]
    return pairs


def _safe(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        if np.isnan(val) or np.isinf(val):
            return None
        return round(float(val), 4)
    return val


def _slug(text: str) -> str:
    return text.lower().replace(" ", "_").replace("-", "_")[:30]
