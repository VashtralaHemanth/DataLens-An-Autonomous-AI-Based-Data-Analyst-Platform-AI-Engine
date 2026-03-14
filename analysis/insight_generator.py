"""
insight_generator.py  –  DataLens AI Engine  (v2)
Generates prioritized, human-readable, actionable insights
from the dataset profile and EDA chart data.

Insight tags (in priority order):
  [WARNING]  – data quality issues requiring attention
  [INSIGHT]  – target-variable / model-relevant findings
  [TREND]    – correlations, patterns, time trends
  [SUCCESS]  – positive quality signals
  [INFO]     – contextual / informational notes
"""

from typing import Any
import math


# ── Priority weights (lower = shown first) ───────────────────────────────────
_PRIORITY = {
    "[WARNING]": 1,
    "[INSIGHT]": 2,
    "[TREND]":   3,
    "[SUCCESS]": 4,
    "[INFO]":    5,
}


# ── Public API ────────────────────────────────────────────────────────────────

def generate_insights(profile: dict[str, Any], charts: dict[str, Any]) -> str:
    """
    Returns a newline-separated string of insights, sorted by importance.
    Each line is prefixed with a tag: [WARNING], [INSIGHT], [TREND], [SUCCESS], or [INFO].
    """
    insights: list[str] = []

    shape        = profile.get("shape", [0, 0])
    rows, cols   = shape[0], shape[1]
    columns      = profile.get("columns", [])
    numeric_cols = profile.get("numeric_columns", [])
    cat_cols     = profile.get("categorical_columns", [])
    dt_cols      = profile.get("datetime_columns", [])
    missing_total= profile.get("missing_total", 0)
    missing_pct  = profile.get("missing_pct_overall", 0.0)
    dup_rows     = profile.get("duplicate_rows", 0)
    target_col   = profile.get("target_column")
    sampled      = profile.get("sampled", False)
    orig_rows    = profile.get("original_rows", rows)

    # ── 1. Dataset overview (INFO) ────────────────────────────────────────
    size_desc = _size_description(rows)
    insights.append(
        f"[INFO] Dataset contains {rows:,} rows and {cols} columns "
        f"({len(numeric_cols)} numeric, {len(cat_cols)} categorical"
        + (f", {len(dt_cols)} datetime" if dt_cols else "")
        + f"). {size_desc}"
    )
    if sampled:
        insights.append(
            f"[INFO] Dataset has {orig_rows:,} rows. Analysis was performed on a "
            f"representative sample of {rows:,} rows for performance."
        )

    # ── 2. Duplicate rows ─────────────────────────────────────────────────
    if dup_rows > 0:
        pct = round(dup_rows / rows * 100, 1)
        insights.append(
            f"[WARNING] {dup_rows:,} duplicate rows detected ({pct}% of dataset). "
            "These were removed during cleaning."
        )
    else:
        insights.append("[SUCCESS] No duplicate rows detected — dataset has full row uniqueness.")

    # ── 3. Overall missing values ─────────────────────────────────────────
    if missing_total == 0:
        insights.append("[SUCCESS] Dataset is complete — no missing values detected across all columns.")
    elif missing_pct < 5:
        insights.append(
            f"[INFO] Low overall missing data ({missing_pct:.1f}%). "
            "Simple median/mode imputation is generally safe."
        )
    elif missing_pct < 20:
        insights.append(
            f"[WARNING] Moderate missing data ({missing_pct:.1f}% overall). "
            "Review imputation strategy — consider model-based imputation for important features."
        )
    else:
        insights.append(
            f"[WARNING] High overall missing data ({missing_pct:.1f}%). "
            "Data quality is a concern. Verify data collection pipeline before analysis."
        )

    # ── 4. Per-column missing value warnings ──────────────────────────────
    for col_info in columns:
        mp = col_info.get("missing_pct", 0)
        sev = col_info.get("missing_severity", "none")
        col = col_info["name"]
        action = col_info.get("missing_action")

        if sev == "severe":
            action_text = "Recommend dropping this column unless domain knowledge justifies imputation."
            insights.append(
                f"[WARNING] Column '{col}' has {mp:.1f}% missing values (severe). "
                f"{action_text}"
            )
        elif sev == "moderate":
            strategy = "median imputation" if col_info.get("is_numeric") else "mode imputation"
            insights.append(
                f"[WARNING] Column '{col}' has {mp:.1f}% missing values (moderate). "
                f"Consider {strategy} or investigate why values are absent."
            )

    # ── 5. Target variable detection ──────────────────────────────────────
    if target_col:
        insights.append(
            f"[INSIGHT] Likely target variable detected: '{target_col}'. "
            "Relationship analysis is focused on this column."
        )

    # ── 6. Outlier warnings ────────────────────────────────────────────────
    outlier_summary = charts.get("outlier_summary", [])
    for o in outlier_summary[:5]:
        col, pct, n = o["col"], o["pct"], o["count"]
        if pct >= 10:
            insights.append(
                f"[WARNING] Column '{col}' has significant outliers: "
                f"{n:,} values ({pct:.1f}%) lie beyond the IQR fence. "
                "Investigate before modeling — outliers may distort predictions."
            )
        elif pct >= 3:
            insights.append(
                f"[WARNING] Column '{col}' contains {n:,} outliers ({pct:.1f}%). "
                "Consider capping at the 99th percentile or using robust scalers."
            )

    # ── 7. Strong correlations ─────────────────────────────────────────────
    strong = charts.get("strong_correlations", [])
    if strong:
        for s in strong[:5]:
            a, b, r = s["col_a"], s["col_b"], s["r"]
            direction = "positive" if r > 0 else "negative"
            strength  = "very strong" if abs(r) >= 0.9 else "strong"
            warning   = " Potential multicollinearity — consider removing one feature for linear models." if abs(r) >= 0.9 else ""
            insights.append(
                f"[TREND] {strength.capitalize()} {direction} relationship between "
                f"'{a}' and '{b}' (r = {r:.2f}).{warning}"
            )
    else:
        if len(numeric_cols) >= 2:
            insights.append("[INFO] No strongly correlated feature pairs found (|r| < 0.70).")

    # ── 8. Target correlations ─────────────────────────────────────────────
    target_corrs = charts.get("target_correlations", [])
    if target_corrs and target_col:
        for tc in target_corrs[:4]:
            col, r, p = tc["col"], tc["r"], tc["p"]
            strength = "strong" if abs(r) >= 0.7 else "moderate" if abs(r) >= 0.4 else None
            if strength:
                direction = "positively" if r > 0 else "negatively"
                sig = "statistically significant" if p < 0.05 else "not statistically significant"
                insights.append(
                    f"[INSIGHT] '{col}' is {strength}ly {direction} correlated with "
                    f"target '{target_col}' (r = {r:.2f}, p = {p:.4f} — {sig}). "
                    "This feature is likely a strong predictor."
                )

    # ── 9. Groupby / categorical vs target insights ────────────────────────
    groupby = charts.get("groupby_insights", [])
    for g in groupby[:4]:
        cat_col  = g["cat_col"]
        tgt      = g["target"]
        top_cat  = g["top_cat"]
        top_mean = g["top_mean"]
        low_cat  = g["low_cat"]
        low_mean = g["low_mean"]
        diff_pct = g["diff_pct"]
        if abs(diff_pct) >= 10:
            insights.append(
                f"[INSIGHT] '{cat_col}' category '{top_cat}' shows "
                f"avg {tgt} of {top_mean:,.2f} — {abs(diff_pct):.0f}% "
                f"{'above' if diff_pct > 0 else 'below'} the dataset mean. "
                f"'{low_cat}' scores lowest at {low_mean:,.2f}."
            )

    # ── 10. Numeric column distribution insights ───────────────────────────
    for col_info in columns:
        if not col_info.get("is_numeric"):
            continue
        col  = col_info["name"]
        skew = col_info.get("skewness")
        kurt = col_info.get("kurtosis")
        cv   = col_info.get("cv")
        mn   = col_info.get("min")
        mx   = col_info.get("max")
        z_extreme = col_info.get("z_extreme", 0)

        if skew is not None and abs(skew) > 2:
            direction = "right (positive)" if skew > 0 else "left (negative)"
            insights.append(
                f"[INFO] '{col}' is highly skewed {direction} (skewness = {skew:.2f}). "
                "Log or Box-Cox transformation is recommended before linear modeling."
            )
        elif skew is not None and abs(skew) > 1:
            insights.append(f"[INFO] '{col}' shows moderate skewness ({skew:.2f}).")

        if z_extreme and z_extreme > 0:
            insights.append(
                f"[WARNING] '{col}' has {z_extreme} extreme outlier(s) (|z| > 3). "
                "These may be data entry errors or genuine anomalies — inspect them."
            )

        if cv is not None and cv > 150:
            insights.append(
                f"[INFO] '{col}' has very high variability (CV = {cv:.0f}%). "
                "Consider normalization before modeling."
            )

        if mn is not None and mx is not None and mn < 0 and mx > 0:
            insights.append(
                f"[INFO] '{col}' spans negative to positive values. "
                "Verify this is expected — negative values may indicate data errors."
            )

    # ── 11. Categorical quality insights ──────────────────────────────────
    for col_info in columns:
        if col_info.get("is_numeric") or col_info.get("is_datetime"):
            continue
        col        = col_info["name"]
        unique     = col_info.get("unique", 0)
        dominant   = col_info.get("dominant_pct", 0.0)
        top_vals   = col_info.get("top_values", {})

        if unique == 1:
            insights.append(
                f"[WARNING] Column '{col}' has only one unique value — "
                "it provides zero predictive signal and should be dropped."
            )
        elif unique == rows:
            insights.append(
                f"[INFO] Column '{col}' appears to be a unique identifier "
                "(all values distinct). Not useful as a feature."
            )
        elif unique > 100:
            insights.append(
                f"[INFO] Column '{col}' has very high cardinality ({unique} unique values). "
                "Consider target encoding, hashing, or grouping rare categories."
            )

        if dominant > 80:
            top_key = list(top_vals.keys())[0] if top_vals else "?"
            insights.append(
                f"[WARNING] Column '{col}' is heavily dominated by "
                f"'{top_key}' ({dominant:.0f}% of rows). "
                "This class imbalance may affect model performance."
            )

    # ── 12. Datetime / time-series insights ───────────────────────────────
    if dt_cols:
        insights.append(
            f"[TREND] Datetime column(s) detected: {', '.join(dt_cols)}. "
            "Time-series trend charts have been generated. "
            "Consider lag features or seasonal decomposition for forecasting."
        )

    # ── 13. Dataset quality score ─────────────────────────────────────────
    quality_ok = (
        missing_pct < 5
        and dup_rows == 0
        and rows >= 200
        and not any(c.get("missing_severity") == "severe" for c in columns)
    )
    if quality_ok:
        insights.append(
            "[SUCCESS] Overall dataset quality looks good. "
            "Low missing values, no duplicates, and adequate sample size — "
            "ready for modeling or further analysis."
        )
    else:
        issues = []
        if missing_pct >= 5:
            issues.append(f"missing data ({missing_pct:.1f}%)")
        if dup_rows:
            issues.append(f"duplicate rows")
        if rows < 200:
            issues.append("small sample size")
        if issues:
            insights.append(
                f"[INFO] Address the following before modeling: {', '.join(issues)}."
            )

    # ── 14. Size / performance tips ────────────────────────────────────────
    if rows < 100:
        insights.append(
            "[WARNING] Dataset is very small (<100 rows). "
            "Statistical conclusions may be unreliable — gather more data if possible."
        )
    if len(numeric_cols) > 20:
        insights.append(
            f"[INFO] {len(numeric_cols)} numeric features detected. "
            "Consider dimensionality reduction (PCA) or feature selection to improve model performance."
        )

    # ── Sort and return ────────────────────────────────────────────────────
    insights = _deduplicate(insights)
    insights = _prioritize(insights)

    return "\n".join(insights)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _prioritize(insights: list[str]) -> list[str]:
    """Sort insights by tag priority."""
    def key(line: str) -> int:
        for tag, pri in _PRIORITY.items():
            if line.startswith(tag):
                return pri
        return 99
    return sorted(insights, key=key)


def _deduplicate(insights: list[str]) -> list[str]:
    seen, out = set(), []
    for i in insights:
        k = i[:80]
        if k not in seen:
            seen.add(k)
            out.append(i)
    return out


def _size_description(rows: int) -> str:
    if rows < 100:
        return "Very small dataset — use with caution."
    if rows < 1_000:
        return "Small dataset — suitable for exploration."
    if rows < 50_000:
        return "Medium-sized dataset."
    if rows < 500_000:
        return "Large dataset."
    return "Very large dataset — sampling was applied for performance."
