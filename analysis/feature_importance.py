"""
feature_importance.py  –  DataLens AI Engine  (v3)
Automated feature importance using Random Forest (Regressor or Classifier).
Detects the target variable, fits the model, and returns ranked importances
along with human-readable insights and a bar chart.
"""

import logging
import numpy as np
import pandas as pd
from typing import Any

logger = logging.getLogger(__name__)

MIN_ROWS         = 50
SAMPLE_SIZE      = 15_000
MAX_FEATURES     = 25
MAX_CATEGORIES   = 15   # max unique values to one-hot encode a categorical


def run_feature_importance(
    df: pd.DataFrame,
    profile: dict[str, Any],
) -> dict[str, Any]:
    """
    Detects target, fits a Random Forest, returns feature importance dict.
    Returns empty dict if not feasible.
    """
    result: dict[str, Any] = {}

    numeric_cols  = profile.get("numeric_columns", [])
    cat_cols      = profile.get("categorical_columns", [])
    target_col    = profile.get("target_column")

    if len(numeric_cols) < 2:
        return result
    if target_col not in numeric_cols and target_col not in cat_cols:
        return result
    if len(df) < MIN_ROWS:
        return result

    try:
        from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
        from sklearn.preprocessing import LabelEncoder

        # ── Prepare features ──────────────────────────────────────────────
        feature_cols = [c for c in numeric_cols if c != target_col][:MAX_FEATURES]

        # Add low-cardinality categoricals via label encoding
        for c in cat_cols:
            if c == target_col:
                continue
            if df[c].nunique() <= MAX_CATEGORIES:
                feature_cols.append(c)

        if not feature_cols:
            return result

        # Build working frame
        cols_needed = feature_cols + [target_col]
        df_model = df[cols_needed].dropna()

        if len(df_model) < MIN_ROWS:
            return result

        # Sample
        if len(df_model) > SAMPLE_SIZE:
            df_model = df_model.sample(n=SAMPLE_SIZE, random_state=42)

        # Encode categorical features
        X = df_model[feature_cols].copy()
        for c in cat_cols:
            if c in X.columns:
                le = LabelEncoder()
                X[c] = le.fit_transform(X[c].astype(str))

        y_raw = df_model[target_col]

        # ── Choose model type ─────────────────────────────────────────────
        is_classifier = (
            target_col in cat_cols
            or y_raw.nunique() <= 10
        )

        if is_classifier:
            le_y = LabelEncoder()
            y = le_y.fit_transform(y_raw.astype(str))
            model = RandomForestClassifier(
                n_estimators=120, random_state=42,
                max_depth=8, n_jobs=-1,
            )
            model_type = "classifier"
        else:
            y = y_raw.values
            model = RandomForestRegressor(
                n_estimators=120, random_state=42,
                max_depth=8, n_jobs=-1,
            )
            model_type = "regressor"

        model.fit(X, y)

        # ── Feature importances ───────────────────────────────────────────
        importances = model.feature_importances_
        ranked = sorted(
            zip(feature_cols, importances),
            key=lambda x: -x[1],
        )

        importance_list = [
            {
                "feature":    col,
                "display":    _display(col),
                "importance": round(float(imp), 5),
                "pct":        round(float(imp) * 100, 1),
            }
            for col, imp in ranked
        ]

        # OOB / accuracy proxy
        score: float | None = None
        try:
            score = round(float(model.score(X, y)), 4)
        except Exception:
            pass

        result = {
            "enabled":        True,
            "target":         target_col,
            "target_display": _display(target_col),
            "model_type":     model_type,
            "n_features":     len(feature_cols),
            "n_rows_used":    len(df_model),
            "model_score":    score,
            "importances":    importance_list,
            "top_features":   [x["feature"] for x in importance_list[:5]],
            "top_displays":   [x["display"]  for x in importance_list[:5]],
        }
        logger.info(
            "Feature importance: target=%s  model=%s  score=%.3f  top=%s",
            target_col, model_type, score or 0,
            [x["feature"] for x in importance_list[:3]],
        )

    except ImportError:
        logger.warning("scikit-learn not available — feature importance skipped.")
    except Exception as e:
        logger.warning("Feature importance failed: %s", e)

    return result


# ── Insight builder ───────────────────────────────────────────────────────────

def feature_importance_insights(fi: dict[str, Any]) -> list[str]:
    if not fi.get("enabled"):
        return []

    insights: list[str] = []
    target   = fi["target_display"]
    top      = fi["top_displays"]
    imps     = fi["importances"]
    score    = fi.get("model_score")
    mtype    = fi["model_type"]

    # Top drivers
    if top:
        top_str = " and ".join(
            f"'{t}'" for t in top[:3]
        )
        insights.append(
            f"[TREND] {top_str} "
            f"{'are' if len(top) > 1 else 'is'} the most influential "
            f"variable(s) affecting '{target}'."
        )

    # Individual top-2 details
    for item in imps[:2]:
        insights.append(
            f"[INSIGHT] '{item['display']}' explains {item['pct']:.1f}% "
            f"of the variance in '{target}'."
        )

    # Low-importance features
    low = [x for x in imps if x["pct"] < 1.0]
    if len(low) >= 3:
        low_names = ", ".join(f"'{x['display']}'" for x in low[:4])
        insights.append(
            f"[INFO] Features {low_names} contribute <1% importance "
            f"to '{target}' and could be dropped to reduce noise."
        )

    # Model quality hint
    if score is not None:
        if score >= 0.85:
            insights.append(
                f"[SUCCESS] Random Forest {mtype} explains {score*100:.0f}% "
                f"of variance in '{target}' — strong predictive structure detected."
            )
        elif score >= 0.5:
            insights.append(
                f"[INFO] Random Forest {mtype} R² = {score:.2f} for '{target}' — "
                "moderate predictability. More features or data may improve this."
            )
        else:
            insights.append(
                f"[INFO] Random Forest score = {score:.2f} for '{target}'. "
                "The target may be influenced by factors not captured in this dataset."
            )

    return insights


# ── Chart image ───────────────────────────────────────────────────────────────

def feature_importance_chart(fi: dict[str, Any]) -> str | None:
    if not fi.get("enabled"):
        return None
    try:
        import io, base64
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        DARK_BG = "#0F172A"; CARD_BG = "#1E293B"; BORDER = "#334155"
        TEXT = "#94a3b8"; TEXT_LT = "#cbd5e1"
        PURPLE = "#A78BFA"; VIOLET = "#8B5CF6"

        imps   = fi["importances"][:15]
        labels = [x["display"] for x in reversed(imps)]
        values = [x["importance"] for x in reversed(imps)]
        colors = [PURPLE if v >= sorted(values)[-3] else VIOLET for v in values]

        fig, ax = plt.subplots(figsize=(8, max(3.5, len(imps) * 0.42)))
        fig.patch.set_facecolor(DARK_BG)
        ax.set_facecolor(CARD_BG)

        bars = ax.barh(labels, values, color=colors, edgecolor=DARK_BG,
                       linewidth=0.3, height=0.65)
        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + max(values) * 0.01,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val*100:.1f}%", va="center", fontsize=7, color=TEXT)

        ax.set_xlabel("Feature Importance", fontsize=8, color=TEXT_LT)
        ax.set_title(
            f"Feature Importance — Target: {fi['target_display']}",
            fontsize=10, color=TEXT_LT, fontweight="semibold", pad=8,
        )
        ax.tick_params(colors=TEXT, labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER)
        ax.grid(color=BORDER, linestyle="--", linewidth=0.4, alpha=0.6, axis="x")
        ax.set_axisbelow(True)
        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor=DARK_BG)
        buf.seek(0)
        encoded = base64.b64encode(buf.read()).decode("utf-8")
        plt.close(fig)
        return encoded
    except Exception as e:
        logger.warning("feature_importance_chart error: %s", e)
        return None


# ── Helpers ───────────────────────────────────────────────────────────────────

def _display(col: str) -> str:
    import re
    col = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", col)
    col = col.replace("_", " ").replace("-", " ").replace(".", " ")
    abbrevs = {"usd": "(USD)", "id": "ID", "pct": "(%)", "qty": "Qty"}
    words = []
    for w in col.split():
        low = w.lower()
        words.append(abbrevs.get(low, w.capitalize()))
    return " ".join(words)
