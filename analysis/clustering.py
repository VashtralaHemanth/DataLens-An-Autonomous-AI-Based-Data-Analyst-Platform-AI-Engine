"""
clustering.py  –  DataLens AI Engine  (v3)
Automatic K-Means clustering with optimal-k selection via silhouette score.
Returns cluster labels, per-cluster stats, chart data, and human insights.
"""

import logging
import numpy as np
import pandas as pd
from typing import Any

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
MIN_ROWS_FOR_CLUSTERING  = 30
MAX_NUMERIC_COLS         = 20    # cap features fed to KMeans
SAMPLE_SIZE              = 10_000
K_RANGE                  = range(2, 6)   # try k = 2 … 5


def run_clustering(df: pd.DataFrame, numeric_cols: list[str]) -> dict[str, Any]:
    """
    Runs K-Means clustering on numeric columns.
    Returns a results dict (empty if clustering is not feasible).
    """
    result: dict[str, Any] = {}

    if len(numeric_cols) < 2:
        return result
    if len(df) < MIN_ROWS_FOR_CLUSTERING:
        return result

    try:
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import silhouette_score

        # Select + clean feature matrix
        feat_cols = numeric_cols[:MAX_NUMERIC_COLS]
        X_raw = df[feat_cols].dropna()
        if len(X_raw) < MIN_ROWS_FOR_CLUSTERING:
            return result

        # Sample for performance
        if len(X_raw) > SAMPLE_SIZE:
            X_raw = X_raw.sample(n=SAMPLE_SIZE, random_state=42)

        scaler = StandardScaler()
        X = scaler.fit_transform(X_raw)

        # ── Find optimal k via silhouette score ───────────────────────────
        best_k, best_score, best_labels = 2, -1.0, None
        scores: list[dict] = []

        for k in K_RANGE:
            if k >= len(X_raw):
                break
            km = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
            labels = km.fit_predict(X)
            try:
                score = float(silhouette_score(X, labels, sample_size=min(5000, len(X))))
            except Exception:
                score = 0.0
            scores.append({"k": k, "silhouette": round(score, 4)})
            if score > best_score:
                best_score, best_k, best_labels = score, k, labels

        # ── Per-cluster statistics ────────────────────────────────────────
        X_raw = X_raw.copy()
        X_raw["_cluster"] = best_labels
        cluster_stats = []
        for c in range(best_k):
            subset = X_raw[X_raw["_cluster"] == c][feat_cols]
            means = {col: round(float(subset[col].mean()), 4) for col in feat_cols}
            cluster_stats.append({
                "cluster":  c,
                "size":     int((X_raw["_cluster"] == c).sum()),
                "pct":      round((X_raw["_cluster"] == c).mean() * 100, 1),
                "means":    means,
            })

        # Sort clusters by size (largest first)
        cluster_stats.sort(key=lambda x: -x["size"])

        # ── 2-D scatter data (first two features) ────────────────────────
        c1, c2 = feat_cols[0], feat_cols[1]
        scatter_data = [
            {
                "x":       _safe(row[c1]),
                "y":       _safe(row[c2]),
                "cluster": int(row["_cluster"]),
            }
            for _, row in X_raw[[c1, c2, "_cluster"]].iterrows()
        ]

        result = {
            "enabled":        True,
            "optimal_k":      best_k,
            "silhouette_score": round(best_score, 4),
            "k_scores":       scores,
            "feature_cols":   feat_cols,
            "cluster_stats":  cluster_stats,
            "scatter_data":   scatter_data[:2000],   # cap for JSON size
            "x_col":          c1,
            "y_col":          c2,
        }
        logger.info("Clustering: k=%d  silhouette=%.3f", best_k, best_score)

    except ImportError:
        logger.warning("scikit-learn not available — clustering skipped.")
    except Exception as e:
        logger.warning("Clustering failed: %s", e)

    return result


# ── Insight builder ───────────────────────────────────────────────────────────

def clustering_insights(cluster_result: dict[str, Any]) -> list[str]:
    if not cluster_result.get("enabled"):
        return []

    insights: list[str] = []
    k     = cluster_result["optimal_k"]
    score = cluster_result["silhouette_score"]
    stats = cluster_result["cluster_stats"]
    feats = cluster_result["feature_cols"]

    quality = "well-separated" if score >= 0.5 else "moderately separated" if score >= 0.3 else "loosely grouped"
    insights.append(
        f"[INSIGHT] The dataset forms {k} distinct {quality} clusters "
        f"based on {len(feats)} numeric feature(s) "
        f"(silhouette score = {score:.2f})."
    )

    # Largest vs smallest cluster
    if len(stats) >= 2:
        big, small = stats[0], stats[-1]
        insights.append(
            f"[INFO] Largest cluster (#{big['cluster']}) contains {big['size']:,} rows "
            f"({big['pct']:.0f}% of data). "
            f"Smallest cluster (#{small['cluster']}) contains {small['size']:,} rows "
            f"({small['pct']:.0f}%)."
        )

    # Per-cluster distinguishing features (highest mean difference from overall)
    if len(feats) >= 2 and len(stats) >= 2:
        for s in stats[:3]:
            means = s["means"]
            # Find the feature where this cluster deviates most from cluster 0
            ref = stats[0]["means"]
            diffs = {f: abs(means.get(f, 0) - ref.get(f, 0)) for f in feats[:8]}
            top_f = max(diffs, key=diffs.get)
            insights.append(
                f"[INFO] Cluster #{s['cluster']} (n={s['size']:,}): "
                f"avg {_display(top_f)} = {means.get(top_f, 0):,.2f}."
            )

    return insights


# ── Chart image ───────────────────────────────────────────────────────────────

def cluster_scatter_image(cluster_result: dict[str, Any]) -> str | None:
    if not cluster_result.get("enabled"):
        return None
    try:
        import io, base64
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        DARK_BG = "#0F172A"; CARD_BG = "#1E293B"; BORDER = "#334155"
        TEXT_LT = "#cbd5e1"
        COLORS  = ["#A78BFA", "#34D399", "#FBBF24", "#FB7185", "#67E8F9"]

        data = cluster_result["scatter_data"]
        k    = cluster_result["optimal_k"]
        x_col = _display(cluster_result["x_col"])
        y_col = _display(cluster_result["y_col"])

        fig, ax = plt.subplots(figsize=(7, 5))
        fig.patch.set_facecolor(DARK_BG)
        ax.set_facecolor(CARD_BG)

        for c in range(k):
            pts = [d for d in data if d["cluster"] == c]
            xs  = [p["x"] for p in pts if p["x"] is not None]
            ys  = [p["y"] for p in pts if p["y"] is not None]
            ax.scatter(xs, ys, alpha=0.55, color=COLORS[c % len(COLORS)],
                       edgecolors="none", s=14, label=f"Cluster {c}")

        ax.set_xlabel(x_col, fontsize=8, color=TEXT_LT)
        ax.set_ylabel(y_col, fontsize=8, color=TEXT_LT)
        ax.set_title(f"K-Means Clusters (k={k})", fontsize=10, color=TEXT_LT, fontweight="semibold")
        ax.tick_params(colors=TEXT_LT, labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER)
        ax.grid(color=BORDER, linestyle="--", linewidth=0.4, alpha=0.6)
        leg = ax.legend(fontsize=7, facecolor=CARD_BG, edgecolor=BORDER, labelcolor=TEXT_LT)
        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor=DARK_BG)
        buf.seek(0)
        encoded = base64.b64encode(buf.read()).decode("utf-8")
        plt.close(fig)
        return encoded
    except Exception as e:
        logger.warning("cluster_scatter_image error: %s", e)
        return None


# ── Helpers ───────────────────────────────────────────────────────────────────

def _safe(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, float) and (val != val or abs(val) == float("inf")):
        return None
    return round(float(val), 4) if isinstance(val, float) else val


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
