"""
chart_generator.py  –  DataLens AI Engine  (v2)
Generates Matplotlib/Seaborn chart images (base64-encoded PNGs).
Smarter chart selection, clean column-name display, better styling.
"""

import io
import base64
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from typing import Any

logger = logging.getLogger(__name__)

# ── Colour palette (pastel purple SaaS theme) ─────────────────────────────────
DARK_BG   = "#0F172A"
CARD_BG   = "#1E293B"
BORDER    = "#334155"
TEXT      = "#94a3b8"
TEXT_LT   = "#cbd5e1"
PURPLE    = "#A78BFA"
VIOLET    = "#8B5CF6"
INDIGO    = "#818CF8"
EMERALD   = "#34D399"
AMBER     = "#FBBF24"
ROSE      = "#FB7185"
CYAN      = "#67E8F9"

PALETTE = [PURPLE, EMERALD, AMBER, CYAN, ROSE, INDIGO, "#F472B6", "#38BDF8"]

# ── Shared style helpers ──────────────────────────────────────────────────────

def _apply_style(fig: plt.Figure, ax) -> None:
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(CARD_BG)
    ax.tick_params(colors=TEXT, labelsize=8, which="both")
    ax.xaxis.label.set_color(TEXT_LT)
    ax.yaxis.label.set_color(TEXT_LT)
    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER)
    ax.grid(color=BORDER, linestyle="--", linewidth=0.4, alpha=0.7)
    ax.set_axisbelow(True)
    if ax.get_title():
        ax.title.set_color(TEXT_LT)
        ax.title.set_fontsize(10)
        ax.title.set_fontweight("semibold")


def _encode(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return encoded


def _display(col: str) -> str:
    """Return display-friendly column name (cleaned)."""
    import re
    col = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", col)
    col = col.replace("_", " ").replace("-", " ").replace(".", " ")
    abbrevs = {"usd": "(USD)", "id": "ID", "url": "URL", "pct": "(%)", "qty": "Qty"}
    words = []
    for w in col.split():
        low = w.lower()
        words.append(abbrevs.get(low, w.capitalize()))
    return " ".join(words)


def _trim_labels(labels: list[str], max_len: int = 18) -> list[str]:
    return [str(l)[:max_len] + ("…" if len(str(l)) > max_len else "") for l in labels]


# ── Individual chart generators ───────────────────────────────────────────────

def correlation_heatmap(df: pd.DataFrame, numeric_cols: list[str]) -> str | None:
    if len(numeric_cols) < 2:
        return None
    try:
        cols = numeric_cols[:16]   # cap at 16 for readability
        corr = df[cols].corr(numeric_only=True)
        n    = len(cols)
        size = max(6, min(14, n))
        fig, ax = plt.subplots(figsize=(size, size * 0.82))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        cmap = sns.diverging_palette(260, 10, as_cmap=True)
        sns.heatmap(
            corr, mask=mask, annot=n <= 12, fmt=".2f",
            linewidths=0.4, cmap=cmap, ax=ax,
            linecolor=BORDER, annot_kws={"size": 7, "color": TEXT_LT},
            cbar_kws={"shrink": 0.75, "label": "Pearson r"},
            vmin=-1, vmax=1,
        )
        ax.set_title("Correlation Matrix", pad=12)
        ax.set_xticklabels(
            [_display(c) for c in ax.get_xticklabels()],
            rotation=35, ha="right", fontsize=7,
        )
        ax.set_yticklabels(
            [_display(c) for c in ax.get_yticklabels()],
            rotation=0, fontsize=7,
        )
        _apply_style(fig, ax)
        fig.tight_layout()
        return _encode(fig)
    except Exception as e:
        logger.warning("correlation_heatmap error: %s", e)
        return None


def numeric_distribution(df: pd.DataFrame, col: str) -> str | None:
    try:
        series = df[col].dropna()
        if len(series) < 5:
            return None
        display = _display(col)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        fig.suptitle(f"Distribution — {display}", color=TEXT_LT, fontsize=10, fontweight="semibold", y=1.01)

        # Histogram
        ax = axes[0]
        ax.hist(series, bins=min(40, max(10, int(len(series)**0.5))),
                color=PURPLE, alpha=0.85, edgecolor=DARK_BG, linewidth=0.4)
        ax.axvline(series.mean(),   color=AMBER,   linestyle="--", linewidth=1.4,
                   label=f"Mean: {series.mean():.2f}")
        ax.axvline(series.median(), color=EMERALD, linestyle=":",  linewidth=1.4,
                   label=f"Median: {series.median():.2f}")
        ax.set_xlabel(display, fontsize=8)
        ax.set_ylabel("Frequency", fontsize=8)
        ax.set_title("Histogram", fontsize=9)
        leg = ax.legend(fontsize=7, facecolor=CARD_BG, edgecolor=BORDER, labelcolor=TEXT_LT)
        _apply_style(fig, ax)

        # Box plot
        ax2 = axes[1]
        bp = ax2.boxplot(
            series, vert=True, patch_artist=True, widths=0.5,
            boxprops=dict(facecolor=PURPLE + "55", color=VIOLET),
            medianprops=dict(color=AMBER, linewidth=2),
            whiskerprops=dict(color=TEXT, linewidth=1),
            capprops=dict(color=TEXT, linewidth=1),
            flierprops=dict(marker="o", markerfacecolor=ROSE, markersize=3, alpha=0.5, linestyle="none"),
        )
        ax2.set_xlabel(display, fontsize=8)
        ax2.set_title("Box Plot", fontsize=9)
        skew  = series.skew()
        kurt  = series.kurt()
        stats_text = f"n={len(series):,}  skew={skew:.2f}  kurt={kurt:.2f}"
        ax2.text(0.5, -0.15, stats_text, transform=ax2.transAxes,
                 ha="center", fontsize=7, color=TEXT)
        _apply_style(fig, ax2)

        fig.tight_layout()
        return _encode(fig)
    except Exception as e:
        logger.warning("numeric_distribution error for %s: %s", col, e)
        return None


def categorical_distribution(df: pd.DataFrame, col: str, top_n: int = 12) -> str | None:
    try:
        vc = df[col].value_counts().head(top_n)
        if len(vc) == 0:
            return None
        display = _display(col)
        fig, ax = plt.subplots(figsize=(8, max(3.5, len(vc) * 0.38)))

        labels = _trim_labels(vc.index.tolist())
        colors = [PALETTE[i % len(PALETTE)] for i in range(len(vc))]
        bars   = ax.barh(labels[::-1], vc.values[::-1],
                         color=colors[::-1], edgecolor=DARK_BG,
                         linewidth=0.4, height=0.65)

        # Percentage labels
        total = vc.sum()
        for bar, val in zip(bars, vc.values[::-1]):
            pct = val / total * 100
            ax.text(bar.get_width() + total * 0.005,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:,}  ({pct:.1f}%)",
                    va="center", ha="left", fontsize=7, color=TEXT)

        ax.set_xlabel("Count", fontsize=8)
        ax.set_title(f"Top {len(vc)} — {display}", pad=8)
        ax.set_xlim(0, total * 1.22)
        _apply_style(fig, ax)
        fig.tight_layout()
        return _encode(fig)
    except Exception as e:
        logger.warning("categorical_distribution error for %s: %s", col, e)
        return None


def time_series_chart(df: pd.DataFrame, dt_col: str, value_col: str) -> str | None:
    try:
        ts = df.set_index(dt_col)[value_col].resample("M").mean().dropna()
        if len(ts) < 3:
            return None
        display_v  = _display(value_col)
        display_dt = _display(dt_col)
        fig, ax = plt.subplots(figsize=(10, 4))

        ax.plot(ts.index, ts.values, color=PURPLE, linewidth=2,
                marker="o", markersize=4, markerfacecolor=AMBER,
                markeredgecolor=DARK_BG, zorder=3)
        ax.fill_between(ts.index, ts.values, alpha=0.12, color=PURPLE)

        # Rolling average
        if len(ts) >= 4:
            rolling = ts.rolling(3, center=True).mean()
            ax.plot(ts.index, rolling, color=CYAN, linewidth=1.4,
                    linestyle="--", alpha=0.75, label="3-period avg")
            ax.legend(fontsize=7, facecolor=CARD_BG, edgecolor=BORDER, labelcolor=TEXT_LT)

        ax.set_ylabel(display_v, fontsize=8)
        ax.set_title(f"{display_v} over Time ({display_dt})", pad=8)
        fig.autofmt_xdate(rotation=30)
        _apply_style(fig, ax)
        fig.tight_layout()
        return _encode(fig)
    except Exception as e:
        logger.warning("time_series_chart error: %s", e)
        return None


def scatter_plot(df: pd.DataFrame, x_col: str, y_col: str, hue_col: str | None = None) -> str | None:
    try:
        cols = [x_col, y_col] + ([hue_col] if hue_col else [])
        sample = df[cols].dropna().head(1500)
        if len(sample) < 5:
            return None
        dx, dy = _display(x_col), _display(y_col)
        fig, ax = plt.subplots(figsize=(7, 5))

        if hue_col and sample[hue_col].nunique() <= 8:
            cats = sample[hue_col].unique()
            for i, cat in enumerate(cats):
                mask = sample[hue_col] == cat
                ax.scatter(sample.loc[mask, x_col], sample.loc[mask, y_col],
                           alpha=0.55, color=PALETTE[i % len(PALETTE)],
                           edgecolors="none", s=18, label=str(cat))
            ax.legend(fontsize=7, facecolor=CARD_BG, edgecolor=BORDER, labelcolor=TEXT_LT, title=hue_col)
        else:
            ax.scatter(sample[x_col], sample[y_col], alpha=0.45, color=VIOLET,
                       edgecolors="none", s=18)

        # Regression line
        try:
            import numpy as np
            x_np = sample[x_col].values
            y_np = sample[y_col].values
            m, b = np.polyfit(x_np, y_np, 1)
            x_line = np.linspace(x_np.min(), x_np.max(), 100)
            ax.plot(x_line, m * x_line + b, color=AMBER, linewidth=1.5,
                    linestyle="--", alpha=0.8, label=f"Trend (r={np.corrcoef(x_np, y_np)[0,1]:.2f})")
            ax.legend(fontsize=7, facecolor=CARD_BG, edgecolor=BORDER, labelcolor=TEXT_LT)
        except Exception:
            pass

        ax.set_xlabel(dx, fontsize=8)
        ax.set_ylabel(dy, fontsize=8)
        ax.set_title(f"{dx} vs {dy}", pad=8)
        _apply_style(fig, ax)
        fig.tight_layout()
        return _encode(fig)
    except Exception as e:
        logger.warning("scatter_plot error: %s", e)
        return None


def missing_values_chart(df: pd.DataFrame) -> str | None:
    try:
        miss = df.isna().sum().sort_values(ascending=False)
        miss = miss[miss > 0].head(20)
        if miss.empty:
            return None
        pct   = (miss / len(df) * 100).round(1)
        labels = _trim_labels([_display(c) for c in miss.index.tolist()])

        fig, ax = plt.subplots(figsize=(8, max(3.5, len(miss) * 0.42)))
        colors  = [ROSE if p > 30 else AMBER if p > 5 else PURPLE for p in pct.values]
        bars    = ax.barh(labels[::-1], pct.values[::-1],
                          color=colors[::-1], edgecolor=DARK_BG,
                          linewidth=0.3, height=0.6)

        for bar, val in zip(bars, pct.values[::-1]):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}%", va="center", ha="left", fontsize=7, color=TEXT)

        ax.set_xlabel("Missing Values (%)", fontsize=8)
        ax.set_title("Missing Values by Column", pad=8)
        ax.set_xlim(0, 110)
        ax.axvline(5,  color=AMBER, linestyle=":", linewidth=0.8, alpha=0.6)
        ax.axvline(30, color=ROSE,  linestyle=":", linewidth=0.8, alpha=0.6)
        _apply_style(fig, ax)
        fig.tight_layout()
        return _encode(fig)
    except Exception as e:
        logger.warning("missing_values_chart error: %s", e)
        return None


def outlier_chart(df: pd.DataFrame, numeric_cols: list[str]) -> str | None:
    """Bar chart showing outlier percentage per numeric column."""
    try:
        records = []
        for col in numeric_cols[:12]:
            s = df[col].dropna()
            if len(s) < 10:
                continue
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr     = q3 - q1
            n_out   = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
            pct     = round(n_out / len(s) * 100, 1)
            if pct > 0:
                records.append({"col": _display(col), "pct": pct})
        if not records:
            return None
        records = sorted(records, key=lambda x: -x["pct"])
        labels  = [r["col"] for r in records]
        values  = [r["pct"] for r in records]
        colors  = [ROSE if v > 10 else AMBER if v > 3 else PURPLE for v in values]

        fig, ax = plt.subplots(figsize=(8, max(3.5, len(records) * 0.4)))
        ax.barh(labels[::-1], values[::-1], color=colors[::-1],
                edgecolor=DARK_BG, linewidth=0.3, height=0.6)
        for i, (lbl, val) in enumerate(zip(labels[::-1], values[::-1])):
            ax.text(val + 0.2, i, f"{val}%", va="center", fontsize=7, color=TEXT)
        ax.set_xlabel("Outlier (%)", fontsize=8)
        ax.set_title("Outlier Percentage by Column (IQR method)", pad=8)
        _apply_style(fig, ax)
        fig.tight_layout()
        return _encode(fig)
    except Exception as e:
        logger.warning("outlier_chart error: %s", e)
        return None


def target_correlation_chart(df: pd.DataFrame, target_col: str, numeric_cols: list[str]) -> str | None:
    """Horizontal bar chart: correlation of each feature with the target."""
    try:
        from scipy import stats as sp
        corrs = []
        for col in numeric_cols:
            if col == target_col:
                continue
            pair = df[[col, target_col]].dropna()
            if len(pair) < 10:
                continue
            r, _ = sp.pearsonr(pair[col], pair[target_col])
            if not (r != r):   # NaN check
                corrs.append({"col": _display(col), "r": round(float(r), 3)})
        if not corrs:
            return None
        corrs = sorted(corrs, key=lambda x: x["r"])

        labels = [c["col"] for c in corrs]
        values = [c["r"]   for c in corrs]
        colors = [EMERALD if v >= 0.4 else ROSE if v <= -0.4 else PURPLE for v in values]

        fig, ax = plt.subplots(figsize=(8, max(3.5, len(corrs) * 0.4)))
        ax.barh(labels, values, color=colors, edgecolor=DARK_BG, linewidth=0.3, height=0.65)
        ax.axvline(0,    color=BORDER, linewidth=1)
        ax.axvline( 0.7, color=EMERALD, linestyle=":", linewidth=0.8, alpha=0.5)
        ax.axvline(-0.7, color=ROSE,   linestyle=":", linewidth=0.8, alpha=0.5)
        ax.set_xlabel("Pearson r", fontsize=8)
        ax.set_title(f"Feature Correlations with Target: {_display(target_col)}", pad=8)
        ax.set_xlim(-1.05, 1.05)
        _apply_style(fig, ax)
        fig.tight_layout()
        return _encode(fig)
    except Exception as e:
        logger.warning("target_correlation_chart error: %s", e)
        return None


# ── Orchestrator ──────────────────────────────────────────────────────────────

def generate_all_charts(df: pd.DataFrame, profile: dict) -> dict[str, str]:
    """
    Returns dict of chart_name → base64 PNG string.
    Applies intelligent chart selection based on column types.
    """
    images: dict[str, str] = {}
    num_cols  = profile.get("numeric_columns", [])
    cat_cols  = profile.get("categorical_columns", [])
    dt_cols   = profile.get("datetime_columns", [])
    target    = profile.get("target_column")

    # Sample large datasets
    df_plot = df.sample(n=min(len(df), 50_000), random_state=42) if len(df) > 50_000 else df

    # ── Correlation heatmap
    if len(num_cols) >= 2:
        img = correlation_heatmap(df_plot, num_cols)
        if img:
            images["correlation_heatmap"] = img

    # ── Numeric: histogram + boxplot (up to 6)
    for col in num_cols[:6]:
        img = numeric_distribution(df_plot, col)
        if img:
            images[f"distribution_{col}"] = img

    # ── Categorical bar charts (up to 5)
    for col in cat_cols[:5]:
        img = categorical_distribution(df_plot, col)
        if img:
            images[f"categorical_{col}"] = img

    # ── Time series (first datetime × up to 3 numeric)
    for dt_col in dt_cols[:1]:
        for num_col in num_cols[:3]:
            img = time_series_chart(df_plot, dt_col, num_col)
            if img:
                images[f"timeseries_{num_col}"] = img

    # ── Scatter: strongest correlated pairs first (up to 3)
    corr_data = profile.get("correlation_matrix", {})
    scatter_done = 0
    if corr_data and scatter_done < 3:
        labels = corr_data.get("labels", [])
        matrix = corr_data.get("matrix", [])
        pairs  = []
        for i, a in enumerate(labels):
            for j, b in enumerate(labels):
                if j <= i:
                    continue
                v = matrix[i].get(b) if i < len(matrix) else None
                if v is not None:
                    pairs.append((abs(v), a, b))
        for _, a, b in sorted(pairs, reverse=True)[:3]:
            img = scatter_plot(df_plot, a, b)
            if img:
                images[f"scatter_{a}_vs_{b}"] = img
                scatter_done += 1

    # Fallback scatter if none done yet
    if scatter_done == 0 and len(num_cols) >= 2:
        img = scatter_plot(df_plot, num_cols[0], num_cols[1])
        if img:
            images["scatter_plot"] = img

    # ── Missing values chart
    img = missing_values_chart(df_plot)
    if img:
        images["missing_values_chart"] = img

    # ── Outlier chart
    if num_cols:
        img = outlier_chart(df_plot, num_cols)
        if img:
            images["outlier_chart"] = img

    # ── Target correlation chart
    if target and target in num_cols and len(num_cols) >= 2:
        img = target_correlation_chart(df_plot, target, num_cols)
        if img:
            images["target_correlations_chart"] = img

    logger.info("Generated %d chart image(s).", len(images))
    return images
