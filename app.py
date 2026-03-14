"""
app.py  –  Autonomous Data Analyst AI Engine
FastAPI service that accepts a dataset file path, runs full EDA,
and returns JSON results to the Spring Boot backend.
"""

import logging
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from analysis.data_profiler  import profile_dataset
from analysis.data_cleaner   import clean_dataset
from analysis.eda_analysis   import run_eda
from analysis.chart_generator import generate_all_charts
from analysis.insight_generator import generate_insights

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ai-engine")

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="DataLens AI Engine",
    description="Autonomous EDA engine — profile, clean, analyse, chart, insight.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response models ─────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    dataset_id: int
    file_path: str
    filename: str | None = None


class AnalyzeResponse(BaseModel):
    dataset_id: int
    summary: dict[str, Any]
    charts: dict[str, Any]
    chart_images: dict[str, str]   # base64 PNGs
    insights: str
    cleaning_report: dict[str, Any]
    duration_ms: int


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_dataframe(file_path: str, filename: str | None) -> pd.DataFrame:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = (filename or file_path).lower().rsplit(".", 1)[-1]

    if ext == "csv":
        # Try comma first, then semicolon, then tab
        for sep in [",", ";", "\t"]:
            try:
                df = pd.read_csv(file_path, sep=sep, low_memory=False)
                if df.shape[1] > 1:
                    return df
            except Exception:
                continue
        return pd.read_csv(file_path, low_memory=False)

    if ext in ("xlsx", "xls"):
        return pd.read_excel(file_path)

    if ext == "json":
        return pd.read_json(file_path)

    # Fallback: try CSV
    return pd.read_csv(file_path, low_memory=False)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "ok", "service": "DataLens AI Engine", "version": "1.0.0"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    t0 = time.perf_counter()
    logger.info("▶ Starting analysis for dataset_id=%d  path=%s", req.dataset_id, req.file_path)

    # 1. Load
    try:
        df_raw = _load_dataframe(req.file_path, req.filename)
        logger.info("  Loaded: %s rows × %s cols", *df_raw.shape)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception("Load failed")
        raise HTTPException(status_code=422, detail=f"Cannot parse file: {e}")

    # 2. Profile (raw)
    profile_raw = profile_dataset(df_raw)

    # 3. Clean
    df_clean, cleaning_report = clean_dataset(df_raw)
    logger.info("  Cleaned: %s rows × %s cols", *df_clean.shape)

    # 4. Profile (clean)
    profile = profile_dataset(df_clean)

    # 5. EDA  (chart-ready JSON data)
    charts_data = run_eda(df_clean, profile)

    # 6. Chart images (base64 PNGs)
    chart_images = generate_all_charts(df_clean, profile)
    logger.info("  Generated %d chart images", len(chart_images))

    # 7. Insights
    insights = generate_insights(profile, charts_data)

    duration_ms = int((time.perf_counter() - t0) * 1000)
    logger.info("✔ Analysis complete in %d ms", duration_ms)

    return AnalyzeResponse(
        dataset_id=req.dataset_id,
        summary=profile,
        charts=charts_data,
        chart_images=chart_images,
        insights=insights,
        cleaning_report=cleaning_report,
        duration_ms=duration_ms,
    )


@app.post("/profile")
def profile_only(req: AnalyzeRequest):
    """Quick profile without full EDA — useful for dataset previews."""
    try:
        df = _load_dataframe(req.file_path, req.filename)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))

    profile = profile_dataset(df)
    return {"dataset_id": req.dataset_id, "profile": profile}


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
