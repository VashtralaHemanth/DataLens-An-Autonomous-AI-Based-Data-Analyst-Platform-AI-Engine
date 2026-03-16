"""
app.py – Autonomous Data Analyst AI Engine
FastAPI service that receives a dataset file, runs full EDA,
and returns JSON results to the Spring Boot backend.
"""

import logging
import time
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from analysis.data_profiler import profile_dataset
from analysis.data_cleaner import clean_dataset
from analysis.eda_analysis import run_eda
from analysis.chart_generator import generate_all_charts
from analysis.insight_generator import generate_insights


# ── Logging ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)

logger = logging.getLogger("ai-engine")


# ── FastAPI App ─────────────────────────────────────────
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


# ── Response Model ──────────────────────────────────────
class AnalyzeResponse(BaseModel):
    dataset_id: int
    summary: dict[str, Any]
    charts: dict[str, Any]
    chart_images: dict[str, str]
    insights: str
    cleaning_report: dict[str, Any]
    duration_ms: int


# ── Root Endpoint ───────────────────────────────────────
@app.get("/")
def root():
    return {
        "status": "ok",
        "service": "DataLens AI Engine",
        "version": "1.0.0"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


# ── Analysis Endpoint ───────────────────────────────────
@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(
    dataset_id: int = Form(...),
    file: UploadFile = File(...)
):

    t0 = time.perf_counter()
    logger.info("▶ Starting analysis for dataset_id=%s", dataset_id)

    try:
        df_raw = pd.read_csv(file.file)
        logger.info("Loaded dataset: %s rows × %s cols", *df_raw.shape)
    except Exception as e:
        logger.exception("Dataset load failed")
        raise HTTPException(status_code=422, detail=f"Cannot parse dataset: {e}")

    # 1️⃣ Profile raw dataset
    profile_raw = profile_dataset(df_raw)

    # 2️⃣ Clean dataset
    df_clean, cleaning_report = clean_dataset(df_raw)

    # 3️⃣ Profile cleaned dataset
    profile = profile_dataset(df_clean)

    # 4️⃣ Run EDA
    charts_data = run_eda(df_clean, profile)

    # 5️⃣ Generate chart images
    chart_images = generate_all_charts(df_clean, profile)

    # 6️⃣ Generate insights
    insights = generate_insights(profile, charts_data)

    duration_ms = int((time.perf_counter() - t0) * 1000)

    logger.info("✔ Analysis complete in %d ms", duration_ms)

    return AnalyzeResponse(
        dataset_id=dataset_id,
        summary=profile,
        charts=charts_data,
        chart_images=chart_images,
        insights=insights,
        cleaning_report=cleaning_report,
        duration_ms=duration_ms,
    )


# ── Local Run ───────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000)
