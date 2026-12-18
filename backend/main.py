from functools import lru_cache
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from backend.agent import (
    classify_error,
    generate_used_price_analysis,
    run_chat_turn,
)
from backend.schemas import (
    CatalogSummaryResponse,
    ChatRequest,
    ChatResponse,
    DatasetHealth,
    EstimateUsedRequest,
    EstimateUsedResponse,
    HealthResponse,
    MLMetrics,
)
from backend.tools import (
    build_valuation_dict,
    normalize_category,
    normalize_scenario,
)
from core.config import (
    DEFAULT_LLM_MODEL,
    FAISS_DIR_PATH,
    HARDWARE_PDF_PATH,
    PRICE_MODEL_PATH,
    PROJECT_ROOT,
    USED_GADGETS_CSV_PATH,
)
from core.retriever import get_dataset_freshness, load_gadgets_df

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


def _allowed_origins() -> list[str]:
    origins = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ]
    extra = os.getenv("CORS_ORIGINS", "").strip()
    if extra:
        for origin in extra.split(","):
            cleaned = origin.strip()
            if cleaned and cleaned not in origins:
                origins.append(cleaned)
    return origins


@lru_cache(maxsize=1)
def _compute_ml_metrics() -> tuple[int, bool, dict[str, Any]]:
    """Evaluate trained ML pipeline once on the 80:20 held-out test split and cache results."""
    used_rows = 0
    if USED_GADGETS_CSV_PATH.exists():
        used_df = pd.read_csv(USED_GADGETS_CSV_PATH)
        used_rows = int(len(used_df))
    else:
        used_df = pd.DataFrame()

    model_ready = PRICE_MODEL_PATH.exists()
    metrics = {"r2": 0.0, "mae_idr": 0, "rmse_idr": 0}
    if not model_ready or used_df.empty:
        return used_rows, model_ready, metrics

    try:
        cat_features = ["category", "brand", "condition"]
        num_features = [
            "release_year",
            "ram_gb",
            "storage_gb",
            "cpu_tier",
            "battery_health",
            "device_age",
        ]
        X = used_df[cat_features + num_features]
        y = used_df["used_price_idr"]
        _, X_test, _, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42
        )
        pipeline = joblib.load(PRICE_MODEL_PATH)
        y_pred = pipeline.predict(X_test)
        metrics = {
            "r2": round(float(r2_score(y_test, y_pred)), 4),
            "mae_idr": int(round(float(mean_absolute_error(y_test, y_pred)))),
            "rmse_idr": int(
                round(float(np.sqrt(mean_squared_error(y_test, y_pred))))
            ),
        }
    except Exception:
        model_ready = False

    return used_rows, model_ready, metrics


app = FastAPI(
    title="SpekCerdas AI API",
    version="2.0.0",
    description="Asisten AI rekomendasi gadget, perbandingan spesifikasi, estimasi harga bekas ML, dan glosarium hardware RAG.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(_, exc: RequestValidationError):
    first = exc.errors()[0] if exc.errors() else {}
    field = ".".join(str(part) for part in first.get("loc", []) if part != "body")
    msg = first.get("msg", "Input tidak valid.")
    detail = f"Validasi gagal pada '{field}': {msg}" if field else f"Validasi gagal: {msg}"
    return JSONResponse(status_code=400, content={"detail": detail})


@app.get("/api/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    df = load_gadgets_df()
    freshness = get_dataset_freshness()
    min_year = int(df["release_year"].min()) if not df.empty else 2022
    used_rows, ml_ready, ml_metrics = _compute_ml_metrics()

    return HealthResponse(
        status="ok",
        dataset=DatasetHealth(
            total_devices=int(freshness["total_devices"]),
            laptops=int(freshness["laptops"]),
            smartphones=int(freshness["smartphones"]),
            min_release_year=min_year,
            max_release_year=int(freshness["max_release_year"]),
            updated_label=str(freshness["updated_label"]),
        ),
        used_dataset_rows=used_rows,
        ml_model_ready=ml_ready,
        ml_metrics=MLMetrics(**ml_metrics),
        faiss_ready=(FAISS_DIR_PATH / "index.faiss").exists(),
        pdf_ready=HARDWARE_PDF_PATH.exists(),
        llm_model=DEFAULT_LLM_MODEL,
    )


@app.get("/api/catalog/summary", response_model=CatalogSummaryResponse)
def get_catalog_summary(
    budget: int = Query(default=10_000_000, ge=100_000, le=200_000_000),
    scenario: str = Query(default="Kuliah/Kantor"),
    category: str = Query(default="Semua"),
) -> CatalogSummaryResponse:
    df = load_gadgets_df()
    total_count = int(len(df))
    scenario_norm = normalize_scenario(scenario)
    category_norm = normalize_category(category)

    filtered = df[df["price_idr"] <= budget]
    if category_norm != "Semua":
        filtered = filtered[
            filtered["category"].str.lower() == category_norm.lower()
        ]

    laptops_matched = int((filtered["category"] == "Laptop").sum())
    smartphones_matched = int((filtered["category"] == "Smartphone").sum())
    brands = sorted(
        str(b) for b in filtered["brand"].dropna().unique().tolist()
    )
    min_year = (
        int(filtered["release_year"].min())
        if not filtered.empty
        else (int(df["release_year"].min()) if not df.empty else 2022)
    )
    max_year = (
        int(filtered["release_year"].max())
        if not filtered.empty
        else (int(df["release_year"].max()) if not df.empty else 2025)
    )

    return CatalogSummaryResponse(
        matched_count=int(len(filtered)),
        total_count=total_count,
        laptops_matched=laptops_matched,
        smartphones_matched=smartphones_matched,
        min_release_year=min_year,
        max_release_year=max_year,
        budget=budget,
        scenario=scenario_norm,
        category=category_norm,
        brands=brands,
    )


@app.post("/api/chat", response_model=ChatResponse)
async def post_chat(payload: ChatRequest) -> ChatResponse:
    try:
        result = await run_in_threadpool(
            run_chat_turn,
            payload.message,
            payload.history,
            payload.filters,
        )
        return ChatResponse(**result)
    except HTTPException:
        raise
    except Exception as exc:
        status_code, detail = classify_error(exc)
        raise HTTPException(status_code=status_code, detail=detail) from None


@app.post("/api/estimate-used", response_model=EstimateUsedResponse)
async def post_estimate_used(
    payload: EstimateUsedRequest,
) -> EstimateUsedResponse:
    try:
        valuation = build_valuation_dict(
            category=payload.category,
            brand=payload.brand,
            model_name=payload.model_name,
            release_year=payload.release_year,
            ram_gb=payload.ram_gb,
            storage_gb=payload.storage_gb,
            condition=payload.condition,
            battery_health=payload.battery_health,
            offered_price_idr=payload.offered_price_idr,
        )
        analysis = await run_in_threadpool(
            generate_used_price_analysis, valuation
        )
        return EstimateUsedResponse(
            valuation=valuation,
            analysis=analysis,
            tools_used=["estimate_used_price"],
            sources_used=["Regresi ML", "Function Calling"],
        )
    except HTTPException:
        raise
    except Exception as exc:
        status_code, detail = classify_error(exc)
        raise HTTPException(status_code=status_code, detail=detail) from None


if FRONTEND_DIST.is_dir():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.is_dir():
        app.mount(
            "/assets",
            StaticFiles(directory=str(assets_dir)),
            name="frontend-assets",
        )

    _dist_root = FRONTEND_DIST.resolve()

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_frontend(full_path: str):
        if full_path == "api" or full_path.startswith("api/"):
            raise HTTPException(
                status_code=404, detail="Endpoint API tidak ditemukan."
            )

        if full_path:
            candidate = (_dist_root / full_path).resolve()
            if (
                candidate.is_relative_to(_dist_root)
                and candidate.is_file()
            ):
                return FileResponse(candidate)

        index_file = _dist_root / "index.html"
        if index_file.is_file():
            return FileResponse(index_file)
        raise HTTPException(
            status_code=404, detail="Halaman frontend belum tersedia."
        )
