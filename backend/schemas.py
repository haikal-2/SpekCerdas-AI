from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator


class ChatFilters(BaseModel):
    budget_max: int = Field(default=10_000_000, ge=100_000, le=200_000_000)
    scenario: str = Field(default="Kuliah/Kantor")
    category: str = Field(default="Semua")


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    history: list[HistoryMessage] = Field(default_factory=list)
    filters: ChatFilters = Field(default_factory=ChatFilters)

    @field_validator("message")
    @classmethod
    def _strip_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Pesan tidak boleh kosong.")
        return cleaned


class ChatResponse(BaseModel):
    reply: str
    tools_used: list[str] = Field(default_factory=list)
    sources_used: list[str] = Field(default_factory=list)
    matched_devices: list[dict[str, Any]] = Field(default_factory=list)
    comparison: dict[str, Any] | None = None
    valuation: dict[str, Any] | None = None
    follow_ups: list[str] = Field(default_factory=list)
    intent: str = "general"


class EstimateUsedRequest(BaseModel):
    category: str = Field(default="Laptop")
    brand: str = Field(..., min_length=1, max_length=100)
    model_name: str = Field(default="", max_length=150)
    release_year: int = Field(..., ge=2015, le=2026)
    ram_gb: int = Field(..., ge=1, le=256)
    storage_gb: int = Field(..., ge=16, le=16384)
    condition: str = Field(default="Baik")
    battery_health: int = Field(..., ge=1, le=100)
    offered_price_idr: int | None = Field(default=None, ge=0, le=200_000_000)

    @field_validator("brand")
    @classmethod
    def _strip_brand(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Merek perangkat wajib diisi.")
        return cleaned

    @field_validator("offered_price_idr")
    @classmethod
    def _normalize_offered_price(cls, value: int | None) -> int | None:
        if value is not None and value <= 0:
            return None
        return value


class EstimateUsedResponse(BaseModel):
    valuation: dict[str, Any]
    analysis: str
    tools_used: list[str]
    sources_used: list[str]


class DatasetHealth(BaseModel):
    total_devices: int
    laptops: int
    smartphones: int
    min_release_year: int
    max_release_year: int
    updated_label: str


class MLMetrics(BaseModel):
    r2: float
    mae_idr: int
    rmse_idr: int


class HealthResponse(BaseModel):
    status: str
    dataset: DatasetHealth
    used_dataset_rows: int
    ml_model_ready: bool
    ml_metrics: MLMetrics
    faiss_ready: bool
    pdf_ready: bool
    llm_model: str


class CatalogSummaryResponse(BaseModel):
    matched_count: int
    total_count: int
    laptops_matched: int
    smartphones_matched: int
    min_release_year: int
    max_release_year: int
    budget: int
    scenario: str
    category: str
    brands: list[str]
