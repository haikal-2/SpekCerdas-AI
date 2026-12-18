from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field

MODE_OPTIONS: tuple[str, ...] = (
    "Auto",
    "Rekomendasi",
    "Bandingkan",
    "Cek Harga Bekas",
    "Glosarium",
)

SCENARIO_OPTIONS: tuple[str, ...] = (
    "Kuliah/Kantor",
    "Desain/Editing",
    "Konten Kreator",
    "Gaming",
)

CATEGORY_OPTIONS: tuple[str, ...] = (
    "Semua",
    "Laptop",
    "Smartphone",
)

CONDITION_OPTIONS: tuple[str, ...] = (
    "Mulus",
    "Baik",
    "Lecet Pemakaian",
)


class IntentType(str, Enum):
    CASUAL_CHAT = "CASUAL_CHAT"
    RECOMMENDATION = "RECOMMENDATION"
    COMPARISON = "COMPARISON"
    USED_PRICE_ML = "USED_PRICE_ML"
    GLOSSARY = "GLOSSARY"


class FilterState(BaseModel):
    mode: str = "Auto"
    budget: int = 10_000_000
    scenario: str = "Kuliah/Kantor"
    category: str = "Semua"


class RoutedIntent(BaseModel):
    intent: IntentType
    effective_budget: int
    effective_category: str
    effective_scenario: str
    explicit_brands: list[str] = Field(default_factory=list)
    compare_targets: tuple[str, str] | None = None


class RecommendationCard(BaseModel):
    device_id: str
    name: str
    brand: str
    category: str
    release_year: int
    price_idr: int
    price_display: str
    match_score: float
    cpu_display: str
    ram_storage_display: str
    weight_screen_display: str
    why_it_fits: str = ""
    tradeoff: str = ""


class ComparisonPayload(BaseModel):
    device_a: dict[str, Any]
    device_b: dict[str, Any]


class UsedPriceValuation(BaseModel):
    brand: str
    category: str
    release_year: int
    ram_gb: int
    storage_gb: int
    condition: str
    battery_health: int
    inferred_cpu_tier: int
    device_age: int
    low_price_idr: int
    predicted_price_idr: int
    high_price_idr: int
    offered_price_idr: int | None = None
    diff_idr: int | None = None
    diff_pct: float | None = None
    verdict: Literal["Murah", "Wajar", "Kemahalan", "Estimasi Pasar"]
    verdict_detail: str
    tips: list[str] = Field(default_factory=list)


class ChatTurnResult(BaseModel):
    intent: IntentType
    narrative: str
    recommendations: list[RecommendationCard] = Field(default_factory=list)
    comparison: ComparisonPayload | None = None
    valuation: UsedPriceValuation | None = None
    data_sources: list[str] = Field(default_factory=list)
    follow_ups: list[str] = Field(default_factory=list)
