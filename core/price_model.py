"""Compatibility facade delegating to core.ml_engine."""
from core.ml_engine import (
    evaluate_used_price,
    infer_cpu_tier,
    normalize_condition,
)

VALID_CONDITIONS = ("Mulus", "Baik", "Lecet Pemakaian")


def classify_price_fairness(offered_price: int, predicted_price: float) -> str:
    if predicted_price <= 0:
        raise ValueError("Harga prediksi model tidak valid.")
    if offered_price < 0.90 * predicted_price:
        return "Di Bawah Pasar (Murah / Perlu Cek Fisik)"
    if offered_price <= 1.10 * predicted_price:
        return "Harga Wajar"
    return "Di Atas Pasar (Kemahalan)"


def estimate_used_price(
    brand: str,
    category: str,
    release_year: int,
    ram_gb: int,
    storage_gb: int,
    condition: str,
    battery_health: int,
    offered_price: int,
    cpu_tier: int | None = None,
) -> dict:
    val = evaluate_used_price(
        brand=brand,
        category=category,
        release_year=release_year,
        ram_gb=ram_gb,
        storage_gb=storage_gb,
        condition=condition,
        battery_health=battery_health,
        offered_price=offered_price,
        cpu_tier=cpu_tier,
    )
    return {
        "predicted_price_idr": val.predicted_price_idr,
        "offered_price_idr": val.offered_price_idr,
        "diff_idr": val.diff_idr,
        "diff_pct": val.diff_pct,
        "status": val.verdict_detail,
        "inferred_cpu_tier": val.inferred_cpu_tier,
        "device_age": val.device_age,
        "normalized_condition": val.condition,
    }


__all__ = [
    "VALID_CONDITIONS",
    "classify_price_fairness",
    "estimate_used_price",
    "infer_cpu_tier",
    "normalize_condition",
]
