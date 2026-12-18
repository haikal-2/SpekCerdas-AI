import math
from typing import Any


def clean_text(value: Any, fallback: str = "-") -> str:
    """Convert None/NaN values into clean fallback strings before LLM or UI rendering."""
    if value is None:
        return fallback
    if isinstance(value, float) and math.isnan(value):
        return fallback
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return fallback
    return text


def format_idr(amount: int | float | None) -> str:
    """Format Rupiah amounts with Indonesian dot separators."""
    if amount is None or (isinstance(amount, float) and math.isnan(amount)):
        return "Rp -"
    return f"Rp {int(round(float(amount))):,}".replace(",", ".")


def humanize_weight(weight_kg: float | int | None) -> str:
    """Format weight under 1.0 kg as integer grams and >= 1.0 kg with at most 2 decimals."""
    if weight_kg is None or (isinstance(weight_kg, float) and math.isnan(weight_kg)):
        return "-"
    val = float(weight_kg)
    if val <= 0:
        return "-"
    if val < 1.0:
        return f"{int(round(val * 1000))} gram"
    formatted = f"{val:.2f}".rstrip("0").rstrip(".")
    return f"{formatted} kg"


def humanize_battery(value: float | int | None, category: str) -> str:
    """Format battery capacity cleanly as Wh for laptops or mAh for smartphones."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    num = float(value)
    if num <= 0:
        return "-"
    if str(category).strip().lower() == "laptop":
        formatted = f"{num:.1f}".rstrip("0").rstrip(".")
        return f"{formatted} Wh"
    return f"{int(round(num))} mAh"


def format_storage(storage_gb: int | float | None) -> str:
    """Format storage concisely as GB or TB."""
    if storage_gb is None or (isinstance(storage_gb, float) and math.isnan(storage_gb)):
        return "-"
    gb = int(round(float(storage_gb)))
    if gb >= 1024 and gb % 1024 == 0:
        return f"{gb // 1024} TB"
    return f"{gb} GB"


def format_device_record(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize a raw catalog row into humanized, LLM-ready and UI-ready fields."""
    category = clean_text(row.get("category"), "Gadget")
    brand = clean_text(row.get("brand"), "")
    model_name = clean_text(row.get("model_name"), "")
    full_name = f"{brand} {model_name}".strip()

    ram_gb = int(round(float(row.get("ram_gb") or 0)))
    storage_str = format_storage(row.get("storage_gb"))
    weight_str = humanize_weight(row.get("weight_kg"))
    screen_inch = clean_text(row.get("screen_inch"))
    display_type = clean_text(row.get("display_type"))
    battery_str = humanize_battery(row.get("battery_mah_or_wh"), category)
    price_idr = int(round(float(row.get("price_idr") or 0)))
    tdp_watt = int(round(float(row.get("tdp_watt") or 0)))
    release_year = int(round(float(row.get("release_year") or 2024)))
    match_score = float(row.get("match_score") or 0.0)

    return {
        "device_id": clean_text(row.get("device_id")),
        "name": full_name,
        "brand": brand,
        "model_name": model_name,
        "category": category,
        "release_year": release_year,
        "price_idr": price_idr,
        "price_display": format_idr(price_idr),
        "cpu": clean_text(row.get("cpu")),
        "gpu": clean_text(row.get("gpu")),
        "ram_gb": ram_gb,
        "storage_display": storage_str,
        "ram_storage_display": f"{ram_gb} GB / {storage_str}",
        "display_type": display_type,
        "screen_inch": screen_inch,
        "screen_display": f'{screen_inch}" {display_type}',
        "weight_display": weight_str,
        "weight_screen_display": f'{weight_str} · {screen_inch}" {display_type}',
        "battery_display": battery_str,
        "tdp_display": f"{tdp_watt}W" if tdp_watt > 0 else "-",
        "cpu_tier": int(round(float(row.get("cpu_tier") or 2))),
        "gpu_tier": int(round(float(row.get("gpu_tier") or 1))),
        "match_score": round(match_score, 1),
    }
