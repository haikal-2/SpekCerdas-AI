from contextvars import ContextVar, Token
from typing import Any

from langchain.tools import tool

from backend.catalog_lite import (
    SCENARIO_WEIGHTS,
    compare_devices,
    load_gadgets_rows,
    retrieve_diversified_devices,
)
from backend.ml_lite import evaluate_used_price_lite
from backend.rag_lite import search_hardware_glossary_lite
from core.formatter import format_device_record, format_idr

_TURN_TRACKER: ContextVar[dict[str, Any] | None] = ContextVar(
    "spekcerdas_backend_turn_tracker", default=None
)

_SCENARIO_ALIASES: dict[str, str] = {
    "kuliah/kantor": "Kuliah/Kantor",
    "kuliah": "Kuliah/Kantor",
    "kantor": "Kuliah/Kantor",
    "kerja": "Kuliah/Kantor",
    "office": "Kuliah/Kantor",
    "produktivitas": "Kuliah/Kantor",
    "desain/editing": "Desain/Editing",
    "desain": "Desain/Editing",
    "editing": "Desain/Editing",
    "video editing": "Desain/Editing",
    "konten kreator": "Konten Kreator",
    "kreator": "Konten Kreator",
    "content creator": "Konten Kreator",
    "gaming": "Gaming",
    "game": "Gaming",
}

_CATEGORY_ALIASES: dict[str, str] = {
    "semua": "Semua",
    "all": "Semua",
    "gadget": "Semua",
    "laptop": "Laptop",
    "notebook": "Laptop",
    "ultrabook": "Laptop",
    "smartphone": "Smartphone",
    "hp": "Smartphone",
    "handphone": "Smartphone",
    "ponsel": "Smartphone",
    "phone": "Smartphone",
}


def create_turn_tracker(explicit_category: str | None = None) -> dict[str, Any]:
    return {
        "tools_used": [],
        "sources_used": [],
        "matched_devices": [],
        "comparison": None,
        "valuation": None,
        "explicit_category": explicit_category,
    }


def set_turn_tracker(tracker: dict[str, Any]) -> Token[dict[str, Any] | None]:
    return _TURN_TRACKER.set(tracker)


def reset_turn_tracker(token: Token[dict[str, Any] | None]) -> None:
    _TURN_TRACKER.reset(token)


def _record_usage(tool_name: str, sources: list[str]) -> dict[str, Any] | None:
    tracker = _TURN_TRACKER.get()
    if tracker is None:
        return None
    if tool_name not in tracker["tools_used"]:
        tracker["tools_used"].append(tool_name)
    for src in sources:
        if src not in tracker["sources_used"]:
            tracker["sources_used"].append(src)
    return tracker


def normalize_scenario(scenario: str) -> str:
    cleaned = (scenario or "").strip()
    if cleaned in SCENARIO_WEIGHTS:
        return cleaned
    lowered = cleaned.lower()
    if lowered in _SCENARIO_ALIASES:
        return _SCENARIO_ALIASES[lowered]
    for alias, canonical in _SCENARIO_ALIASES.items():
        if alias in lowered:
            return canonical
    return "Kuliah/Kantor"


def normalize_category(category: str) -> str:
    cleaned = (category or "").strip().lower()
    if cleaned in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[cleaned]
    for alias, canonical in _CATEGORY_ALIASES.items():
        if alias in cleaned:
            return canonical
    return "Semua"


def build_valuation_dict(
    category: str,
    brand: str,
    model_name: str,
    release_year: int,
    ram_gb: int,
    storage_gb: int,
    condition: str,
    battery_health: int,
    offered_price_idr: int | None = None,
) -> dict[str, Any]:
    """Run ML used-price regression and normalize into the rubric-aligned valuation schema."""
    normalized_offered = (
        int(offered_price_idr)
        if offered_price_idr is not None and int(offered_price_idr) > 0
        else None
    )
    return evaluate_used_price_lite(
        brand=brand,
        category=category,
        release_year=release_year,
        ram_gb=ram_gb,
        storage_gb=storage_gb,
        condition=condition,
        battery_health=battery_health,
        offered_price_idr=normalized_offered,
        model_name=model_name,
    )


@tool
def recommend_gadgets(
    max_budget_idr: int,
    scenario: str = "Kuliah/Kantor",
    category: str = "Semua",
    top_k: int = 3,
) -> str:
    """Filter dan urutkan rekomendasi laptop/smartphone dari katalog CSV SpekCerdas berdasarkan anggaran maksimum (IDR), skenario pemakaian (Kuliah/Kantor, Desain/Editing, Konten Kreator, Gaming), kategori (Semua, Laptop, Smartphone), dan jumlah hasil top_k."""
    scenario_norm = normalize_scenario(scenario)
    category_norm = normalize_category(category)
    clamped_k = max(1, min(6, int(top_k)))

    tracker = _record_usage(
        "recommend_gadgets", ["CSV Spesifikasi", "Function Calling"]
    )
    if (
        category_norm == "Semua"
        and tracker is not None
        and tracker.get("explicit_category") in ("Laptop", "Smartphone")
    ):
        category_norm = tracker["explicit_category"]

    try:
        catalog_rows = load_gadgets_rows()
        rows = retrieve_diversified_devices(
            rows=catalog_rows,
            max_budget=int(max_budget_idr),
            scenario=scenario_norm,
            category=category_norm,
            top_k=clamped_k,
        )
    except Exception as exc:
        return f"GAGAL_REKOMENDASI: {exc}"

    if not rows:
        if category_norm != "Semua":
            cat_rows = [
                r for r in catalog_rows if str(r["category"]).lower() == category_norm.lower()
            ]
        else:
            cat_rows = catalog_rows
        min_price = (
            min((int(r["price_idr"]) for r in cat_rows), default=0)
            if cat_rows
            else min((int(r["price_idr"]) for r in catalog_rows), default=0)
        )
        return (
            f"TIDAK_DITEMUKAN: Tidak ada perangkat kategori '{category_norm}' dengan harga <= "
            f"{format_idr(max_budget_idr)} di katalog SpekCerdas. "
            f"Harga terendah yang tersedia untuk kategori '{category_norm}' adalah {format_idr(min_price)}."
        )

    formatted = [format_device_record(row) for row in rows]
    if tracker is not None:
        tracker["matched_devices"] = formatted

    lines = [
        f"Hasil Rekomendasi Katalog (skenario={scenario_norm}, kategori={category_norm}, budget_maks={format_idr(max_budget_idr)}):"
    ]
    for idx, item in enumerate(formatted, start=1):
        lines.append(
            f"{idx}. [{item['device_id']}] {item['name']} ({item['category']}, {item['release_year']}) | "
            f"Harga: {item['price_display']} | Skor Cocok: {item['match_score']}/100 | "
            f"CPU: {item['cpu']} | GPU: {item['gpu']} | RAM/Storage: {item['ram_storage_display']} | "
            f"Layar: {item['screen_display']} | Baterai: {item['battery_display']} | "
            f"Bobot: {item['weight_display']} | TDP: {item['tdp_display']}"
        )
    return "\n".join(lines)


@tool
def compare_gadgets(device_a: str, device_b: str) -> str:
    """Bandingkan dua perangkat (laptop atau smartphone) secara head-to-head dari katalog CSV SpekCerdas berdasarkan nama merek dan modelnya."""
    tracker = _record_usage(
        "compare_gadgets", ["CSV Spesifikasi", "Function Calling"]
    )

    try:
        catalog_rows = load_gadgets_rows()
        result = compare_devices(rows=catalog_rows, device_a=device_a, device_b=device_b)
    except Exception as exc:
        return f"GAGAL_BANDINGKAN: {exc}"

    if not result["found"]:
        missing_str = ", ".join(result["missing"])
        suggestion_parts = [
            f"Alternatif mirip untuk '{name}': {', '.join(items)}"
            for name, items in result["suggestions"].items()
            if items
        ]
        sugg_text = " | ".join(suggestion_parts)
        return f"PERANGKAT_TIDAK_DITEMUKAN: {missing_str}. {sugg_text}".strip()

    fmt_a = format_device_record(result["device_a"])
    fmt_b = format_device_record(result["device_b"])
    if tracker is not None:
        tracker["comparison"] = {"device_a": fmt_a, "device_b": fmt_b}

    return (
        f"Perbandingan Head-to-Head Katalog SpekCerdas:\n"
        f"- Device A: {fmt_a['name']} ({fmt_a['category']}, Rilis {fmt_a['release_year']}) | "
        f"Harga: {fmt_a['price_display']} | CPU: {fmt_a['cpu']} | GPU: {fmt_a['gpu']} | "
        f"RAM/Storage: {fmt_a['ram_storage_display']} | Layar: {fmt_a['screen_display']} | "
        f"Baterai: {fmt_a['battery_display']} | Bobot: {fmt_a['weight_display']} | TDP: {fmt_a['tdp_display']}\n"
        f"- Device B: {fmt_b['name']} ({fmt_b['category']}, Rilis {fmt_b['release_year']}) | "
        f"Harga: {fmt_b['price_display']} | CPU: {fmt_b['cpu']} | GPU: {fmt_b['gpu']} | "
        f"RAM/Storage: {fmt_b['ram_storage_display']} | Layar: {fmt_b['screen_display']} | "
        f"Baterai: {fmt_b['battery_display']} | Bobot: {fmt_b['weight_display']} | TDP: {fmt_b['tdp_display']}"
    )


@tool
def estimate_used_price(
    category: str,
    brand: str,
    model_name: str,
    release_year: int,
    ram_gb: int,
    storage_gb: int,
    condition: str,
    battery_health: int,
    offered_price_idr: int | None = None,
) -> str:
    """Prediksi rentang harga pasar wajar gadget bekas menggunakan model regresi Machine Learning (RandomForest) dan nilai apakah harga tawaran termasuk Di Bawah Pasar, Harga Wajar, atau Kemahalan."""
    tracker = _record_usage(
        "estimate_used_price", ["Regresi ML", "Function Calling"]
    )

    try:
        valuation = build_valuation_dict(
            category=category,
            brand=brand,
            model_name=model_name,
            release_year=release_year,
            ram_gb=ram_gb,
            storage_gb=storage_gb,
            condition=condition,
            battery_health=battery_health,
            offered_price_idr=offered_price_idr,
        )
    except Exception as exc:
        return f"GAGAL_ESTIMASI: {exc}"

    if tracker is not None:
        tracker["valuation"] = valuation

    offered_line = (
        f"Harga Tawaran: {format_idr(valuation['offered_price_idr'])} "
        f"(Selisih {valuation['diff_pct']:+.1f}% atau {format_idr(abs(valuation['diff_idr']))})"
        if valuation["offered_price_idr"] is not None
        and valuation["diff_pct"] is not None
        and valuation["diff_idr"] is not None
        else "Harga Tawaran: Tidak disebutkan"
    )
    return (
        f"Hasil Regresi ML Harga Bekas ({valuation['model_name']}, {valuation['brand']} {valuation['category']} "
        f"{valuation['release_year']}, RAM {valuation['ram_gb']} GB, Storage {valuation['storage_gb']} GB, "
        f"Kondisi {valuation['condition']}, Battery Health {valuation['battery_health']}%):\n"
        f"- Rentang Harga Wajar: {format_idr(valuation['low_price_idr'])} s.d. {format_idr(valuation['high_price_idr'])}\n"
        f"- Prediksi Tengah: {format_idr(valuation['predicted_price_idr'])}\n"
        f"- {offered_line}\n"
        f"- Status: {valuation['status']} ({valuation['status_detail']})\n"
        f"- Tips Pengecekan: {'; '.join(valuation['tips'])}"
    )


@tool
def search_hardware_glossary(query: str) -> str:
    """Cari penjelasan istilah hardware (seperti TDP, chipset, GPU integrated vs discrete, IPS vs OLED/AMOLED, DDR4/DDR5, NVMe, refresh rate, battery health) dari panduan_hardware.pdf menggunakan pencarian vektor FAISS."""
    _record_usage(
        "search_hardware_glossary", ["RAG Glosarium PDF", "Function Calling"]
    )

    try:
        hits = search_hardware_glossary_lite(query=query, k=4)
    except Exception as exc:
        return f"GAGAL_RAG: {exc}"

    if not hits:
        return "TIDAK_DITEMUKAN: Tidak ada penjelasan relevan di panduan_hardware.pdf."

    chunks = [
        f"[panduan_hardware.pdf hal. {int(hit['page']) + 1}]\n{hit['content']}"
        for hit in hits
    ]
    return "\n\n".join(chunks)


TOOLS = [
    recommend_gadgets,
    compare_gadgets,
    estimate_used_price,
    search_hardware_glossary,
]
