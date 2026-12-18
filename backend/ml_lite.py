import csv
from functools import lru_cache
import json
from typing import Any

from backend.catalog_lite import load_gadgets_rows, median_cpu_tier
from core.config import PROJECT_ROOT, USED_GADGETS_CSV_PATH

CURRENT_YEAR = 2026
TREES_MODEL_PATH = PROJECT_ROOT / "models" / "used_price_trees.json"

_CONDITION_ALIASES = {
    "mulus": "Mulus",
    "like new": "Mulus",
    "mint": "Mulus",
    "sangat baik": "Mulus",
    "baik": "Baik",
    "bagus": "Baik",
    "normal": "Baik",
    "good": "Baik",
    "lecet": "Lecet Pemakaian",
    "lecet pemakaian": "Lecet Pemakaian",
    "minus": "Lecet Pemakaian",
    "fair": "Lecet Pemakaian",
}


@lru_cache(maxsize=1)
def _load_trees_payload() -> dict[str, Any]:
    if not TREES_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model ringan harga bekas tidak ditemukan: {TREES_MODEL_PATH}"
        )
    return json.loads(TREES_MODEL_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _load_used_rows() -> tuple[dict[str, Any], ...]:
    if not USED_GADGETS_CSV_PATH.exists():
        return ()
    with open(USED_GADGETS_CSV_PATH, mode="r", encoding="utf-8", newline="") as fh:
        rows: list[dict[str, Any]] = []
        for raw in csv.DictReader(fh):
            rows.append(
                {
                    "category": raw.get("category", ""),
                    "brand": raw.get("brand", ""),
                    "ram_gb": int(round(float(raw.get("ram_gb") or 0))),
                    "cpu_tier": int(round(float(raw.get("cpu_tier") or 0))),
                }
            )
        return tuple(rows)


def is_ml_ready() -> bool:
    return TREES_MODEL_PATH.exists()


def get_ml_metrics() -> tuple[int, bool, dict[str, Any]]:
    used_rows = len(_load_used_rows())
    if not TREES_MODEL_PATH.exists():
        return used_rows, False, {"r2": 0.0, "mae_idr": 0, "rmse_idr": 0}
    try:
        payload = _load_trees_payload()
        metrics = payload.get("metrics", {})
        return (
            int(metrics.get("used_dataset_rows", used_rows)),
            True,
            {
                "r2": float(metrics.get("r2", 0.0)),
                "mae_idr": int(metrics.get("mae_idr", 0)),
                "rmse_idr": int(metrics.get("rmse_idr", 0)),
            },
        )
    except Exception:
        return used_rows, False, {"r2": 0.0, "mae_idr": 0, "rmse_idr": 0}


def normalize_condition(condition: str) -> str:
    cleaned = condition.strip().lower()
    if cleaned in _CONDITION_ALIASES:
        return _CONDITION_ALIASES[cleaned]
    for alias, canonical in _CONDITION_ALIASES.items():
        if alias in cleaned:
            return canonical
    return "Baik"


def infer_cpu_tier(
    brand: str,
    category: str,
    ram_gb: int,
    model_name: str = "",
) -> int:
    gadgets_rows = load_gadgets_rows()
    used_rows = list(_load_used_rows())
    cat_l = category.strip().lower()
    brand_l = brand.strip().lower()
    model_l = model_name.strip().lower()

    if model_l and gadgets_rows:
        cat_rows = [r for r in gadgets_rows if str(r["category"]).lower() == cat_l]
        for r in cat_rows:
            full_name = f"{r['brand']} {r['model_name']}".lower()
            m_name = str(r["model_name"]).lower()
            if m_name == model_l or full_name == model_l:
                return int(r["cpu_tier"])
        for r in cat_rows:
            full_name = f"{r['brand']} {r['model_name']}".lower()
            m_name = str(r["model_name"]).lower()
            if model_l in m_name or m_name in model_l or model_l in full_name:
                return int(r["cpu_tier"])

    for ref_rows in (gadgets_rows, used_rows):
        exact = [
            r
            for r in ref_rows
            if str(r.get("category", "")).lower() == cat_l
            and str(r.get("brand", "")).lower() == brand_l
            and int(r.get("ram_gb") or 0) == ram_gb
        ]
        tier = median_cpu_tier(exact)
        if tier is not None:
            return tier

        by_brand = [
            r
            for r in ref_rows
            if str(r.get("category", "")).lower() == cat_l
            and str(r.get("brand", "")).lower() == brand_l
        ]
        tier = median_cpu_tier(by_brand)
        if tier is not None:
            return tier

    if ram_gb >= 32:
        return 5
    if ram_gb >= 16:
        return 4
    if ram_gb >= 12:
        return 3
    return 2


def _build_inspection_tips(
    category: str, condition: str, battery_health: int
) -> list[str]:
    tips = []
    if battery_health < 82:
        tips.append(
            f"Battery health {battery_health}% sudah mendekati batas ganti; sisihkan bujet servis baterai."
        )
    else:
        tips.append(
            "Uji pengisian daya dan cek cycle count / battery health langsung di pengaturan perangkat."
        )

    if category == "Laptop":
        tips.append(
            "Periksa engsel, dead pixel layar, keyboard, dan jalankan stress test singkat untuk cek suhu kipas."
        )
    else:
        tips.append(
            "Pastikan IMEI resmi terdaftar, layar bebas shadow/burn-in, dan akun pemilik lama sudah keluar."
        )

    if condition == "Lecet Pemakaian":
        tips[1] = (
            "Karena kondisi lecet pemakaian, pastikan bekas benturan tidak memengaruhi port, engsel, atau kamera."
        )
    return tips[:2]


def _predict_forest(features: dict[str, Any]) -> float:
    payload = _load_trees_payload()
    vec: list[float] = []
    for col, cats in zip(payload["cat_features"], payload["categories"]):
        val = str(features[col])
        for c in cats:
            vec.append(1.0 if val == c else 0.0)
    for col in payload["num_features"]:
        vec.append(float(features[col]))

    total = 0.0
    trees = payload["trees"]
    for tr in trees:
        node = 0
        cl = tr["children_left"]
        cr = tr["children_right"]
        feat = tr["feature"]
        thr = tr["threshold"]
        while cl[node] != -1:
            node = cl[node] if vec[feat[node]] <= thr[node] else cr[node]
        total += tr["value"][node]
    return total / len(trees)


def evaluate_used_price_lite(
    brand: str,
    category: str,
    release_year: int,
    ram_gb: int,
    storage_gb: int,
    condition: str,
    battery_health: int,
    offered_price_idr: int | None = None,
    model_name: str = "",
) -> dict[str, Any]:
    if ram_gb <= 0 or storage_gb <= 0:
        raise ValueError("RAM dan kapasitas penyimpanan harus bernilai positif.")
    if offered_price_idr is not None and offered_price_idr <= 0:
        raise ValueError("Harga tawaran harus lebih dari 0.")
    if not 1 <= battery_health <= 100:
        raise ValueError("Kesehatan baterai harus berada di rentang 1 sampai 100%.")
    if not 2015 <= release_year <= CURRENT_YEAR:
        raise ValueError(f"Tahun rilis harus di rentang 2015 sampai {CURRENT_YEAR}.")

    cat_norm = "Laptop" if category.strip().lower() == "laptop" else "Smartphone"
    cond_norm = normalize_condition(condition)
    resolved_cpu_tier = infer_cpu_tier(
        brand=brand,
        category=cat_norm,
        ram_gb=ram_gb,
        model_name=model_name,
    )
    device_age = max(0, CURRENT_YEAR - int(release_year))

    predicted_raw = _predict_forest(
        {
            "category": cat_norm,
            "brand": brand.strip(),
            "condition": cond_norm,
            "release_year": int(release_year),
            "ram_gb": int(ram_gb),
            "storage_gb": int(storage_gb),
            "cpu_tier": int(resolved_cpu_tier),
            "battery_health": int(battery_health),
            "device_age": int(device_age),
        }
    )

    predicted_idr = max(250_000, int(round(predicted_raw / 50_000) * 50_000))
    low_idr = max(200_000, int(round((predicted_idr * 0.90) / 50_000) * 50_000))
    high_idr = int(round((predicted_idr * 1.10) / 50_000) * 50_000)

    diff_idr = None
    diff_pct = None
    if offered_price_idr is not None:
        diff_idr = int(offered_price_idr) - predicted_idr
        diff_pct = round((diff_idr / predicted_idr) * 100, 1)
        if offered_price_idr < low_idr:
            status = "Di Bawah Pasar"
            status_detail = "Di Bawah Pasar (Harga miring, wajib cek fisik dan fungsi secara ketat)"
        elif offered_price_idr <= high_idr:
            status = "Harga Wajar"
            status_detail = "Harga Wajar (Masuk rentang pasar normal)"
        else:
            status = "Kemahalan"
            status_detail = "Kemahalan (Di atas rentang pasar, disarankan negosiasi)"
    else:
        status = "Estimasi Pasar"
        status_detail = "Rentang Nilai Pasar Wajar"

    clean_model = (model_name or "").strip() or f"{brand.strip()} {cat_norm}"
    return {
        "category": cat_norm,
        "brand": brand.strip(),
        "model_name": clean_model,
        "release_year": int(release_year),
        "ram_gb": int(ram_gb),
        "storage_gb": int(storage_gb),
        "condition": cond_norm,
        "battery_health": int(battery_health),
        "inferred_cpu_tier": resolved_cpu_tier,
        "device_age": device_age,
        "low_price_idr": low_idr,
        "predicted_price_idr": predicted_idr,
        "high_price_idr": high_idr,
        "offered_price_idr": int(offered_price_idr) if offered_price_idr is not None else None,
        "diff_idr": diff_idr,
        "diff_pct": diff_pct,
        "status": status,
        "status_detail": status_detail,
        "tips": _build_inspection_tips(cat_norm, cond_norm, int(battery_health)),
    }
