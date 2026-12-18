from functools import lru_cache
import joblib
import pandas as pd

from core.config import (
    GADGETS_CSV_PATH,
    PRICE_MODEL_PATH,
    USED_GADGETS_CSV_PATH,
)
from core.state import UsedPriceValuation

CURRENT_YEAR = 2026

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
def _load_pipeline_cached(path_str: str):
    return joblib.load(path_str)


def _get_price_pipeline():
    if not PRICE_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model harga bekas tidak ditemukan: {PRICE_MODEL_PATH}"
        )

    try:
        import streamlit as st

        if getattr(st, "runtime", None) and st.runtime.exists():

            @st.cache_resource(show_spinner=False)
            def _st_load(path_str: str):
                return joblib.load(path_str)

            return _st_load(str(PRICE_MODEL_PATH))
    except Exception:
        pass

    return _load_pipeline_cached(str(PRICE_MODEL_PATH))


@lru_cache(maxsize=1)
def _load_reference_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    used_df = (
        pd.read_csv(USED_GADGETS_CSV_PATH)
        if USED_GADGETS_CSV_PATH.exists()
        else pd.DataFrame()
    )
    gadgets_df = (
        pd.read_csv(GADGETS_CSV_PATH)
        if GADGETS_CSV_PATH.exists()
        else pd.DataFrame()
    )
    return used_df, gadgets_df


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
    """Deterministically infer cpu_tier (1..5) from model match, reference tables, or RAM tier."""
    used_df, gadgets_df = _load_reference_tables()
    cat_l = category.strip().lower()
    brand_l = brand.strip().lower()
    model_l = model_name.strip().lower()

    if model_l and not gadgets_df.empty and "cpu_tier" in gadgets_df.columns:
        cat_rows = gadgets_df[gadgets_df["category"].str.lower() == cat_l]
        if not cat_rows.empty:
            full_names = (
                cat_rows["brand"].astype(str) + " " + cat_rows["model_name"].astype(str)
            ).str.lower()
            model_col = cat_rows["model_name"].astype(str).str.lower()
            exact_model = cat_rows[(model_col == model_l) | (full_names == model_l)]
            if exact_model.empty:
                exact_model = cat_rows[
                    model_col.apply(lambda m: model_l in m or m in model_l)
                    | full_names.apply(lambda f: model_l in f)
                ]
            if not exact_model.empty:
                return int(round(float(exact_model.iloc[0]["cpu_tier"])))

    for ref_df in (gadgets_df, used_df):
        if ref_df.empty or "cpu_tier" not in ref_df.columns:
            continue
        exact = ref_df[
            (ref_df["category"].str.lower() == cat_l)
            & (ref_df["brand"].str.lower() == brand_l)
            & (ref_df["ram_gb"] == ram_gb)
        ]
        if not exact.empty:
            return int(round(float(exact["cpu_tier"].median())))

        by_brand = ref_df[
            (ref_df["category"].str.lower() == cat_l)
            & (ref_df["brand"].str.lower() == brand_l)
        ]
        if not by_brand.empty:
            return int(round(float(by_brand["cpu_tier"].median())))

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


def evaluate_used_price(
    brand: str,
    category: str,
    release_year: int,
    ram_gb: int,
    storage_gb: int,
    condition: str,
    battery_health: int,
    offered_price: int | None = None,
    cpu_tier: int | None = None,
    model_name: str = "",
) -> UsedPriceValuation:
    """Predict fair used price range and deal verdict via trained RandomForest pipeline."""
    if ram_gb <= 0 or storage_gb <= 0:
        raise ValueError("RAM dan kapasitas penyimpanan harus bernilai positif.")
    if offered_price is not None and offered_price <= 0:
        raise ValueError("Harga tawaran harus lebih dari 0.")
    if not 1 <= battery_health <= 100:
        raise ValueError("Kesehatan baterai harus berada di rentang 1 sampai 100%.")
    if not 2015 <= release_year <= CURRENT_YEAR:
        raise ValueError(f"Tahun rilis harus di rentang 2015 sampai {CURRENT_YEAR}.")

    cat_norm = "Laptop" if category.strip().lower() == "laptop" else "Smartphone"
    cond_norm = normalize_condition(condition)
    resolved_cpu_tier = (
        max(1, min(5, int(cpu_tier)))
        if cpu_tier is not None
        else infer_cpu_tier(
            brand=brand,
            category=cat_norm,
            ram_gb=ram_gb,
            model_name=model_name,
        )
    )
    device_age = max(0, CURRENT_YEAR - int(release_year))

    features = pd.DataFrame(
        [
            {
                "category": cat_norm,
                "brand": brand.strip(),
                "release_year": int(release_year),
                "ram_gb": int(ram_gb),
                "storage_gb": int(storage_gb),
                "cpu_tier": int(resolved_cpu_tier),
                "condition": cond_norm,
                "battery_health": int(battery_health),
                "device_age": int(device_age),
            }
        ]
    )

    pipeline = _get_price_pipeline()
    predicted_raw = float(pipeline.predict(features)[0])
    predicted_idr = max(250_000, int(round(predicted_raw / 50_000) * 50_000))
    low_idr = max(200_000, int(round((predicted_idr * 0.90) / 50_000) * 50_000))
    high_idr = int(round((predicted_idr * 1.10) / 50_000) * 50_000)

    diff_idr = None
    diff_pct = None
    if offered_price is not None:
        diff_idr = int(offered_price) - predicted_idr
        diff_pct = round((diff_idr / predicted_idr) * 100, 1)
        if offered_price < low_idr:
            verdict = "Murah"
            verdict_detail = "Di Bawah Pasar (Murah, wajib cek fisik ketat)"
        elif offered_price <= high_idr:
            verdict = "Wajar"
            verdict_detail = "Harga Wajar (Masuk rentang pasar)"
        else:
            verdict = "Kemahalan"
            verdict_detail = "Di Atas Pasar (Kemahalan, disarankan nego)"
    else:
        verdict = "Estimasi Pasar"
        verdict_detail = "Rentang Nilai Pasar Wajar"

    return UsedPriceValuation(
        brand=brand.strip(),
        category=cat_norm,
        release_year=int(release_year),
        ram_gb=int(ram_gb),
        storage_gb=int(storage_gb),
        condition=cond_norm,
        battery_health=int(battery_health),
        inferred_cpu_tier=resolved_cpu_tier,
        device_age=device_age,
        low_price_idr=low_idr,
        predicted_price_idr=predicted_idr,
        high_price_idr=high_idr,
        offered_price_idr=int(offered_price) if offered_price is not None else None,
        diff_idr=diff_idr,
        diff_pct=diff_pct,
        verdict=verdict,
        verdict_detail=verdict_detail,
        tips=_build_inspection_tips(cat_norm, cond_norm, int(battery_health)),
    )
