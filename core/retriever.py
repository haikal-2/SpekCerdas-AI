from datetime import datetime
from functools import lru_cache
import re
import pandas as pd

from core.config import GADGETS_CSV_PATH

SCENARIO_WEIGHTS: dict[str, dict[str, float]] = {
    "Kuliah/Kantor": {
        "cpu_tier": 0.25,
        "ram_gb": 0.25,
        "storage_gb": 0.20,
        "gpu_tier": 0.05,
        "portability_score": 0.25,
    },
    "Desain/Editing": {
        "cpu_tier": 0.30,
        "ram_gb": 0.25,
        "storage_gb": 0.15,
        "gpu_tier": 0.25,
        "portability_score": 0.05,
    },
    "Konten Kreator": {
        "cpu_tier": 0.28,
        "ram_gb": 0.22,
        "storage_gb": 0.20,
        "gpu_tier": 0.22,
        "portability_score": 0.08,
    },
    "Gaming": {
        "cpu_tier": 0.25,
        "ram_gb": 0.15,
        "storage_gb": 0.05,
        "gpu_tier": 0.55,
        "portability_score": 0.00,
    },
}

_BRAND_FAMILIES = {
    "xiaomi": "xiaomi_family",
    "poco": "xiaomi_family",
    "redmi": "xiaomi_family",
}


@lru_cache(maxsize=1)
def _read_csv_cached(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


def load_gadgets_df() -> pd.DataFrame:
    """Load cleaned catalog with Streamlit cache_data when running inside Streamlit."""
    if not GADGETS_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Dataset katalog tidak ditemukan: {GADGETS_CSV_PATH}"
        )

    try:
        import streamlit as st

        if getattr(st, "runtime", None) and st.runtime.exists():

            @st.cache_data(show_spinner=False)
            def _st_read(path_str: str) -> pd.DataFrame:
                return pd.read_csv(path_str)

            return _st_read(str(GADGETS_CSV_PATH)).copy()
    except Exception:
        pass

    return _read_csv_cached(str(GADGETS_CSV_PATH)).copy()


def get_dataset_freshness() -> dict[str, str | int]:
    """Return dataset summary counts for UI transparency."""
    df = load_gadgets_df()
    mtime = datetime.fromtimestamp(GADGETS_CSV_PATH.stat().st_mtime)
    return {
        "total_devices": int(len(df)),
        "laptops": int((df["category"] == "Laptop").sum()),
        "smartphones": int((df["category"] == "Smartphone").sum()),
        "max_release_year": int(df["release_year"].max()) if not df.empty else 2025,
        "updated_label": mtime.strftime("%d %b %Y"),
    }


def count_matching_devices(max_budget: int, category: str = "Semua") -> tuple[int, int]:
    """Return (matching_count, total_count) for real-time Context Status Bar feedback."""
    df = load_gadgets_df()
    total = int(len(df))
    if df.empty or max_budget <= 0:
        return 0, total
    filtered = df[df["price_idr"] <= max_budget]
    if category and category.lower() != "semua":
        filtered = filtered[
            filtered["category"].str.lower() == category.strip().lower()
        ]
    return int(len(filtered)), total


def _brand_family(brand: str) -> str:
    key = brand.strip().lower()
    return _BRAND_FAMILIES.get(key, key)


def _score_within_group(
    group: pd.DataFrame, weights: dict[str, float], scenario: str = "Kuliah/Kantor"
) -> pd.DataFrame:
    """Score devices relative to peers in the same category so laptops and phones do not skew each other."""
    scored = group.copy()
    score = pd.Series(0.0, index=scored.index)
    for col, weight in weights.items():
        if weight <= 0 or col not in scored.columns:
            continue
        series = pd.to_numeric(scored[col], errors="coerce").fillna(0.0)
        max_val = float(series.max())
        if max_val > 0:
            score = score + (series / max_val) * weight

    if scenario == "Gaming" and "gpu" in scored.columns:
        # Favor discrete GPUs (RTX/GTX/RX) over integrated GPUs on gaming laptops.
        is_discrete = scored["gpu"].astype(str).str.lower().str.contains(
            r"rtx|gtx|radeon rx", regex=True
        )
        score = score + is_discrete.astype(float) * 0.12

    scored["match_score"] = (score.clip(upper=1.0) * 100).round(1)
    return scored.sort_values(
        by=["match_score", "price_idr"], ascending=[False, True]
    )


def _pick_with_brand_diversity(
    candidates: pd.DataFrame,
    limit: int,
    used_families: set[str],
    allow_same_brand: bool,
) -> tuple[list[dict], set[str]]:
    """Select up to `limit` rows enforcing max 1 item per brand family unless relaxed."""
    picked: list[dict] = []
    seen_ids: set[str] = set()

    for _, row in candidates.iterrows():
        if len(picked) >= limit:
            break
        fam = _brand_family(str(row["brand"]))
        dev_id = str(row["device_id"])
        if not allow_same_brand and fam in used_families:
            continue
        picked.append(row.to_dict())
        seen_ids.add(dev_id)
        used_families.add(fam)

    # Relax brand cap only if budget pool has too few distinct brands to satisfy limit.
    if len(picked) < limit:
        for _, row in candidates.iterrows():
            if len(picked) >= limit:
                break
            dev_id = str(row["device_id"])
            if dev_id not in seen_ids:
                picked.append(row.to_dict())
                seen_ids.add(dev_id)

    return picked, used_families


def retrieve_diversified_devices(
    df: pd.DataFrame,
    max_budget: int,
    scenario: str,
    category: str = "Semua",
    top_k: int = 3,
    explicit_brands: list[str] | None = None,
) -> list[dict]:
    """Retrieve category-stratified and brand-diversified gadget recommendations."""
    if df.empty or max_budget <= 0 or top_k <= 0:
        return []

    filtered = df[df["price_idr"] <= max_budget].copy()
    explicit_brands = [b.lower() for b in (explicit_brands or [])]
    if explicit_brands:
        brand_mask = filtered["brand"].str.lower().isin(explicit_brands) | filtered[
            "model_name"
        ].str.lower().apply(lambda m: any(b in m for b in explicit_brands))
        if brand_mask.any():
            filtered = filtered[brand_mask].copy()

    if filtered.empty:
        return []

    weights = SCENARIO_WEIGHTS.get(scenario, SCENARIO_WEIGHTS["Kuliah/Kantor"])
    allow_same_brand = len(explicit_brands) == 1

    if category and category.lower() != "semua":
        cat_df = filtered[filtered["category"].str.lower() == category.strip().lower()]
        if cat_df.empty:
            return []
        scored = _score_within_group(cat_df, weights, scenario=scenario)
        picked, _ = _pick_with_brand_diversity(
            scored, limit=top_k, used_families=set(), allow_same_brand=allow_same_brand
        )
        return picked

    # Category == "Semua": stratify across Laptop & Smartphone to prevent category starvation.
    laptops = filtered[filtered["category"] == "Laptop"]
    phones = filtered[filtered["category"] == "Smartphone"]

    scored_laptops = (
        _score_within_group(laptops, weights, scenario=scenario)
        if not laptops.empty
        else pd.DataFrame()
    )
    scored_phones = (
        _score_within_group(phones, weights, scenario=scenario)
        if not phones.empty
        else pd.DataFrame()
    )

    if scored_laptops.empty and scored_phones.empty:
        return []
    if scored_laptops.empty:
        picked, _ = _pick_with_brand_diversity(
            scored_phones, top_k, set(), allow_same_brand
        )
        return picked
    if scored_phones.empty:
        picked, _ = _pick_with_brand_diversity(
            scored_laptops, top_k, set(), allow_same_brand
        )
        return picked

    # Target balanced mix (for top_k=3: 2 Laptops + 1 Smartphone, or 1 + 2 if fewer laptops fit).
    laptop_quota = max(1, (top_k + 1) // 2) if len(scored_laptops) >= 2 else 1
    phone_quota = max(1, top_k - laptop_quota)

    used_families: set[str] = set()
    picked_laptops, used_families = _pick_with_brand_diversity(
        scored_laptops, laptop_quota, used_families, allow_same_brand
    )
    picked_phones, used_families = _pick_with_brand_diversity(
        scored_phones, phone_quota, used_families, allow_same_brand
    )

    combined = picked_laptops + picked_phones
    if len(combined) < top_k:
        remaining_needed = top_k - len(combined)
        already_ids = {d["device_id"] for d in combined}
        rest = pd.concat([scored_laptops, scored_phones], ignore_index=True)
        rest = rest[~rest["device_id"].isin(already_ids)].sort_values(
            by=["match_score", "price_idr"], ascending=[False, True]
        )
        extra, _ = _pick_with_brand_diversity(
            rest, remaining_needed, used_families, allow_same_brand
        )
        combined.extend(extra)

    return combined[:top_k]


def _normalize_query(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", text.lower()).strip()


def _find_best_device(df: pd.DataFrame, query: str) -> tuple[dict | None, list[str]]:
    norm_q = _normalize_query(query)
    if not norm_q:
        return None, []

    tokens = [t for t in norm_q.split() if len(t) >= 2]
    full_names = (
        df["brand"].astype(str) + " " + df["model_name"].astype(str)
    ).tolist()

    exact_matches = []
    token_scores: list[tuple[float, int, str]] = []
    for idx, full_name in enumerate(full_names):
        norm_name = _normalize_query(full_name)
        if norm_q == norm_name or norm_q == _normalize_query(
            str(df.iloc[idx]["model_name"])
        ):
            exact_matches.append((10.0, idx, full_name))
            continue

        if norm_q in norm_name:
            exact_matches.append((5.0 - len(norm_name) * 0.001, idx, full_name))
            continue

        if tokens:
            hits = sum(1 for t in tokens if t in norm_name.split() or t in norm_name)
            ratio = hits / len(tokens)
            if hits > 0:
                token_scores.append((ratio, idx, full_name))

    if exact_matches:
        exact_matches.sort(key=lambda item: item[0], reverse=True)
        return df.iloc[exact_matches[0][1]].to_dict(), []

    if token_scores:
        token_scores.sort(key=lambda item: item[0], reverse=True)
        best_ratio, best_idx, _ = token_scores[0]
        if best_ratio >= 0.65:
            return df.iloc[best_idx].to_dict(), []
        return None, [name for _, _, name in token_scores[:3]]

    return None, full_names[:3]


def compare_devices(df: pd.DataFrame, device_a: str, device_b: str) -> dict:
    """Compare two catalog devices using case-insensitive substring and token matching."""
    if df.empty:
        return {
            "found": False,
            "missing": [device_a, device_b],
            "suggestions": {device_a: [], device_b: []},
        }

    row_a, sugg_a = _find_best_device(df, device_a)
    row_b, sugg_b = _find_best_device(df, device_b)

    missing = []
    suggestions: dict[str, list[str]] = {}
    if row_a is None:
        missing.append(device_a)
        suggestions[device_a] = sugg_a
    if row_b is None:
        missing.append(device_b)
        suggestions[device_b] = sugg_b

    if missing:
        return {"found": False, "missing": missing, "suggestions": suggestions}

    return {"found": True, "device_a": row_a, "device_b": row_b}
