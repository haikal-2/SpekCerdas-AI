import csv
from datetime import datetime
from functools import lru_cache
import re
from statistics import median
from typing import Any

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

_INT_FIELDS = {
    "ram_gb",
    "storage_gb",
    "tdp_watt",
    "price_idr",
    "release_year",
    "cpu_tier",
    "gpu_tier",
}
_FLOAT_FIELDS = {
    "screen_inch",
    "battery_mah_or_wh",
    "weight_kg",
    "portability_score",
}


def _cast_row(raw: dict[str, str]) -> dict[str, Any]:
    row: dict[str, Any] = dict(raw)
    for k in _INT_FIELDS:
        try:
            row[k] = int(round(float(raw.get(k) or 0)))
        except ValueError:
            row[k] = 0
    for k in _FLOAT_FIELDS:
        try:
            row[k] = float(raw.get(k) or 0.0)
        except ValueError:
            row[k] = 0.0
    return row


@lru_cache(maxsize=1)
def _read_gadgets_cached(path_str: str) -> tuple[dict[str, Any], ...]:
    with open(path_str, mode="r", encoding="utf-8", newline="") as fh:
        return tuple(_cast_row(r) for r in csv.DictReader(fh))


def load_gadgets_rows() -> list[dict[str, Any]]:
    if not GADGETS_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Dataset katalog tidak ditemukan: {GADGETS_CSV_PATH}"
        )
    return [dict(r) for r in _read_gadgets_cached(str(GADGETS_CSV_PATH))]


def get_dataset_freshness() -> dict[str, str | int]:
    rows = load_gadgets_rows()
    mtime = datetime.fromtimestamp(GADGETS_CSV_PATH.stat().st_mtime)
    years = [int(r["release_year"]) for r in rows if r.get("release_year")]
    return {
        "total_devices": len(rows),
        "laptops": sum(1 for r in rows if r.get("category") == "Laptop"),
        "smartphones": sum(1 for r in rows if r.get("category") == "Smartphone"),
        "min_release_year": min(years) if years else 2022,
        "max_release_year": max(years) if years else 2025,
        "updated_label": mtime.strftime("%d %b %Y"),
    }


def _brand_family(brand: str) -> str:
    key = brand.strip().lower()
    return _BRAND_FAMILIES.get(key, key)


def _score_within_group(
    group: list[dict[str, Any]],
    weights: dict[str, float],
    scenario: str = "Kuliah/Kantor",
) -> list[dict[str, Any]]:
    if not group:
        return []

    max_vals: dict[str, float] = {}
    for col, weight in weights.items():
        if weight > 0:
            max_vals[col] = max((float(r.get(col) or 0.0) for r in group), default=0.0)

    scored: list[dict[str, Any]] = []
    for r in group:
        item = dict(r)
        s = 0.0
        for col, weight in weights.items():
            if weight <= 0:
                continue
            mv = max_vals.get(col, 0.0)
            if mv > 0:
                s += (float(item.get(col) or 0.0) / mv) * weight

        if scenario == "Gaming":
            gpu_l = str(item.get("gpu", "")).lower()
            if re.search(r"rtx|gtx|radeon rx", gpu_l):
                s += 0.12

        item["match_score"] = round(min(s, 1.0) * 100.0, 1)
        scored.append(item)

    scored.sort(key=lambda x: (-float(x["match_score"]), int(x["price_idr"])))
    return scored


def _pick_with_brand_diversity(
    candidates: list[dict[str, Any]],
    limit: int,
    used_families: set[str],
    allow_same_brand: bool,
) -> tuple[list[dict[str, Any]], set[str]]:
    picked: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for row in candidates:
        if len(picked) >= limit:
            break
        fam = _brand_family(str(row["brand"]))
        dev_id = str(row["device_id"])
        if not allow_same_brand and fam in used_families:
            continue
        picked.append(row)
        seen_ids.add(dev_id)
        used_families.add(fam)

    if len(picked) < limit:
        for row in candidates:
            if len(picked) >= limit:
                break
            dev_id = str(row["device_id"])
            if dev_id not in seen_ids:
                picked.append(row)
                seen_ids.add(dev_id)

    return picked, used_families


def retrieve_diversified_devices(
    rows: list[dict[str, Any]],
    max_budget: int,
    scenario: str,
    category: str = "Semua",
    top_k: int = 3,
    explicit_brands: list[str] | None = None,
) -> list[dict[str, Any]]:
    if not rows or max_budget <= 0 or top_k <= 0:
        return []

    filtered = [r for r in rows if int(r["price_idr"]) <= max_budget]
    explicit_l = [b.lower() for b in (explicit_brands or [])]
    if explicit_l:
        brand_matched = [
            r
            for r in filtered
            if str(r["brand"]).lower() in explicit_l
            or any(b in str(r["model_name"]).lower() for b in explicit_l)
        ]
        if brand_matched:
            filtered = brand_matched

    if not filtered:
        return []

    weights = SCENARIO_WEIGHTS.get(scenario, SCENARIO_WEIGHTS["Kuliah/Kantor"])
    allow_same_brand = len(explicit_l) == 1

    if category and category.lower() != "semua":
        cat_rows = [
            r for r in filtered if str(r["category"]).lower() == category.strip().lower()
        ]
        if not cat_rows:
            return []
        scored = _score_within_group(cat_rows, weights, scenario=scenario)
        picked, _ = _pick_with_brand_diversity(
            scored, limit=top_k, used_families=set(), allow_same_brand=allow_same_brand
        )
        return picked

    laptops = [r for r in filtered if r["category"] == "Laptop"]
    phones = [r for r in filtered if r["category"] == "Smartphone"]

    scored_laptops = _score_within_group(laptops, weights, scenario=scenario)
    scored_phones = _score_within_group(phones, weights, scenario=scenario)

    if not scored_laptops and not scored_phones:
        return []
    if not scored_laptops:
        picked, _ = _pick_with_brand_diversity(
            scored_phones, top_k, set(), allow_same_brand
        )
        return picked
    if not scored_phones:
        picked, _ = _pick_with_brand_diversity(
            scored_laptops, top_k, set(), allow_same_brand
        )
        return picked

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
        remaining = top_k - len(combined)
        already_ids = {d["device_id"] for d in combined}
        rest = [
            r for r in (scored_laptops + scored_phones) if r["device_id"] not in already_ids
        ]
        rest.sort(key=lambda x: (-float(x["match_score"]), int(x["price_idr"])))
        extra, _ = _pick_with_brand_diversity(
            rest, remaining, used_families, allow_same_brand
        )
        combined.extend(extra)

    return combined[:top_k]


def _normalize_query(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", text.lower()).strip()


def _find_best_device(
    rows: list[dict[str, Any]], query: str
) -> tuple[dict[str, Any] | None, list[str]]:
    norm_q = _normalize_query(query)
    if not norm_q:
        return None, []

    tokens = [t for t in norm_q.split() if len(t) >= 2]
    full_names = [f"{r['brand']} {r['model_name']}" for r in rows]

    exact_matches: list[tuple[float, int, str]] = []
    token_scores: list[tuple[float, int, str]] = []
    for idx, full_name in enumerate(full_names):
        norm_name = _normalize_query(full_name)
        norm_model = _normalize_query(str(rows[idx]["model_name"]))
        if norm_q == norm_name or norm_q == norm_model:
            exact_matches.append((10.0, idx, full_name))
            continue

        if norm_q in norm_name:
            exact_matches.append((5.0 - len(norm_name) * 0.001, idx, full_name))
            continue

        if tokens:
            name_parts = norm_name.split()
            hits = sum(1 for t in tokens if t in name_parts or t in norm_name)
            if hits > 0:
                token_scores.append((hits / len(tokens), idx, full_name))

    if exact_matches:
        exact_matches.sort(key=lambda item: item[0], reverse=True)
        return rows[exact_matches[0][1]], []

    if token_scores:
        token_scores.sort(key=lambda item: item[0], reverse=True)
        best_ratio, best_idx, _ = token_scores[0]
        if best_ratio >= 0.65:
            return rows[best_idx], []
        return None, [name for _, _, name in token_scores[:3]]

    return None, full_names[:3]


def compare_devices(rows: list[dict[str, Any]], device_a: str, device_b: str) -> dict[str, Any]:
    if not rows:
        return {
            "found": False,
            "missing": [device_a, device_b],
            "suggestions": {device_a: [], device_b: []},
        }

    row_a, sugg_a = _find_best_device(rows, device_a)
    row_b, sugg_b = _find_best_device(rows, device_b)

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


def median_cpu_tier(rows: list[dict[str, Any]]) -> int | None:
    tiers = [int(r["cpu_tier"]) for r in rows if r.get("cpu_tier")]
    if not tiers:
        return None
    return int(round(float(median(tiers))))
