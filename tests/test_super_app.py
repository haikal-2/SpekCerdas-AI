import math
from pathlib import Path

from core.formatter import clean_text, format_device_record, format_idr, humanize_weight
from core.llm_service import _parse_structured_reply, run_super_app_turn
from core.ml_engine import evaluate_used_price
from core.rag_engine import search_hardware_glossary
from core.retriever import compare_devices, load_gadgets_df, retrieve_diversified_devices
from core.router import route_intent
from core.state import FilterState, IntentType


def test_formatter_humanizes_weights_and_nan():
    assert humanize_weight(0.179) == "179 gram"
    assert humanize_weight(0.232) == "232 gram"
    assert humanize_weight(1.40) == "1.4 kg"
    assert humanize_weight(1.46) == "1.46 kg"
    assert format_idr(8999000) == "Rp 8.999.000"
    assert clean_text(float("nan")) == "-"

    fmt = format_device_record(
        {
            "device_id": "SMP-010",
            "category": "Smartphone",
            "brand": "POCO",
            "model_name": "F6",
            "cpu": "Snapdragon 8s Gen 3",
            "gpu": "Adreno 735",
            "ram_gb": 12,
            "storage_gb": 512,
            "display_type": "AMOLED",
            "screen_inch": 6.67,
            "battery_mah_or_wh": 5000,
            "weight_kg": 0.179,
            "tdp_watt": 9,
            "price_idr": 5499000,
            "release_year": 2024,
            "cpu_tier": 4,
            "gpu_tier": 3,
            "match_score": 88.5,
        }
    )
    assert fmt["weight_display"] == "179 gram"
    assert fmt["battery_display"] == "5000 mAh"
    assert fmt["price_display"] == "Rp 5.499.000"


def test_retriever_stratifies_categories_and_caps_brand_families():
    df = load_gadgets_df()
    rows = retrieve_diversified_devices(
        df=df,
        max_budget=10_000_000,
        scenario="Kuliah/Kantor",
        category="Semua",
        top_k=3,
    )
    assert len(rows) == 3
    categories = {r["category"] for r in rows}
    assert "Laptop" in categories and "Smartphone" in categories
    assert all(r["price_idr"] <= 10_000_000 for r in rows)

    # Xiaomi, POCO, and Redmi share the same family and must appear at most once.
    xiaomi_family_count = sum(
        1 for r in rows if r["brand"].lower() in {"xiaomi", "poco", "redmi"}
    )
    assert xiaomi_family_count <= 1


def test_router_handles_casual_overrides_and_glossary_vs_compare():
    fs = FilterState(mode="Auto", budget=10_000_000, scenario="Kuliah/Kantor", category="Semua")
    assert route_intent("p", fs).intent == IntentType.CASUAL_CHAT
    assert route_intent("makasih ya", fs).intent == IntentType.CASUAL_CHAT
    assert route_intent("resep nasi goreng enak", fs).intent == IntentType.CASUAL_CHAT

    hp_3jt = route_intent("cariin HP 3 jutaan buat kuliah", fs)
    assert hp_3jt.intent == IntentType.RECOMMENDATION
    assert hp_3jt.effective_category == "Smartphone"
    assert hp_3jt.effective_budget < 4_500_000
    assert "hp" not in hp_3jt.explicit_brands

    hp_samsung = route_intent("hp samsung 5 jutaan", fs)
    assert hp_samsung.effective_category == "Smartphone"
    assert hp_samsung.explicit_brands == ["samsung"]

    assert route_intent("apa itu TDP dan IPS vs OLED", fs).intent == IntentType.GLOSSARY
    assert route_intent("Apa bedanya RAM DDR4 sama DDR5?", fs).intent == IntentType.GLOSSARY
    assert route_intent("Vivobook 14 OLED vs MacBook Air M2", fs).intent == IntentType.COMPARISON
    assert (
        route_intent(
            "Bandingkan ASUS Vivobook 14 OLED vs MacBook Air M2 dan jelaskan arti TDP serta beda IPS vs OLED",
            fs,
        ).intent
        == IntentType.COMPARISON
    )


def test_gaming_retriever_prioritizes_discrete_gpu_laptops():
    df = load_gadgets_df()
    rows = retrieve_diversified_devices(
        df=df,
        max_budget=15_000_000,
        scenario="Gaming",
        category="Laptop",
        top_k=3,
    )
    assert len(rows) == 3
    assert "rtx" in rows[0]["gpu"].lower()


def test_ml_engine_valuation_range_and_verdicts():
    low_offer = evaluate_used_price("Apple", "Laptop", 2023, 8, 256, "Mulus", 92, 6_000_000)
    fair_offer = evaluate_used_price(
        "Apple", "Laptop", 2023, 8, 256, "Mulus", 92, low_offer.predicted_price_idr
    )
    high_offer = evaluate_used_price("Apple", "Laptop", 2023, 8, 256, "Mulus", 92, 16_000_000)
    no_offer = evaluate_used_price("Apple", "Laptop", 2023, 8, 256, "Mulus", 92, None)

    assert low_offer.low_price_idr < low_offer.predicted_price_idr < low_offer.high_price_idr
    assert low_offer.verdict == "Murah"
    assert fair_offer.verdict == "Wajar"
    assert high_offer.verdict == "Kemahalan"
    assert no_offer.verdict == "Estimasi Pasar"
    assert len(fair_offer.tips) == 2


def test_compare_and_rag_glossary():
    df = load_gadgets_df()
    cmp_res = compare_devices(df, "Vivobook 14 OLED", "MacBook Air M2")
    assert cmp_res["found"] is True

    hits = search_hardware_glossary("perbedaan IPS dan OLED", k=2)
    assert len(hits) >= 1
    assert any("OLED" in h["content"] for h in hits)


def test_structured_parser_graceful_fallback():
    assert _parse_structured_reply("plain markdown answer") is None
    assert _parse_structured_reply("{bad json") is None
    ok = _parse_structured_reply('```json\n{"narrative": "Halo", "follow_ups": ["A"]}\n```')
    assert ok is not None and ok["narrative"] == "Halo"


def test_streamlit_apptest_no_raw_html_or_exceptions():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "SpekCerdasAI-app.py"
    at = AppTest.from_file(str(app_path), default_timeout=25)
    at.run()
    assert not at.exception
    # Only + Chat Baru + 3 prompt cards should render (Filter & Cek Bekas removed).
    assert len(at.button) == 4
    assert at.button(key="nav_reset").label == "+ Chat Baru"
    for md in at.markdown:
        txt = md.value.lstrip()
        if txt.startswith("<div") or txt.startswith("<table"):
            assert not any(
                line.startswith("    ") for line in md.value.splitlines()
            ), f"Indented HTML could leak as Markdown code block: {md.value[:120]}"

    # Clicking + Chat Baru runs cleanly without errors.
    at.button(key="nav_reset").click()
    at.run()
    assert not at.exception


def test_live_llm_four_pillars():
    fs = FilterState(mode="Auto", budget=10_000_000, scenario="Kuliah/Kantor", category="Semua")
    casual = run_super_app_turn("p", [], fs)
    assert casual.intent == IntentType.CASUAL_CHAT
    assert "filter" not in casual.narrative.lower()
    assert len(casual.narrative.splitlines()) <= 3

    rec = run_super_app_turn("rekomendasi gadget buat kuliah", [], fs)
    assert rec.intent == IntentType.RECOMMENDATION
    assert len(rec.recommendations) == 3
    cats = {c.category for c in rec.recommendations}
    assert "Laptop" in cats and "Smartphone" in cats
    assert "CSV Spesifikasi" in rec.data_sources
    assert not any("0.1" in c.weight_screen_display for c in rec.recommendations)

    cmp_turn = run_super_app_turn("Bandingkan ASUS Vivobook 14 OLED M1405YA vs MacBook Air 13 M2", [], fs)
    assert cmp_turn.intent == IntentType.COMPARISON
    assert cmp_turn.comparison is not None
    assert "CSV Spesifikasi" in cmp_turn.data_sources

    rag_turn = run_super_app_turn("Jelaskan arti TDP dan perbedaan layar IPS vs OLED", [], fs)
    assert rag_turn.intent == IntentType.GLOSSARY
    assert "RAG Glosarium PDF" in rag_turn.data_sources
