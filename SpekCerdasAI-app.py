"""
SpekCerdas AI - Streamlit Chatbot
Cara jalankan : streamlit run SpekCerdasAI-app.py
"""
from pathlib import Path
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from core.config import (
    FAISS_DIR_PATH,
    GADGETS_CSV_PATH,
    HARDWARE_PDF_PATH,
    PRICE_MODEL_PATH,
    USED_GADGETS_CSV_PATH,
)
from core.llm_service import run_super_app_turn
from core.state import ChatTurnResult
from ui.components import (
    render_comparison_card,
    render_followup_chips,
    render_recommendation_cards,
    render_source_badges,
    render_valuation_card,
)
from ui.layout import (
    get_default_filter_state,
    init_app_state,
    render_corner_bar,
    render_welcome_screen,
)
from ui.theme import inject_super_app_theme

BRAND_ICON_PATH = str(Path(__file__).resolve().parent / "ui" / "spark.svg")


def _verify_runtime_assets() -> list[str]:
    """Check that processed datasets, trained ML model, PDF, and FAISS index exist."""
    required = [
        ("Katalog spesifikasi bersih", GADGETS_CSV_PATH),
        ("Dataset harga bekas bersih", USED_GADGETS_CSV_PATH),
        ("Dokumen glosarium PDF", HARDWARE_PDF_PATH),
        ("Model regresi harga bekas", PRICE_MODEL_PATH),
        ("Indeks vektor FAISS", FAISS_DIR_PATH / "index.faiss"),
    ]
    return [f"{label} ({path.name})" for label, path in required if not path.exists()]


def _render_ai_payload(
    payload: ChatTurnResult, is_latest: bool, turn_idx: int
) -> str | None:
    """Render concise narrative prose, rich cards, source badges, and follow-up chips."""
    if payload.narrative:
        st.markdown(payload.narrative)
    if payload.recommendations:
        render_recommendation_cards(payload.recommendations)
    if payload.comparison:
        render_comparison_card(payload.comparison)
    if payload.valuation:
        render_valuation_card(payload.valuation)
    if payload.data_sources:
        render_source_badges(payload.data_sources)
    if is_latest and payload.follow_ups:
        return render_followup_chips(payload.follow_ups, turn_key=str(turn_idx))
    return None


def main() -> None:
    st.set_page_config(
        page_title="SpekCerdas AI",
        page_icon=BRAND_ICON_PATH,
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    inject_super_app_theme()
    init_app_state()

    render_corner_bar()
    filter_state = get_default_filter_state()

    missing_assets = _verify_runtime_assets()
    if missing_assets:
        st.error(
            "Aset data/model belum lengkap: "
            + ", ".join(missing_assets)
            + ". Jalankan ulang notebook di folder notebooks/ terlebih dahulu."
        )
        return

    hero_slot = st.empty()
    pending_prompt: str | None = st.session_state.pop("pending_prompt", None)
    chat_prompt = st.chat_input(
        "Tanyakan rekomendasi laptop/HP, perbandingan spek, atau harga bekas..."
    )
    active_prompt = pending_prompt or chat_prompt

    # Hide welcome screen cleanly once the first prompt is submitted.
    if not st.session_state["messages"] and not active_prompt:
        with hero_slot.container():
            chosen = render_welcome_screen()
            if chosen:
                st.session_state["pending_prompt"] = chosen
                st.rerun()
        return

    hero_slot.empty()

    messages: list[dict] = st.session_state["messages"]
    clicked_followup: str | None = None

    for idx, entry in enumerate(messages):
        if entry["role"] == "user":
            with st.chat_message("user"):
                st.markdown(entry["text"])
        else:
            is_latest = idx == len(messages) - 1 and not active_prompt
            with st.chat_message("assistant", avatar=BRAND_ICON_PATH):
                fu = _render_ai_payload(
                    entry["payload"], is_latest=is_latest, turn_idx=idx
                )
                if fu:
                    clicked_followup = fu

    if clicked_followup:
        st.session_state["pending_prompt"] = clicked_followup
        st.rerun()

    if not active_prompt:
        return

    with st.chat_message("user"):
        st.markdown(active_prompt)

    lc_history = []
    for entry in messages:
        if entry["role"] == "user":
            lc_history.append(HumanMessage(content=entry["text"]))
        else:
            lc_history.append(AIMessage(content=entry["payload"].narrative))

    with st.chat_message("assistant", avatar=BRAND_ICON_PATH):
        with st.spinner("Menganalisis spesifikasi & data..."):
            try:
                result = run_super_app_turn(
                    user_input=active_prompt,
                    chat_history=lc_history,
                    filter_state=filter_state,
                )
            except ValueError as err:
                st.error(
                    f"Konfigurasi API Key belum lengkap: {err} "
                    "Pastikan GEMINI_API_KEY tersedia di .env atau Streamlit Secrets."
                )
                return
            except Exception as err:
                st.error(
                    f"Terjadi kendala saat memproses permintaan: {err}. "
                    "Silakan coba ulang beberapa saat lagi."
                )
                return

        _render_ai_payload(result, is_latest=True, turn_idx=len(messages) + 1)

    st.session_state["messages"].append({"role": "user", "text": active_prompt})
    st.session_state["messages"].append({"role": "assistant", "payload": result})
    st.rerun()


if __name__ == "__main__":
    main()
