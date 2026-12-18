import streamlit as st

from core.state import FilterState

_LOGO_SVG_SM = (
    '<svg width="24" height="24" viewBox="0 0 32 32" fill="none" aria-hidden="true">'
    '<rect x="6" y="6" width="20" height="20" rx="4" stroke="#38BDF8" stroke-width="1.5"/>'
    '<rect x="6" y="6" width="20" height="20" rx="4" transform="rotate(45 16 16)" stroke="#38BDF8" stroke-width="1.2" stroke-opacity="0.7"/>'
    '<rect x="11.5" y="11.5" width="9" height="9" rx="1.8" stroke="#38BDF8" stroke-width="1.5"/>'
    '<path d="M14 9V11.5M18 9V11.5M14 20.5V23M18 20.5V23M9 14H11.5M9 18H11.5M20.5 14H23M20.5 18H23" stroke="#38BDF8" stroke-width="1.3" stroke-linecap="round"/>'
    "</svg>"
)

_LOGO_SVG_HERO = (
    '<svg width="48" height="48" viewBox="0 0 32 32" fill="none" aria-hidden="true">'
    '<rect x="6" y="6" width="20" height="20" rx="4" stroke="#38BDF8" stroke-width="1.25"/>'
    '<rect x="6" y="6" width="20" height="20" rx="4" transform="rotate(45 16 16)" stroke="#38BDF8" stroke-width="1.1" stroke-opacity="0.65"/>'
    '<rect x="11.5" y="11.5" width="9" height="9" rx="1.8" stroke="#38BDF8" stroke-width="1.35"/>'
    '<path d="M14 9V11.5M18 9V11.5M14 20.5V23M18 20.5V23M9 14H11.5M9 18H11.5M20.5 14H23M20.5 18H23" stroke="#38BDF8" stroke-width="1.25" stroke-linecap="round"/>'
    "</svg>"
)


def init_app_state() -> None:
    """Initialize chat session state."""
    if "messages" not in st.session_state:
        st.session_state["messages"] = []


def get_default_filter_state() -> FilterState:
    """Return default Auto filter state; explicit user chat intents override budget/category automatically."""
    return FilterState(
        mode="Auto",
        budget=10_000_000,
        scenario="Kuliah/Kantor",
        category="Semua",
    )


def render_corner_bar() -> None:
    """Render minimal top header with brand on the far left and + Chat Baru on the far right."""
    brand_html = (
        f'<div class="corner-brand">{_LOGO_SVG_SM}'
        f'<span class="corner-title">SPEKCERDAS AI</span>'
        f"</div>"
    )

    with st.container(
        key="corner_bar",
        horizontal=True,
        wrap=False,
        vertical_alignment="center",
        horizontal_alignment="distribute",
    ):
        st.markdown(brand_html, unsafe_allow_html=True)

        if st.button("+ Chat Baru", key="nav_reset"):
            st.session_state["messages"] = []
            st.session_state.pop("pending_prompt", None)
            st.rerun()


def render_welcome_screen() -> str | None:
    """Render clean centered Hero State with 3 equal-height prompt cards."""
    hero_html = (
        f'<div class="hero-wrap">'
        f'<div class="hero-emblem">{_LOGO_SVG_HERO}</div>'
        f'<p class="hero-kicker">Halo,</p>'
        f'<h1 class="hero-title">Ada kebutuhan gadget apa hari ini?</h1>'
        f'<p class="hero-sub">Telusuri rekomendasi laptop &amp; smartphone, perbandingan spesifikasi, '
        f"estimasi harga bekas berbasis ML, dan glosarium hardware.</p>"
        f"</div>"
    )
    st.markdown(hero_html, unsafe_allow_html=True)

    cards = [
        (
            "qp_1",
            "**Rekomendasi Cerdas**\n\nLaptop tipis kuliah terbaik di bawah Rp 10 juta?",
            "Cari laptop tipis yang enak buat kuliah di bawah 10 juta",
        ),
        (
            "qp_2",
            "**Bandingkan Spesifikasi**\n\nBandingkan ASUS Vivobook 14 OLED vs MacBook Air M2?",
            "Bandingkan ASUS Vivobook 14 OLED M1405YA vs MacBook Air 13 M2 secara objektif",
        ),
        (
            "qp_3",
            "**Glosarium & Harga Bekas**\n\nJelaskan arti TDP, beda layar IPS vs OLED, atau cek harga bekas?",
            "Jelaskan arti TDP pada laptop dan perbedaan layar IPS vs OLED secara ringkas",
        ),
    ]

    chosen: str | None = None
    with st.container(key="prompt_cards"):
        cols = st.columns(3, gap="medium")
        for col, (key, label, prompt) in zip(cols, cards):
            with col:
                if st.button(label, key=key, use_container_width=True):
                    chosen = prompt

    disclaimer_html = (
        '<p class="hero-disclaimer">Rekomendasi dan estimasi harga bekas bersifat informatif berbasis '
        "dataset katalog dan model regresi ML sebagai rujukan awal sebelum membeli perangkat.</p>"
    )
    st.markdown(disclaimer_html, unsafe_allow_html=True)
    return chosen
