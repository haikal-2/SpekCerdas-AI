from html import escape
import streamlit as st

from core.formatter import format_idr
from core.state import (
    ComparisonPayload,
    RecommendationCard,
    UsedPriceValuation,
)

_SOURCE_LABELS = {
    "Model Regresi ML": "🤖 Model Regresi ML",
    "RAG Glosarium PDF": "📄 RAG Glosarium PDF",
}


def render_source_badges(sources: list[str]) -> None:
    """Render compact badges for ML and RAG sources (excluding CSV Spesifikasi badge)."""
    visible = [src for src in sources if src in _SOURCE_LABELS]
    if not visible:
        return
    pills = "".join(
        f'<span class="sc-source-tag">{escape(_SOURCE_LABELS[src])}</span>'
        for src in visible
    )
    st.markdown(f'<div class="sc-source-row">{pills}</div>', unsafe_allow_html=True)


def render_recommendation_cards(cards: list[RecommendationCard]) -> None:
    """Render responsive dark glass product cards with zero-indent HTML to prevent Markdown code-block leaks."""
    if not cards:
        return

    card_html_parts: list[str] = ['<div class="sc-card-grid">']
    for c in cards:
        badge_cat = escape(c.category)
        name = escape(c.name)
        price = escape(c.price_display)
        cpu = escape(c.cpu_display)
        ram_sto = escape(c.ram_storage_display)
        wt_scr = escape(c.weight_screen_display)
        why = escape(c.why_it_fits)
        tradeoff = escape(c.tradeoff)
        score = f"{c.match_score:.0f}%"

        card_html_parts.append(
            f'<div class="sc-card">'
            f'<div class="sc-card-top"><span class="sc-badge">{badge_cat} · {c.release_year}</span>'
            f'<span class="sc-score">Skor {score}</span></div>'
            f'<div class="sc-name">{name}</div>'
            f'<div class="sc-price">{price}</div>'
            f'<div class="sc-pills">'
            f'<span class="sc-pill">{cpu}</span>'
            f'<span class="sc-pill">{ram_sto}</span>'
            f'<span class="sc-pill">{wt_scr}</span>'
            f'</div>'
            f'<div class="sc-note"><strong>Cocok:</strong> {why}</div>'
            f'<div class="sc-tradeoff"><strong>Catatan:</strong> {tradeoff}</div>'
            f'</div>'
        )
    card_html_parts.append("</div>")
    st.markdown("".join(card_html_parts), unsafe_allow_html=True)


def render_comparison_card(comparison: ComparisonPayload) -> None:
    """Render structured head-to-head comparison table using single-line HTML."""
    a = comparison.device_a
    b = comparison.device_b
    rows = [
        ("Harga", a.get("price_display", "-"), b.get("price_display", "-")),
        ("Kategori / Tahun", f"{a.get('category', '-')} ({a.get('release_year', '-')})", f"{b.get('category', '-')} ({b.get('release_year', '-')})"),
        ("Prosesor / SoC", a.get("cpu", "-"), b.get("cpu", "-")),
        ("GPU", a.get("gpu", "-"), b.get("gpu", "-")),
        ("RAM / Storage", a.get("ram_storage_display", "-"), b.get("ram_storage_display", "-")),
        ("Layar", a.get("screen_display", "-"), b.get("screen_display", "-")),
        ("Baterai", a.get("battery_display", "-"), b.get("battery_display", "-")),
        ("Bobot", a.get("weight_display", "-"), b.get("weight_display", "-")),
        ("TDP", a.get("tdp_display", "-"), b.get("tdp_display", "-")),
    ]

    html_parts = [
        '<div class="sc-compare-wrap"><table class="sc-compare-table"><thead><tr>',
        f"<th>Spesifikasi</th><th>{escape(str(a.get('name', 'Perangkat A')))}</th><th>{escape(str(b.get('name', 'Perangkat B')))}</th>",
        "</tr></thead><tbody>",
    ]
    for label, val_a, val_b in rows:
        html_parts.append(
            f"<tr><td>{escape(label)}</td><td>{escape(str(val_a))}</td><td>{escape(str(val_b))}</td></tr>"
        )
    html_parts.append("</tbody></table></div>")
    st.markdown("".join(html_parts), unsafe_allow_html=True)


def render_valuation_card(val: UsedPriceValuation) -> None:
    """Render visual ML price-range bar, deal verdict badge, and inspection tips."""
    verdict_cls = {
        "Wajar": "sc-verdict-ok",
        "Murah": "sc-verdict-low",
        "Kemahalan": "sc-verdict-high",
        "Estimasi Pasar": "sc-verdict-est",
    }.get(val.verdict, "sc-verdict-est")

    span_min = val.low_price_idr * 0.85
    span_max = val.high_price_idr * 1.15
    target = val.offered_price_idr if val.offered_price_idr is not None else val.predicted_price_idr
    pct = 50.0
    if span_max > span_min:
        pct = max(4.0, min(96.0, ((target - span_min) / (span_max - span_min)) * 100.0))

    title = escape(f"{val.brand} {val.category} {val.release_year} ({val.ram_gb}GB / {val.storage_gb}GB)")
    meta = escape(f"Kondisi {val.condition} · Battery {val.battery_health}% · Usia {val.device_age} thn")
    verdict_text = escape(val.verdict_detail)

    offered_html = ""
    if val.offered_price_idr is not None and val.diff_pct is not None:
        offered_html = (
            f'<div style="font-size:0.85rem;color:#F1F5F9;margin-top:0.35rem;">'
            f'Tawaran Penjual: <strong>{escape(format_idr(val.offered_price_idr))}</strong> '
            f'({val.diff_pct:+.1f}% dari nilai wajar)</div>'
        )

    tips_html = "".join(f"<li>{escape(t)}</li>" for t in val.tips)

    html = (
        f'<div class="sc-val-card">'
        f'<div class="sc-val-head">'
        f'<div><div style="font-weight:600;color:#F1F5F9;font-size:0.96rem;">{title}</div>'
        f'<div style="font-size:0.79rem;color:#94A3B8;">{meta}</div></div>'
        f'<span class="sc-verdict {verdict_cls}">{verdict_text}</span>'
        f"</div>"
        f'<div style="font-size:1.12rem;font-weight:700;color:#38BDF8;">Estimasi Wajar: {escape(format_idr(val.predicted_price_idr))}</div>'
        f"{offered_html}"
        f'<div class="sc-range-bar"><div class="sc-range-pin" style="left:{pct:.1f}%;"></div></div>'
        f'<div class="sc-range-labels">'
        f"<span>Bawah: {escape(format_idr(val.low_price_idr))}</span>"
        f"<span>Tengah: {escape(format_idr(val.predicted_price_idr))}</span>"
        f"<span>Atas: {escape(format_idr(val.high_price_idr))}</span>"
        f"</div>"
        f'<ul class="sc-tips">{tips_html}</ul>'
        f"</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def render_followup_chips(follow_ups: list[str], turn_key: str) -> str | None:
    """Render clickable contextual follow-up prompt pills directly below the latest AI turn."""
    if not follow_ups:
        return None
    chosen: str | None = None
    with st.container(key="followup_chips", horizontal=True, wrap=True, gap="small"):
        for idx, text in enumerate(follow_ups[:3]):
            if st.button(text, key=f"fu_{turn_key}_{idx}"):
                chosen = text
    return chosen
