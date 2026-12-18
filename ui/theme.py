import streamlit as st


def inject_super_app_theme() -> None:
    """Inject clean borderless dark layout with corner title, equal-height 3-card row, and glowing chat input."""
    st.markdown(
        """<style>
@keyframes borderShimmer {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

.stApp {
    background:
        radial-gradient(ellipse 68% 50% at 50% 42%, rgba(14, 74, 102, 0.22) 0%, rgba(8, 22, 34, 0.14) 55%, transparent 82%),
        #060B11;
    color: #F1F5F9;
}

/* Remove sidebar, header bar, toolbar, and Deploy chrome completely */
[data-testid="stSidebar"],
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"],
header[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stAppDeployButton"],
footer,
#MainMenu {
    display: none !important;
}

/* Centered workspace with safe top spacing (prevents top clipping) and bottom input clearance */
[data-testid="stMainBlockContainer"] {
    max-width: 920px !important;
    margin: 0 auto !important;
    padding-top: 1.35rem !important;
    padding-bottom: 125px !important;
}

/* Minimal borderless top corner row (brand at far left, subtle action pills at far right) */
.st-key-corner_bar {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 0 0.5rem 0 !important;
    margin-bottom: 0.25rem !important;
}

.corner-brand {
    display: inline-flex;
    align-items: center;
    gap: 0.55rem;
    white-space: nowrap;
}

.corner-title {
    font-size: 0.96rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #F8FAFC;
    text-transform: uppercase;
    white-space: nowrap;
}

.st-key-corner_bar button {
    min-height: 34px !important;
    border-radius: 999px !important;
    background: rgba(12, 20, 31, 0.72) !important;
    border: 1px solid rgba(148, 163, 184, 0.16) !important;
    color: #CBD5E1 !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    padding: 0.22rem 0.78rem !important;
    white-space: nowrap !important;
    overflow: visible !important;
    text-overflow: unset !important;
    transition: border-color 0.2s ease, background 0.2s ease, color 0.2s ease;
}

.st-key-corner_bar button:hover {
    background: rgba(14, 165, 233, 0.14) !important;
    border-color: rgba(56, 189, 248, 0.45) !important;
    color: #FFFFFF !important;
}

[data-testid="stPopoverBody"] {
    background: rgba(10, 17, 28, 0.96) !important;
    backdrop-filter: blur(14px) !important;
    border: 1px solid rgba(56, 189, 248, 0.22) !important;
    border-radius: 14px !important;
}

/* Balanced centered Hero State */
.hero-wrap {
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center !important;
    padding: 1.15rem 0.5rem 1.25rem 0.5rem;
}

.hero-emblem {
    margin: 0 auto 0.9rem auto;
    display: flex;
    align-items: center;
    justify-content: center;
}

.hero-kicker {
    font-size: 1.12rem;
    font-weight: 400;
    color: #94A3B8;
    margin: 0 0 0.2rem 0 !important;
    text-align: center !important;
}

.hero-title {
    font-size: clamp(1.75rem, 3.6vw, 2.4rem);
    font-weight: 700;
    letter-spacing: -0.025em;
    line-height: 1.18;
    color: #F8FAFC;
    margin: 0 0 0.55rem 0 !important;
    text-align: center !important;
}

.hero-sub {
    font-size: 0.93rem;
    color: #94A3B8;
    max-width: 540px;
    line-height: 1.55;
    margin: 0 auto !important;
    text-align: center !important;
}

/* 3 equal-height horizontal cards — title forced on line 1, description on line 2 */
.st-key-prompt_cards {
    max-width: 820px;
    margin: 0.25rem auto 0.85rem auto;
}

.st-key-prompt_cards [data-testid="stHorizontalBlock"] {
    align-items: stretch !important;
}

.st-key-prompt_cards [data-testid="stColumn"] {
    display: flex !important;
}

.st-key-prompt_cards [data-testid="stColumn"] > div,
.st-key-prompt_cards [data-testid="stElementContainer"],
.st-key-prompt_cards div.stButton {
    width: 100% !important;
    height: 100% !important;
    display: flex !important;
}

.st-key-prompt_cards button {
    width: 100% !important;
    height: 100% !important;
    min-height: 112px !important;
    border-radius: 12px !important;
    background: #0C141F !important;
    border: 1px solid rgba(148, 163, 184, 0.15) !important;
    color: #CBD5E1 !important;
    justify-content: flex-start !important;
    align-items: flex-start !important;
    text-align: left !important;
    padding: 0.95rem 1.05rem !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: unset !important;
    transition: border-color 0.2s ease, background 0.2s ease, transform 0.16s ease;
}

.st-key-prompt_cards button > div,
.st-key-prompt_cards button [data-testid="stMarkdownContainer"] {
    display: block !important;
    width: 100% !important;
    text-align: left !important;
}

.st-key-prompt_cards button p {
    display: block !important;
    width: 100% !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: unset !important;
    text-align: left !important;
    line-height: 1.48 !important;
    margin: 0 !important;
    font-size: 0.83rem !important;
    color: #94A3B8 !important;
}

.st-key-prompt_cards button p + p {
    margin-top: 0.35rem !important;
}

.st-key-prompt_cards button p:first-child strong {
    display: block !important;
    color: #F8FAFC !important;
    font-size: 0.92rem !important;
    font-weight: 600 !important;
}

.st-key-prompt_cards button:hover {
    background: #111D2D !important;
    border-color: rgba(56, 189, 248, 0.48) !important;
    transform: translateY(-2px);
}

.hero-disclaimer {
    display: block;
    width: 100%;
    text-align: center !important;
    font-size: 0.77rem;
    color: #64748B;
    max-width: 560px;
    margin: 0.85rem auto 0 auto !important;
    line-height: 1.5;
}

/* Bottom fade mask & symmetrical cyan glowing chat input */
[data-testid="stBottom"] {
    background: linear-gradient(to top, #060B11 68%, transparent) !important;
    padding-top: 22px !important;
    padding-bottom: 14px !important;
}

[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"],
[data-testid="stChatInput"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

[data-testid="stChatInput"] > div {
    border-radius: 18px !important;
    border: 1.5px solid transparent !important;
    background:
        linear-gradient(#0C141F, #0C141F) padding-box,
        linear-gradient(115deg, #0EA5E9 0%, #38BDF8 35%, #6366F1 70%, #0EA5E9 100%) border-box !important;
    background-size: 100% 100%, 240% 240% !important;
    animation: borderShimmer 6s ease infinite;
    box-shadow: 0 0 18px rgba(14, 165, 233, 0.22) !important;
    transition: box-shadow 0.25s ease;
}

[data-testid="stChatInput"] > div:hover,
[data-testid="stChatInput"] > div:focus-within {
    box-shadow: 0 0 26px rgba(56, 189, 248, 0.40) !important;
}

[data-testid="stChatInput"] > div > div,
[data-testid="stChatInput"] [data-baseweb="textarea"],
[data-testid="stChatInput"] [data-baseweb="base-input"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

[data-testid="stChatInput"] textarea {
    color: #F1F5F9 !important;
    background: transparent !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #64748B !important;
}

/* Chat bubbles */
[data-testid="stChatMessage"] {
    background: transparent;
    border: none;
    padding: 0.45rem 0.15rem;
    font-variant-numeric: tabular-nums;
    line-height: 1.65;
    gap: 0.85rem;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    margin-left: auto !important;
    width: fit-content !important;
    max-width: min(74%, 560px) !important;
    background: #102033 !important;
    border: 1px solid rgba(56, 189, 248, 0.22) !important;
    border-radius: 18px 18px 4px 18px !important;
    padding: 0.65rem 1.05rem !important;
    margin-top: 0.4rem !important;
    margin-bottom: 0.9rem !important;
    gap: 0 !important;
}

[data-testid="stChatMessageAvatarUser"] {
    display: none !important;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
    flex: 0 1 auto !important;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p {
    margin-bottom: 0 !important;
    color: #F1F5F9 !important;
}

[data-testid="stChatMessageAvatarAssistant"],
[data-testid="stChatMessageAvatarCustom"] {
    background: transparent !important;
}

/* Source badges */
.sc-source-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin: 0.55rem 0 0.35rem 0;
}

.sc-source-tag {
    font-size: 0.73rem;
    font-weight: 500;
    color: #BAE6FD;
    background: rgba(14, 165, 233, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.26);
    border-radius: 999px;
    padding: 0.16rem 0.6rem;
}

/* Product Recommendation Cards */
.sc-card-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 0.75rem;
    margin: 0.75rem 0 0.8rem 0;
}

.sc-card {
    background: #0C141F;
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 12px;
    padding: 0.95rem 1rem;
    display: flex;
    flex-direction: column;
    gap: 0.48rem;
}

.sc-card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.4rem;
}

.sc-badge {
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.16rem 0.52rem;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.14);
    color: #38BDF8;
    border: 1px solid rgba(56, 189, 248, 0.26);
}

.sc-score {
    font-size: 0.73rem;
    color: #94A3B8;
}

.sc-name {
    font-size: 0.95rem;
    font-weight: 600;
    color: #F8FAFC;
    line-height: 1.32;
}

.sc-price {
    font-size: 1.02rem;
    font-weight: 700;
    color: #38BDF8;
    font-variant-numeric: tabular-nums;
}

.sc-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
}

.sc-pill {
    font-size: 0.74rem;
    color: #CBD5E1;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 6px;
    padding: 0.16rem 0.46rem;
}

.sc-note {
    font-size: 0.81rem;
    line-height: 1.48;
    color: #E2E8F0;
    border-top: 1px solid rgba(148, 163, 184, 0.12);
    padding-top: 0.45rem;
}

.sc-tradeoff {
    font-size: 0.78rem;
    line-height: 1.42;
    color: #94A3B8;
}

/* Comparison Table Card */
.sc-compare-wrap {
    background: #0C141F;
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 12px;
    overflow-x: auto;
    margin: 0.75rem 0 0.8rem 0;
}

.sc-compare-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.84rem;
}

.sc-compare-table th,
.sc-compare-table td {
    padding: 0.56rem 0.78rem;
    text-align: left;
    border-bottom: 1px solid rgba(148, 163, 184, 0.12);
}

.sc-compare-table th {
    color: #38BDF8;
    font-weight: 600;
    background: rgba(14, 165, 233, 0.06);
}

.sc-compare-table td:first-child {
    color: #94A3B8;
    width: 24%;
}

/* Used-Price ML Valuation Card */
.sc-val-card {
    background: #0C141F;
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 12px;
    padding: 1rem 1.1rem;
    margin: 0.75rem 0 0.8rem 0;
}

.sc-val-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.65rem;
}

.sc-verdict {
    font-size: 0.76rem;
    font-weight: 600;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
}

.sc-verdict-ok { background: rgba(34, 197, 94, 0.16); color: #4ADE80; border: 1px solid rgba(74, 222, 128, 0.35); }
.sc-verdict-low { background: rgba(245, 158, 11, 0.16); color: #FBBF24; border: 1px solid rgba(251, 191, 36, 0.35); }
.sc-verdict-high { background: rgba(239, 68, 68, 0.16); color: #F87171; border: 1px solid rgba(248, 113, 113, 0.35); }
.sc-verdict-est { background: rgba(56, 189, 248, 0.16); color: #38BDF8; border: 1px solid rgba(56, 189, 248, 0.35); }

.sc-range-bar {
    position: relative;
    height: 10px;
    border-radius: 999px;
    background: linear-gradient(90deg, rgba(251, 191, 36, 0.45) 0%, rgba(74, 222, 128, 0.72) 50%, rgba(248, 113, 113, 0.55) 100%);
    margin: 0.75rem 0 0.45rem 0;
}

.sc-range-pin {
    position: absolute;
    top: -4px;
    width: 16px;
    height: 16px;
    border-radius: 50%;
    background: #F8FAFC;
    border: 2px solid #060B11;
    transform: translateX(-50%);
    box-shadow: 0 0 8px rgba(255, 255, 255, 0.65);
}

.sc-range-labels {
    display: flex;
    justify-content: space-between;
    font-size: 0.79rem;
    color: #94A3B8;
    font-variant-numeric: tabular-nums;
}

.sc-tips {
    margin: 0.65rem 0 0 0;
    padding-left: 1.1rem;
    font-size: 0.82rem;
    color: #CBD5E1;
}

/* Follow-up Chips */
.st-key-followup_chips button {
    min-height: 36px !important;
    border-radius: 999px !important;
    background: #0C141F !important;
    border: 1px solid rgba(56, 189, 248, 0.24) !important;
    color: #CBD5E1 !important;
    font-size: 0.81rem !important;
    padding: 0.28rem 0.8rem !important;
    white-space: normal !important;
    height: auto !important;
}

.st-key-followup_chips button:hover {
    background: rgba(14, 165, 233, 0.16) !important;
    border-color: rgba(56, 189, 248, 0.55) !important;
    color: #FFFFFF !important;
}

button:focus-visible,
input:focus-visible,
textarea:focus-visible,
[role="slider"]:focus-visible {
    outline: 2px solid #38BDF8 !important;
    outline-offset: 2px !important;
}

@media (max-width: 768px) {
    .hero-wrap {
        padding: 0.85rem 0.25rem 0.9rem 0.25rem;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        max-width: 88% !important;
    }
}

@media (prefers-reduced-motion: reduce) {
    [data-testid="stChatInput"] > div {
        animation: none !important;
    }
    * {
        transition: none !important;
    }
}
</style>""",
        unsafe_allow_html=True,
    )
