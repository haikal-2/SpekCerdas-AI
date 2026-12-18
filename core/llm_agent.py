"""Compatibility facade delegating to core.llm_service."""
from core.llm_service import (
    TOOLS,
    extract_text,
    run_super_app_turn,
    tool_bandingkan_gadget,
    tool_estimasi_harga_bekas,
    tool_glosarium_hardware,
    tool_rekomendasi_gadget,
)
from core.state import FilterState


def run_agent_turn(
    user_input: str,
    chat_history: list,
    mode: str,
    budget: int,
    scenario: str,
    category: str,
    used_params: dict | None = None,
) -> str:
    res = run_super_app_turn(
        user_input=user_input,
        chat_history=chat_history,
        filter_state=FilterState(
            mode=mode,
            budget=budget,
            scenario=scenario,
            category=category,
        ),
    )
    return res.narrative


__all__ = [
    "TOOLS",
    "extract_text",
    "run_agent_turn",
    "tool_bandingkan_gadget",
    "tool_estimasi_harga_bekas",
    "tool_glosarium_hardware",
    "tool_rekomendasi_gadget",
]
