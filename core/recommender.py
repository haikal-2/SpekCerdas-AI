"""Compatibility facade delegating to core.retriever."""
import pandas as pd

from core.retriever import (
    SCENARIO_WEIGHTS,
    compare_devices,
    load_gadgets_df,
    retrieve_diversified_devices,
)


def recommend_devices(
    df: pd.DataFrame,
    max_budget: int,
    scenario: str,
    category: str = "Semua",
    top_k: int = 3,
) -> pd.DataFrame:
    rows = retrieve_diversified_devices(
        df=df,
        max_budget=max_budget,
        scenario=scenario,
        category=category,
        top_k=top_k,
    )
    return pd.DataFrame(rows)


__all__ = [
    "SCENARIO_WEIGHTS",
    "compare_devices",
    "load_gadgets_df",
    "recommend_devices",
]
