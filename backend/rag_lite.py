from functools import lru_cache
import json
from typing import Any

from langchain_google_genai import GoogleGenerativeAIEmbeddings
import numpy as np

from core.config import EMBEDDING_MODEL, PROJECT_ROOT, get_gemini_api_key

GLOSSARY_VECTORS_PATH = PROJECT_ROOT / "data" / "processed" / "glossary_vectors.json"


@lru_cache(maxsize=1)
def _load_glossary_vectors() -> tuple[list[dict[str, Any]], np.ndarray]:
    if not GLOSSARY_VECTORS_PATH.exists():
        raise FileNotFoundError(
            f"Vektor glosarium tidak ditemukan: {GLOSSARY_VECTORS_PATH}"
        )
    payload = json.loads(GLOSSARY_VECTORS_PATH.read_text(encoding="utf-8"))
    chunks = payload.get("chunks", [])
    if not chunks:
        return [], np.empty((0, 0), dtype=np.float32)
    matrix = np.asarray([c["embedding"] for c in chunks], dtype=np.float32)
    meta = [
        {"content": c["content"], "source": c["source"], "page": int(c["page"])}
        for c in chunks
    ]
    return meta, matrix


def is_rag_ready() -> bool:
    return GLOSSARY_VECTORS_PATH.exists()


@lru_cache(maxsize=1)
def _get_embeddings_client() -> GoogleGenerativeAIEmbeddings:
    get_gemini_api_key()
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)


def search_hardware_glossary_lite(
    query: str, k: int = 4
) -> list[dict[str, str | int]]:
    cleaned = query.strip()
    if not cleaned:
        return []

    meta, matrix = _load_glossary_vectors()
    if not meta or matrix.size == 0:
        return []

    q_vec = np.asarray(
        _get_embeddings_client().embed_query(cleaned), dtype=np.float32
    )
    # Match FAISS IndexFlatL2 squared Euclidean distance ranking.
    dists = np.sum((matrix - q_vec) ** 2, axis=1)
    top_indices = np.argsort(dists)[: max(1, min(k, len(meta)))]
    return [dict(meta[int(idx)]) for idx in top_indices]
