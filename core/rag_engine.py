from functools import lru_cache
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from core.config import EMBEDDING_MODEL, FAISS_DIR_PATH, get_gemini_api_key


@lru_cache(maxsize=1)
def _load_faiss_store(faiss_dir_str: str):
    get_gemini_api_key()
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    # Only load the trusted local FAISS directory built by 03_build_faiss_index.ipynb.
    return FAISS.load_local(
        faiss_dir_str,
        embeddings,
        allow_dangerous_deserialization=True,
    )


def get_vectorstore():
    """Return cached FAISS hardware glossary store, using Streamlit resource cache when active."""
    if not (FAISS_DIR_PATH / "index.faiss").exists():
        raise FileNotFoundError(
            f"Index FAISS tidak ditemukan di: {FAISS_DIR_PATH}"
        )

    try:
        import streamlit as st

        if getattr(st, "runtime", None) and st.runtime.exists():

            @st.cache_resource(show_spinner=False)
            def _st_cached_store(path_str: str):
                return _load_faiss_store(path_str)

            return _st_cached_store(str(FAISS_DIR_PATH))
    except Exception:
        pass

    return _load_faiss_store(str(FAISS_DIR_PATH))


def search_hardware_glossary(query: str, k: int = 4) -> list[dict[str, str | int]]:
    """Retrieve relevant chunks from panduan_hardware.pdf via FAISS similarity search."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return []

    store = get_vectorstore()
    docs = store.similarity_search(cleaned_query, k=k)
    results: list[dict[str, str | int]] = []
    for doc in docs:
        results.append(
            {
                "content": doc.page_content.strip(),
                "source": str(doc.metadata.get("source", "panduan_hardware.pdf")),
                "page": int(doc.metadata.get("page", 0)),
            }
        )
    return results
