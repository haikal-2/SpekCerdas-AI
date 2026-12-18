import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
GADGETS_CSV_PATH = DATA_PROCESSED_DIR / "gadgets_clean.csv"
USED_GADGETS_CSV_PATH = DATA_PROCESSED_DIR / "used_gadgets_clean.csv"
HARDWARE_PDF_PATH = PROJECT_ROOT / "data" / "docs" / "panduan_hardware.pdf"
PRICE_MODEL_PATH = PROJECT_ROOT / "models" / "used_price_model.joblib"
FAISS_DIR_PATH = PROJECT_ROOT / "vectorstore" / "faiss_hardware_db"

DEFAULT_LLM_MODEL = "models/gemini-3.5-flash-lite"
FALLBACK_LLM_MODEL = "models/gemini-3.1-flash-lite"
EMBEDDING_MODEL = "models/gemini-embedding-001"


def get_gemini_api_key() -> str:
    """Load GEMINI_API_KEY from environment or .env without requiring Streamlit."""
    for env_candidate in (PROJECT_ROOT / ".env", PROJECT_ROOT.parent / ".env"):
        if env_candidate.exists():
            load_dotenv(dotenv_path=env_candidate)
            break

    api_key = (
        os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("GOOGLE_API_KEY", "").strip()
    )

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY tidak ditemukan di variabel lingkungan maupun file .env."
        )

    os.environ["GOOGLE_API_KEY"] = api_key
    os.environ["GEMINI_API_KEY"] = api_key
    return api_key
