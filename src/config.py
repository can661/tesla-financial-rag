"""
Central configuration for the Tesla Financial QA system.
"""
import os
from pathlib import Path

# Load .env file if present
try:
    from dotenv import load_dotenv
    _env_path = Path(__file__).resolve().parent.parent / ".env"
    if _env_path.exists():
        load_dotenv(_env_path)
except ImportError:
    pass

# --- Paths ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PDF_DIR = DATA_DIR / "pdfs"
PARSED_DIR = DATA_DIR / "parsed"
VECTOR_DB_DIR = DATA_DIR / "vectordb"

DATA_DIR.mkdir(parents=True, exist_ok=True)
PDF_DIR.mkdir(parents=True, exist_ok=True)
PARSED_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)

# --- SEC EDGAR ---
TESLA_CIK = "0001318605"
SEC_USER_AGENT = "Tesla Financial QA (contact@example.com)"  # SEC requires User-Agent

# Filing types we care about
FILING_TYPES = ["10-K", "10-Q"]

# Years to cover (2021-2025)
TARGET_YEARS = [2021, 2022, 2023, 2024, 2025]

# --- Embedding (delegates to src.embedder) ---
# Dimension and backend are managed by src/embedder — import from there.
# Config only keeps the model name for reference.
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # default local model

# Legacy compat — prefer embedder.get_embedding_dim() for new code.
def get_embedding_dim() -> int:
    from .embedder import get_embedding_dim as _d
    return _d()

# --- Chunking ---
CHUNK_SIZE = 1000  # target characters per text chunk
CHUNK_OVERLAP = 150  # overlap between adjacent chunks

# --- Retrieval ---
BM25_WEIGHT = 0.3  # weight for BM25 in hybrid search
VECTOR_WEIGHT = 0.7  # weight for vector similarity
TOP_K_RETRIEVAL = 20  # number of chunks to retrieve per query
TOP_K_FINAL = 8        # number of chunks to pass to LLM (was 5, increased for complex Q)

# --- LLM Generation ---
# Use OpenAI-compatible API. Set env vars: LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-3.5-turbo")
LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 2048  # More room for detailed financial analysis

# --- SEC Section patterns for 10-K and 10-Q ---
# These regex patterns help identify major sections in financial reports
SECTION_PATTERNS = [
    r"Item\s+\d+[A-Z]?[\.\s]+",  # Item 1., Item 1A., Item 2., etc.
    r"PART\s+(I|II|III|IV)",      # PART I, PART II, etc.
    r"Management(?:'s|\s)Discussion",
    r"Quantitative\s+and\s+Qualitative",
    r"Consolidated\s+(Balance|Statement)",
    r"Notes?\s+to\s+(the\s+)?Consolidated\s+Financial",
]
