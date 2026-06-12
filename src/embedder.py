"""
Embedding module with four-tier backend strategy.

Primary:   fastembed (ONNX) — lightweight, no PyTorch, semantic
Secondary: sentence-transformers (PyTorch) — same model, fallback
Upgrade:   API-based (OpenAI / DashScope compatible) — higher quality, needs key
Fallback:  HashingVectorizer — zero-dependency, always works, non-semantic

All backends are loaded lazily — no heavy imports until embed_texts() is called.
"""
import os
import numpy as np

EMBED_BACKEND = os.environ.get("EMBEDDING_BACKEND", "local")  # "local" | "api" | "hash"
EMBED_API_KEY = os.environ.get("EMBEDDING_API_KEY", os.environ.get("LLM_API_KEY", ""))
EMBED_BASE_URL = os.environ.get(
    "EMBEDDING_BASE_URL",
    os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1"),  # reuse LLM base URL by default
)
EMBED_MODEL = os.environ.get("EMBEDDING_MODEL", "text-embedding-v2")  # DashScope default

# Shared model config
_LOCAL_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # fastembed format
LOCAL_MODEL_DIM = 384

# API model default dimension
API_MODEL_DIM = int(os.environ.get("EMBEDDING_DIM", "1536"))

# --- Lazy singletons ---
_local_model = None      # fastembed or sentence-transformers
_local_backend = None    # "fastembed" | "sentence_transformers" | None
_hash_vectorizer = None
_api_client = None


# ---------------------------------------------------------------------------
# Backend: fastembed (ONNX, preferred — no PyTorch)
# ---------------------------------------------------------------------------

def _get_fastembed_model():
    """Try to load via fastembed (ONNX runtime, no PyTorch)."""
    global _local_model, _local_backend
    if _local_model is not None:
        return _local_model
    try:
        from fastembed import TextEmbedding
        _local_model = TextEmbedding(model_name=_LOCAL_MODEL_NAME)
        _local_backend = "fastembed"
        return _local_model
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Backend: sentence-transformers (PyTorch, fallback)
# ---------------------------------------------------------------------------

def _get_sentence_transformers_model():
    """Fallback: sentence-transformers (PyTorch)."""
    global _local_model, _local_backend
    if _local_model is not None:
        return _local_model
    try:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer
        _local_model = SentenceTransformer(
            "all-MiniLM-L6-v2", local_files_only=True,
        )
        _local_backend = "sentence_transformers"
        return _local_model
    except ImportError:
        return None


def _embed_local(texts: list[str]) -> list[list[float]]:
    """Embed texts using the best available local backend."""
    global _local_model, _local_backend

    # Try sentence-transformers first (PyTorch — already cached, works offline)
    model = _get_sentence_transformers_model()
    if model is not None:
        return _embed_sentence_transformers(model, texts)

    # Then try fastembed (ONNX — lighter but needs separate model download)
    model = _get_fastembed_model()
    if model is not None:
        return _embed_fastembed(model, texts)

    raise RuntimeError("No local embedding backend available")


def _embed_fastembed(model, texts: list[str]) -> list[list[float]]:
    """fastembed returns a generator of numpy arrays."""
    embeddings = list(model.embed(texts))
    # Normalize to unit length for cosine similarity
    result = []
    for emb in embeddings:
        emb = np.array(emb, dtype=np.float32)
        norm = np.linalg.norm(emb) + 1e-10
        result.append((emb / norm).tolist())
    return result


def _embed_sentence_transformers(model, texts: list[str]) -> list[list[float]]:
    """sentence-transformers encode with normalization."""
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return embeddings.tolist()


# ---------------------------------------------------------------------------
# Backend: API (OpenAI / DashScope compatible)
# ---------------------------------------------------------------------------

def _get_api_client():
    global _api_client
    if _api_client is None:
        from openai import OpenAI
        _api_client = OpenAI(api_key=EMBED_API_KEY, base_url=EMBED_BASE_URL)
    return _api_client


def _embed_api(texts: list[str]) -> list[list[float]]:
    client = _get_api_client()
    all_emb = []
    for i in range(0, len(texts), 100):
        batch = texts[i:i + 100]
        resp = client.embeddings.create(model=EMBED_MODEL, input=batch)
        all_emb.extend([d.embedding for d in resp.data])
    return all_emb


# ---------------------------------------------------------------------------
# Backend: HashingVectorizer (fallback)
# ---------------------------------------------------------------------------

def _get_hasher(dim: int):
    global _hash_vectorizer
    if _hash_vectorizer is None:
        from sklearn.feature_extraction.text import HashingVectorizer
        _hash_vectorizer = HashingVectorizer(
            n_features=dim, alternate_sign=False,
            norm="l2", ngram_range=(1, 2),
        )
    return _hash_vectorizer


def _embed_hash(texts: list[str], dim: int) -> list[list[float]]:
    hasher = _get_hasher(dim)
    matrix = hasher.transform(texts).toarray()
    return matrix.tolist()


# ---------------------------------------------------------------------------
# Dimension helpers
# ---------------------------------------------------------------------------

def get_embedding_dim() -> int:
    """Return the embedding dimension for the active backend."""
    if EMBED_BACKEND.lower() == "api":
        return API_MODEL_DIM
    return LOCAL_MODEL_DIM


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def embed_texts(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """Generate embeddings for a list of texts.

    Strategy (in priority order):
    1. local (fastembed ONNX) — semantic, no PyTorch, no API key
    2. local (sentence-transformers) — semantic, PyTorch fallback
    3. api  — remote API, needs key
    4. hash — HashingVectorizer, non-semantic, always available
    """
    if not texts:
        return []

    backend = EMBED_BACKEND.lower()

    if backend == "local":
        try:
            return _embed_local(texts)
        except Exception as e:
            print(f"Local embedding failed: {e}. Trying API...")
            if EMBED_API_KEY:
                try:
                    return _embed_api(texts)
                except Exception as e2:
                    print(f"API embedding also failed: {e2}. Falling back to hash.")
            return _embed_hash(texts, LOCAL_MODEL_DIM)

    if backend == "api" and EMBED_API_KEY:
        try:
            return _embed_api(texts)
        except Exception as e:
            print(f"API embedding failed: {e}. Falling back to hash.")
            return _embed_hash(texts, API_MODEL_DIM)

    # Default fallback
    return _embed_hash(texts, LOCAL_MODEL_DIM)


def embed_single(text: str) -> list[float]:
    """Generate embedding for a single text string."""
    return embed_texts([text])[0]


def get_backend_info() -> dict:
    """Return info about the active embedding backend."""
    backend = EMBED_BACKEND.lower()
    if backend == "api" and EMBED_API_KEY:
        return {"backend": "api", "model": EMBED_MODEL, "dimension": API_MODEL_DIM}
    if backend == "local":
        return {"backend": "local", "model": _LOCAL_MODEL_NAME,
                "dimension": LOCAL_MODEL_DIM}
    return {"backend": "hash", "model": "HashingVectorizer",
            "dimension": LOCAL_MODEL_DIM}
