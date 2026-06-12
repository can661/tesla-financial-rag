"""
Vector store with dual backend support.

Primary: File-based storage (numpy + JSON) — always works, no compaction bugs.
Fallback: ChromaDB — better performance but may fail with large datasets.

The file-based store saves:
- vectors.npy: embeddings matrix (N x DIM)
- documents.json: flat list of document texts
- metadata.json: flat list of metadata dicts
- ids.json: flat list of chunk IDs
"""
import json
import os
import numpy as np
from pathlib import Path

from .config import VECTOR_DB_DIR, TOP_K_RETRIEVAL
from .embedder import embed_texts, embed_single

COLLECTION_NAME = "tesla_financial_chunks"
FILE_VECTOR_PATH = VECTOR_DB_DIR / "vectors.npy"
FILE_DOCS_PATH = VECTOR_DB_DIR / "documents.json"
FILE_META_PATH = VECTOR_DB_DIR / "metadata.json"
FILE_IDS_PATH = VECTOR_DB_DIR / "ids.json"

# 为什么禁用ChromaDB？其HNSW索引在Windows上向已有collection追加数据时，
# 概率性损坏索引导致搜索返回空结果。文件存储（numpy+JSON）零外部依赖，永不崩溃。
_USE_CHROMA = os.environ.get("USE_CHROMADB", "").lower() == "true"


def _check_chroma():
    return _USE_CHROMA


# ============ File-based vector storage ============

class FileVectorStore:
    """Simple file-based vector store. Works reliably without external DB."""

    def __init__(self):
        self.vectors: np.ndarray | None = None
        self.documents: list[str] = []
        self.metadatas: list[dict] = []
        self.ids: list[str] = []
        self._loaded = False
        self._vecs_norm: np.ndarray | None = None  # cached normalized vectors

    def _load(self):
        if self._loaded:
            return
        if FILE_VECTOR_PATH.exists():
            self.vectors = np.load(FILE_VECTOR_PATH)
            if FILE_DOCS_PATH.exists():
                self.documents = json.loads(FILE_DOCS_PATH.read_text(encoding="utf-8"))
            if FILE_META_PATH.exists():
                self.metadatas = json.loads(FILE_META_PATH.read_text(encoding="utf-8"))
            if FILE_IDS_PATH.exists():
                self.ids = json.loads(FILE_IDS_PATH.read_text(encoding="utf-8"))
        self._loaded = True

    def save(self):
        VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
        if self.vectors is not None:
            np.save(FILE_VECTOR_PATH, self.vectors)
        FILE_DOCS_PATH.write_text(json.dumps(self.documents, ensure_ascii=False), encoding="utf-8")
        FILE_META_PATH.write_text(json.dumps(self.metadatas, ensure_ascii=False), encoding="utf-8")
        FILE_IDS_PATH.write_text(json.dumps(self.ids, ensure_ascii=False), encoding="utf-8")

    def reset(self):
        self.vectors = None
        self.documents = []
        self.metadatas = []
        self.ids = []
        self._vecs_norm = None
        for p in [FILE_VECTOR_PATH, FILE_DOCS_PATH, FILE_META_PATH, FILE_IDS_PATH]:
            if p.exists():
                p.unlink()

    def add(self, ids: list[str], embeddings: list[list[float]],
            documents: list[str], metadatas: list[dict]):
        new_vecs = np.array(embeddings, dtype=np.float32)
        if self.vectors is None:
            self.vectors = new_vecs
        else:
            self.vectors = np.vstack([self.vectors, new_vecs])
        self.ids.extend(ids)
        self.documents.extend(documents)
        self.metadatas.extend(metadatas)
        self._vecs_norm = None  # invalidate cache

    def search(self, query_embedding: list[float], top_k: int = TOP_K_RETRIEVAL) -> list[dict]:
        """Cosine similarity search."""
        self._load()
        if self.vectors is None or len(self.vectors) == 0:
            return []

        query = np.array(query_embedding, dtype=np.float32)
        # 为什么点积=余弦相似度？两个向量都做了L2归一化（长度=1），
        # cos(θ) = A·B / (|A|×|B|) = A·B / (1×1) = A·B
        # 省去了除法运算，搜索更快
        query_norm = query / (np.linalg.norm(query) + 1e-10)

        # Cache normalized vectors to avoid recomputing on every search
        if self._vecs_norm is None:
            self._vecs_norm = self.vectors / (
                np.linalg.norm(self.vectors, axis=1, keepdims=True) + 1e-10
            )
        scores = np.dot(self._vecs_norm, query_norm)

        # Get top_k indices
        k = min(top_k, len(scores))
        top_indices = np.argsort(scores)[::-1][:k]

        results = []
        for idx in top_indices:
            score = float(scores[idx])
            results.append({
                "id": self.ids[idx] if idx < len(self.ids) else "",
                "content": self.documents[idx] if idx < len(self.documents) else "",
                "metadata": self.metadatas[idx] if idx < len(self.metadatas) else {},
                "score": max(0.0, min(1.0, score)),
                "source": "vector",
            })
        return results

    def count(self) -> int:
        self._load()
        return len(self.ids) if self.ids else (len(self.vectors) if self.vectors is not None else 0)

    def get_all(self) -> tuple[list[str], list[str], list[dict]]:
        """Return (ids, documents, metadatas) for all entries."""
        self._load()
        return self.ids, self.documents, self.metadatas


# Global file-based store instance
_file_store = FileVectorStore()


# ============ ChromaDB wrapper (optional) ============

def _get_chroma_collection(reset: bool = False):
    if not _check_chroma():
        return None
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    client = chromadb.PersistentClient(
        path=str(VECTOR_DB_DIR),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


# ============ Public API ============

def get_store():
    """Return the active store (prefer ChromaDB, fallback to file)."""
    if _check_chroma():
        col = _get_chroma_collection(reset=False)
        if col and col.count() > 0:
            return "chroma"
    _file_store._load()
    if _file_store.count() > 0:
        return "file"
    return "file"  # Default


def index_chunks(chunks: list[dict], reset: bool = True, batch_size: int = 200) -> int:
    """
    Embed and index all chunks into the file-based vector store.

    ChromaDB is tried first, falls back to file store on failure.
    """
    if not chunks:
        print("No chunks to index.")
        return 0

    texts = [c["content"] for c in chunks]
    ids = [c["id"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    # Clean metadata
    for m in metadatas:
        for k, v in list(m.items()):
            if v is None:
                m[k] = ""
            elif not isinstance(v, (int, float, str, bool)):
                m[k] = str(v)

    print(f"Indexing {len(chunks)} chunks...")

    # Generate embeddings
    embeddings = embed_texts(texts, batch_size=32)

    # Try ChromaDB first
    if _check_chroma():
        try:
            col = _get_chroma_collection(reset=reset)
            total = 0
            for i in range(0, len(ids), batch_size):
                bs = slice(i, i + batch_size)
                col.add(
                    ids=ids[bs], embeddings=embeddings[bs],
                    documents=texts[bs], metadatas=metadatas[bs],
                )
                total += len(ids[bs])
            print(f"Indexed {total} chunks into ChromaDB.")
            return total
        except Exception as e:
            print(f"ChromaDB indexing failed: {e}. Using file store instead.")

    # Fall back to file store
    if reset:
        _file_store.reset()
    _file_store.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
    _file_store.save()
    print(f"Indexed {len(ids)} chunks into file store.")
    return len(ids)


def vector_search(query: str, top_k: int = TOP_K_RETRIEVAL) -> list[dict]:
    """Search by vector similarity. Uses active store."""
    query_embedding = embed_single(query)

    # Try ChromaDB
    if _check_chroma():
        try:
            col = _get_chroma_collection(reset=False)
            if col and col.count() > 0:
                results = col.query(
                    query_embeddings=[query_embedding],
                    n_results=top_k,
                    include=["documents", "metadatas", "distances"],
                )
                formatted = []
                if results["ids"] and results["ids"][0]:
                    for i in range(len(results["ids"][0])):
                        formatted.append({
                            "id": results["ids"][0][i],
                            "content": results["documents"][0][i] if results["documents"] else "",
                            "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                            "score": 1.0 - results["distances"][0][i],
                            "source": "vector",
                        })
                return formatted
        except Exception as e:
            print(f"ChromaDB search failed: {e}")

    # Fall back to file store
    return _file_store.search(query_embedding, top_k=top_k)


def get_collection_stats() -> dict:
    """Return stats about the indexed collection."""
    stats = {"collection_name": COLLECTION_NAME, "total_chunks": 0, "backend": "none"}

    # Check ChromaDB
    if _check_chroma():
        try:
            col = _get_chroma_collection(reset=False)
            cnt = col.count()
            if cnt > 0:
                stats["total_chunks"] = cnt
                stats["backend"] = "chromadb"
                return stats
        except Exception:
            pass

    # Check file store
    cnt = _file_store.count()
    if cnt > 0:
        stats["total_chunks"] = cnt
        stats["backend"] = "file"

    return stats


def get_or_create_collection(reset: bool = False):
    """Compatibility wrapper. Returns collection-like object or FileVectorStore."""
    if _check_chroma() and not reset:
        try:
            col = _get_chroma_collection(reset=False)
            if col and col.count() > 0:
                return col
        except Exception:
            pass
    return _file_store


def get_all_documents() -> tuple[list[str], list[str], list[dict]]:
    """Return all (ids, documents, metadatas) from the active store."""
    if _check_chroma():
        try:
            col = _get_chroma_collection(reset=False)
            if col and col.count() > 0:
                data = col.get(include=["documents", "metadatas"])
                return data["ids"], data["documents"] or [], data["metadatas"] or []
        except Exception:
            pass
    return _file_store.get_all()
