"""
Hybrid retriever combining BM25 (keyword) and vector (semantic) search.

Loads all documents from the active store (ChromaDB or file-based),
builds BM25 index in memory, and fuses scores with vector search.
"""
import re
import numpy as np
from rank_bm25 import BM25Okapi

from .config import BM25_WEIGHT, VECTOR_WEIGHT, TOP_K_RETRIEVAL, TOP_K_FINAL
from .vector_store import vector_search, get_all_documents


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokenizer for BM25."""
    text = text.lower()
    tokens = re.findall(r"[a-z0-9]+", text)
    return tokens


class HybridRetriever:
    """
    Hybrid search that fuses BM25 and vector scores.
    Loads all documents from the active store on initialization.
    """

    def __init__(self):
        self.documents: list[dict] = []
        self.bm25: BM25Okapi | None = None
        self.doc_texts: list[str] = []
        self._loaded = False

    def _load_documents(self):
        """Load all documents from the active store to build BM25 index."""
        if self._loaded:
            return

        ids, texts, metadatas = get_all_documents()

        if not texts:
            print("Warning: Vector store is empty. Run indexing first.")
            self._loaded = True
            return

        print(f"Loading {len(texts)} documents for BM25 index...")

        self.documents = []
        self.doc_texts = []

        for i in range(len(texts)):
            meta = metadatas[i] if i < len(metadatas) else {}
            chunk = {
                "id": ids[i] if i < len(ids) else f"doc_{i}",
                "content": texts[i],
                "metadata": meta,
                "chunk_type": meta.get("chunk_type", "text"),  # propagate for filtering
            }
            self.documents.append(chunk)
            self.doc_texts.append(texts[i])

        # Build BM25 index
        tokenized = [_tokenize(t) for t in self.doc_texts]
        self.bm25 = BM25Okapi(tokenized)
        self._loaded = True
        print(f"BM25 index built with {len(self.doc_texts)} documents.")

    def search(self, query: str, top_k: int = TOP_K_RETRIEVAL) -> list[dict]:
        """Hybrid search: fuses BM25 and vector results."""
        self._load_documents()

        if not self.documents:
            return []

        # --- BM25 search ---
        tokenized_query = _tokenize(query)
        bm25_scores = self.bm25.get_scores(tokenized_query)

        bm25_max = float(np.max(bm25_scores)) if len(bm25_scores) > 0 else 1.0
        bm25_norm = bm25_scores / bm25_max if bm25_max > 0 else bm25_scores

        # --- Vector search ---
        vec_results = vector_search(query, top_k=top_k)
        vec_scores = {}
        for vr in vec_results:
            vec_scores[vr["id"]] = vr["score"]

        # --- Fuse scores ---
        combined = []
        for i, doc in enumerate(self.documents):
            doc_id = doc["id"]
            bm25_score = float(bm25_norm[i])
            vec_score = vec_scores.get(doc_id, 0.0)

            # 为什么向量权重(0.7) > BM25权重(0.3)？财报中同一概念可能有多种表述：
            # "毛利率下降" ≈ "gross margin declined" ≈ "margin compression" 
            # 向量能捕获这些语义近义词，BM25只能匹配精确词。BM25兜底数字/年份命中。
            combined_score = BM25_WEIGHT * bm25_score + VECTOR_WEIGHT * vec_score

            if bm25_score > vec_score:
                source = "bm25"
            elif vec_score > bm25_score:
                source = "vector"
            else:
                source = "both"

            combined.append({
                **doc,
                "score": combined_score,
                "bm25_score": bm25_score,
                "vec_score": vec_score,
                "source": source,
            })

        combined.sort(key=lambda x: x["score"], reverse=True)
        return combined[:top_k]

    def search_with_metadata_filter(
        self, query: str, filing_type: str | None = None,
        year: int | None = None, top_k: int = TOP_K_RETRIEVAL,
    ) -> list[dict]:
        """Hybrid search with optional metadata filters."""
        results = self.search(query, top_k=top_k * 3)

        filtered = []
        for r in results:
            meta = r.get("metadata", {})

            if filing_type:
                ft = meta.get("filing_type", "")
                if isinstance(ft, str) and ft != filing_type:
                    continue

            if year is not None:
                y = meta.get("year", 0)
                if isinstance(y, str):
                    try:
                        y = int(y)
                    except ValueError:
                        y = 0
                if y != year:
                    continue

            filtered.append(r)
            if len(filtered) >= top_k:
                break

        return filtered


_retriever: HybridRetriever | None = None


def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever()
    return _retriever


def hybrid_search(query: str, top_k: int = TOP_K_RETRIEVAL,
                  filing_type: str | None = None,
                  year: int | None = None) -> list[dict]:
    """Convenience function for hybrid search."""
    retriever = get_retriever()
    return retriever.search_with_metadata_filter(
        query, filing_type=filing_type, year=year, top_k=top_k,
    )
