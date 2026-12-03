import re
from typing import List, Dict, Any, Optional, Tuple
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document

from src import config
from src.utils import MockEmbeddings, logger, retry_with_backoff

def _tokenize(text: str) -> List[str]:
    """Simple alphanumeric tokenizer for BM25 lexical scoring."""
    return re.findall(r"[a-z0-9]+", text.lower())

class DocumentRetriever:
    def __init__(self):
        if config.IS_MOCK_EMBEDDINGS:
            self.embeddings = MockEmbeddings(
                model=config.EMBEDDING_MODEL,
                google_api_key=config.GEMINI_API_KEY
            )
        else:
            self.embeddings = GoogleGenerativeAIEmbeddings(
                model=config.EMBEDDING_MODEL,
                google_api_key=config.GEMINI_API_KEY
            )
        self.vectordb = Chroma(
            collection_name=config.COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=config.CHROMA_PERSIST_DIR
        )
        self._bm25 = None
        self._bm25_docs: List[Tuple[str, Document]] = []
        self._bm25_count: int = -1
        self._flashrank_ranker = None

    def get_collection_size(self) -> int:
        """Returns the total number of items in the vector collection."""
        try:
            return self.vectordb._collection.count()
        except Exception:
            return 0

    def get_available_sources(self) -> List[str]:
        """Returns a sorted list of unique `source` filenames currently indexed."""
        try:
            data = self.vectordb._collection.get(include=["metadatas"])
            metas = data.get("metadatas") or []
            sources = {m.get("source") for m in metas if m and m.get("source")}
            return sorted(sources)
        except Exception:
            return []

    def refresh_index(self) -> None:
        """Forces rebuild of the in-memory BM25 index on the next retrieval."""
        self._bm25 = None
        self._bm25_docs = []
        self._bm25_count = -1

    def _ensure_bm25_index(self) -> None:
        """Builds or refreshes the BM25 index from ChromaDB if collection count changed."""
        count = self.get_collection_size()
        if self._bm25 is not None and self._bm25_count == count:
            return

        if count == 0:
            self._bm25 = None
            self._bm25_docs = []
            self._bm25_count = 0
            return

        try:
            from rank_bm25 import BM25Okapi
            data = self.vectordb._collection.get(include=["metadatas", "documents"])
            docs_raw = data.get("documents") or []
            metas_raw = data.get("metadatas") or []
            ids_raw = data.get("ids") or [str(i) for i in range(len(docs_raw))]

            self._bm25_docs = []
            tokenized_corpus = []
            for cid, doc_text, meta in zip(ids_raw, docs_raw, metas_raw):
                if doc_text is None:
                    continue
                self._bm25_docs.append((cid, Document(page_content=doc_text, metadata=meta or {})))
                tokenized_corpus.append(_tokenize(doc_text))

            if tokenized_corpus:
                self._bm25 = BM25Okapi(tokenized_corpus)
            else:
                self._bm25 = None
            self._bm25_count = count
        except Exception as e:
            logger.warning(f"Failed to build BM25 index ({e}). Falling back to vector/keyword search.")
            self._bm25 = None
            self._bm25_count = -1

    def _bm25_search(
        self,
        query: str,
        k: int,
        source_filter: Optional[List[str]] = None
    ) -> List[Tuple[str, Document, float]]:
        """Returns top-k (doc_key, Document, bm25_score) from BM25 index, optionally filtered by source."""
        self._ensure_bm25_index()
        if not self._bm25 or not self._bm25_docs:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        allowed_sources = set(source_filter) if source_filter else None
        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(
            (
                (cid, doc, float(score))
                for (cid, doc), score in zip(self._bm25_docs, scores)
                if score > 0 and (allowed_sources is None or doc.metadata.get("source") in allowed_sources)
            ),
            key=lambda x: x[2],
            reverse=True
        )
        return ranked[:k]

    def _rerank_chunks(self, query: str, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Reranks chunks using FlashRank cross-encoder if available, falling back to lexical/section coverage."""
        if not chunks:
            return chunks

        try:
            from flashrank import Ranker, RerankRequest
            if self._flashrank_ranker is None:
                self._flashrank_ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")
            passages = [
                {"id": idx, "text": c["page_content"]}
                for idx, c in enumerate(chunks)
            ]
            reranked = self._flashrank_ranker.rerank(RerankRequest(query=query, passages=passages))
            ordered = []
            for item in reranked:
                ch = dict(chunks[item["id"]])
                ch["rerank_score"] = float(item["score"])
                ordered.append(ch)
            return ordered
        except Exception as e:
            logger.debug(f"FlashRank reranker unavailable ({e}); using lexical/section coverage reranker.")

        query_terms = set(_tokenize(query))
        if not query_terms:
            return chunks

        def rerank_score(chunk: Dict[str, Any]) -> float:
            content_terms = set(_tokenize(chunk["page_content"]))
            section_terms = set(_tokenize(chunk["metadata"].get("section", "")))
            coverage = len(query_terms & content_terms) / len(query_terms)
            section_boost = 0.15 * (len(query_terms & section_terms) / len(query_terms))
            return chunk["similarity"] + 0.25 * coverage + section_boost

        return sorted(chunks, key=rerank_score, reverse=True)

    @retry_with_backoff(max_retries=3)
    def retrieve(
        self, 
        query: str, 
        top_k: Optional[int] = None, 
        similarity_threshold: Optional[float] = None,
        use_hybrid: Optional[bool] = None,
        source_filter: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieves matching chunks using Hybrid Search (Vector + BM25 fused via RRF)
        or pure Vector Search, applies metadata & similarity filtering, and optionally reranks.
        """
        top_k = config.TOP_K if top_k is None else top_k
        similarity_threshold = config.SIMILARITY_THRESHOLD if similarity_threshold is None else similarity_threshold
        use_hybrid = config.ENABLE_HYBRID_SEARCH if use_hybrid is None else use_hybrid

        count = self.get_collection_size()
        if count == 0:
            logger.warning("Retrieval attempted on empty database/collection.")
            return []

        logger.info(f"Retrieving top {top_k} documents (hybrid={use_hybrid}, filter={source_filter}) for query: '{query}'")
        candidate_k = min(count, max(top_k * 3, 10))
        chroma_filter = {"source": {"$in": source_filter}} if source_filter else None

        # 1. Vector search (or keyword fallback in mock embeddings mode)
        vector_results: List[Tuple[Document, float]] = []
        if config.IS_MOCK_EMBEDDINGS:
            logger.info("Mock embeddings active. Using keyword ranking fallback for vector channel.")
            vector_results = self._keyword_rank_fallback(query, candidate_k, count, source_filter=source_filter)
        else:
            try:
                vector_results = self.vectordb.similarity_search_with_score(
                    query,
                    k=candidate_k,
                    filter=chroma_filter
                )
            except Exception as e:
                logger.warning(f"Vector search failed ({e}). Falling back to keyword search ranking.")
                vector_results = self._keyword_rank_fallback(query, candidate_k, count, source_filter=source_filter)

        if not use_hybrid:
            retrieved_chunks = []
            for doc, distance in vector_results[:top_k]:
                similarity = 1.0 / (1.0 + distance)
                if similarity >= similarity_threshold:
                    retrieved_chunks.append({
                        "page_content": doc.page_content,
                        "metadata": doc.metadata,
                        "similarity": similarity,
                        "vector_score": similarity,
                        "bm25_score": 0.0,
                        "rrf_score": similarity,
                    })
            if config.ENABLE_RERANKING and retrieved_chunks:
                retrieved_chunks = self._rerank_chunks(query, retrieved_chunks)
            return retrieved_chunks

        # 2. BM25 lexical search + Reciprocal Rank Fusion (RRF)
        bm25_results = self._bm25_search(query, k=candidate_k, source_filter=source_filter)
        rrf_k = config.HYBRID_RRF_K

        def _doc_key(doc: Document) -> str:
            return f"{doc.metadata.get('source', '')}::{doc.metadata.get('chunk_index', '')}::{doc.page_content[:80]}"

        fused: Dict[str, Dict[str, Any]] = {}

        for rank, (doc, distance) in enumerate(vector_results, start=1):
            sim = 1.0 / (1.0 + distance)
            key = _doc_key(doc)
            entry = fused.setdefault(key, {
                "doc": doc,
                "vector_score": 0.0,
                "bm25_score": 0.0,
                "rrf_score": 0.0,
            })
            entry["vector_score"] = max(entry["vector_score"], sim)
            entry["rrf_score"] += 1.0 / (rrf_k + rank)

        for rank, (_cid, doc, bm25_score) in enumerate(bm25_results, start=1):
            key = _doc_key(doc)
            entry = fused.setdefault(key, {
                "doc": doc,
                "vector_score": 0.0,
                "bm25_score": 0.0,
                "rrf_score": 0.0,
            })
            entry["bm25_score"] = max(entry["bm25_score"], bm25_score)
            entry["rrf_score"] += 1.0 / (rrf_k + rank)

        ranked_entries = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)

        retrieved_chunks = []
        for entry in ranked_entries:
            vec_sim = entry["vector_score"]
            bm25_sc = entry["bm25_score"]
            effective_sim = vec_sim if vec_sim > 0 else min(1.0, 0.5 + 0.05 * bm25_sc)

            if effective_sim >= similarity_threshold:
                retrieved_chunks.append({
                    "page_content": entry["doc"].page_content,
                    "metadata": entry["doc"].metadata,
                    "similarity": effective_sim,
                    "vector_score": vec_sim,
                    "bm25_score": bm25_sc,
                    "rrf_score": entry["rrf_score"],
                })
            if len(retrieved_chunks) >= top_k:
                break

        if config.ENABLE_RERANKING and retrieved_chunks:
            retrieved_chunks = self._rerank_chunks(query, retrieved_chunks)

        return retrieved_chunks

    def _keyword_rank_fallback(
        self,
        query: str,
        top_k: int,
        count: int,
        source_filter: Optional[List[str]] = None
    ) -> List[tuple]:
        """Lexical keyword ranking fallback when vector similarity search fails or key is missing."""
        try:
            where = {"source": {"$in": source_filter}} if source_filter else None
            data = self.vectordb._collection.get(where=where, include=["metadatas", "documents"])
            all_results = []
            for doc, meta in zip(data["documents"], data["metadatas"]):
                all_results.append((Document(page_content=doc, metadata=meta or {}), 0.0))
        except Exception as direct_e:
            logger.error(f"Direct collection fetch failed: {direct_e}")
            return []

        query_words = set(w.lower() for w in query.split() if len(w) > 2)
        scored_results = []
        
        for doc, _distance in all_results:
            content_lower = doc.page_content.lower()
            score = sum(1 for word in query_words if word in content_lower)
            if "nimbushome" in query.lower() and "nimbushome" in content_lower:
                score += 5
            
            mock_distance = max(0.0, 1.0 - (score / (len(query_words) + 1)))
            scored_results.append((doc, mock_distance, score))
        
        scored_results.sort(key=lambda x: x[2], reverse=True)
        return [(doc, dist) for doc, dist, _score in scored_results[:top_k]]


