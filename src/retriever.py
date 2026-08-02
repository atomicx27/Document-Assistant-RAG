from typing import List, Dict, Any
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from src import config
from src.utils import logger, retry_with_backoff

class DocumentRetriever:
    def __init__(self):
        if config.IS_MOCK_EMBEDDINGS:
            class MockEmbeddings:
                def __init__(self, model, google_api_key):
                    self.dim = 3072 if "gemini-embedding" in model else 768
                def embed_documents(self, texts):
                    return [[0.1] * self.dim for _ in texts]
                def embed_query(self, text):
                    return [0.1] * self.dim
            self.embeddings = MockEmbeddings(model=config.EMBEDDING_MODEL, google_api_key=config.GEMINI_API_KEY)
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
        
    def get_collection_size(self) -> int:
        """Returns the total number of items in the vector collection."""
        try:
            return self.vectordb._collection.count()
        except Exception:
            return 0

    @retry_with_backoff(max_retries=3)
    def retrieve(
        self, 
        query: str, 
        top_k: int = None, 
        similarity_threshold: float = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieves matching chunks from ChromaDB, converts distances to similarity scores,
        filters by threshold, and returns structured result.
        """
        top_k = top_k or config.TOP_K
        similarity_threshold = similarity_threshold or config.SIMILARITY_THRESHOLD
        
        # Check if the database has any items
        count = self.get_collection_size()
        if count == 0:
            logger.warning("Retrieval attempted on empty database/collection.")
            return []
            
        logger.info(f"Retrieving top {top_k} documents for query: '{query}'")
        
        results = []
        if config.IS_MOCK_EMBEDDINGS:
            logger.info("Mock embeddings active. Routing directly to keyword ranking fallback.")
            results = self._keyword_rank_fallback(query, top_k, count)
        else:
            try:
                results = self.vectordb.similarity_search_with_score(query, k=top_k)
            except Exception as e:
                logger.warning(f"Vector search failed ({e}). Falling back to keyword search ranking.")
                results = self._keyword_rank_fallback(query, top_k, count)
        
        retrieved_chunks = []
        for doc, distance in results:
            # Convert L2 distance to similarity score: similarity = 1 / (1 + distance)
            similarity = 1.0 / (1.0 + distance)
            
            logger.info(
                f"Retrieved chunk from: {doc.metadata.get('source')} "
                f"| Distance: {distance:.4f} | Similarity: {similarity:.4f}"
            )
            
            # Enforce similarity threshold
            if similarity >= similarity_threshold:
                retrieved_chunks.append({
                    "page_content": doc.page_content,
                    "metadata": doc.metadata,
                    "similarity": similarity
                })
            else:
                logger.info(
                    f"Ignored chunk from: {doc.metadata.get('source')} "
                    f"due to similarity score ({similarity:.4f}) being below threshold ({similarity_threshold})"
                )
                
        return retrieved_chunks

    def _keyword_rank_fallback(self, query: str, top_k: int, count: int) -> List[tuple]:
        """Lexical keyword ranking fallback when vector similarity search fails or key is missing."""
        try:
            # Try getting all results from Chroma
            all_results = self.vectordb.similarity_search_with_score(query, k=count)
        except Exception as e:
            logger.warning(f"Chroma similarity search query crashed inside fallback: {e}. Attempting direct DB read...")
            try:
                # Direct SQL/SQLite read using Chroma client to read plain metadata & content
                data = self.vectordb._collection.get(include=["metadatas", "documents"])
                from langchain_core.documents import Document
                all_results = []
                for doc, meta in zip(data["documents"], data["metadatas"]):
                    all_results.append((Document(page_content=doc, metadata=meta), 0.0))
            except Exception as direct_e:
                logger.error(f"Direct collection fetch failed: {direct_e}")
                return []

        query_words = set(w.lower() for w in query.split() if len(w) > 2)
        scored_results = []
        
        for doc, distance in all_results:
            content_lower = doc.page_content.lower()
            score = sum(1 for word in query_words if word in content_lower)
            # Boost special domain matches
            if "nimbushome" in query.lower() and "nimbushome" in content_lower:
                score += 5
            
            mock_distance = max(0.0, 1.0 - (score / (len(query_words) + 1)))
            scored_results.append((doc, mock_distance, score))
        
        # Sort by match score descending
        scored_results.sort(key=lambda x: x[2], reverse=True)
        return [(doc, dist) for doc, dist, score in scored_results[:top_k]]
