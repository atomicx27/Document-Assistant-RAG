import time
import hashlib
import logging
import functools
from typing import List, Dict, Any, Callable

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("RAG_Assistant")

def generate_chunk_id(content: str, source: str, chunk_index: int) -> str:
    """Generates a unique SHA256 hash based on content and source metadata."""
    hasher = hashlib.sha256()
    hasher.update(content.encode('utf-8'))
    hasher.update(source.encode('utf-8'))
    hasher.update(str(chunk_index).encode('utf-8'))
    return hasher.hexdigest()

def generate_content_hash(content: str) -> str:
    """Generates a SHA256 hash of normalized chunk content for exact deduplication."""
    return hashlib.sha256(content.strip().encode('utf-8')).hexdigest()

class MockEmbeddings:
    """Deterministic mock embeddings for offline testing and key-less execution."""
    def __init__(self, model: str = "models/gemini-embedding-001", google_api_key: str = "mock_key"):
        self.dim = 3072 if "gemini-embedding" in model else 768

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [[0.1] * self.dim for _ in texts]

    def embed_query(self, text: str) -> List[float]:
        return [0.1] * self.dim


def get_shingles(text: str, k: int = 5) -> set:
    """Helper to split text into k-character shingles for Jaccard similarity."""
    shingles = set()
    normalized = "".join(text.split()).lower()
    for i in range(len(normalized) - k + 1):
        shingles.add(normalized[i:i+k])
    return shingles

def compute_jaccard_similarity(set_a: set, set_b: set) -> float:
    """Computes Jaccard similarity between two sets."""
    if not set_a or not set_b:
        return 0.0
    return len(set_a.intersection(set_b)) / len(set_a.union(set_b))

def detect_near_duplicates(chunks: List[Dict[str, Any]], threshold: float = 0.95) -> List[Dict[str, Any]]:
    """
    Identifies and filters out chunks that have a Jaccard similarity higher than the threshold.
    Returns a deduplicated list of chunks.
    """
    if not chunks:
        return []
    
    unique_chunks = []
    chunk_shingles = []
    
    for chunk in chunks:
        shingles = get_shingles(chunk["page_content"])
        is_duplicate = False
        
        for existing_shingles in chunk_shingles:
            sim = compute_jaccard_similarity(shingles, existing_shingles)
            if sim >= threshold:
                is_duplicate = True
                logger.info(f"Skipping near-duplicate chunk from source: {chunk['metadata'].get('source', 'unknown')} (Similarity: {sim:.2f})")
                break
                
        if not is_duplicate:
            unique_chunks.append(chunk)
            chunk_shingles.append(shingles)
            
    return unique_chunks

def retry_with_backoff(max_retries: int = 6, initial_delay: float = 3.0, backoff_factor: float = 2.0):
    """
    Decorator for retrying a function with exponential backoff.
    Specially handles 429 rate limit exceptions.
    """
    def decorator(func: Callable):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            delay = initial_delay
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    error_msg = str(e).lower()
                    is_rate_limit = "429" in error_msg or "rate" in error_msg or "quota" in error_msg
                    
                    if is_rate_limit and attempt < max_retries - 1:
                        logger.warning(
                            f"Rate limit hit. Retrying in {delay:.2f}s... "
                            f"(Attempt {attempt + 1}/{max_retries})"
                        )
                        time.sleep(delay)
                        delay *= backoff_factor
                    else:
                        raise e
            return func(*args, **kwargs)
        return wrapper
    return decorator

def rate_limited_batch(items: List[Any], batch_size: int, delay: float = 1.0):
    """
    Generator that yields batches of items with a proactive delay between batches
    to prevent API rate limits.
    """
    for i in range(0, len(items), batch_size):
        if i > 0:
            logger.info(f"Proactive sleep of {delay}s between batches to avoid rate limit...")
            time.sleep(delay)
        yield items[i:i + batch_size]
