import os
import argparse
import concurrent.futures
from typing import List, Dict, Any, Tuple
from pathlib import Path

# LangChain imports
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Local imports
from src import config
from src.preprocessor import TextPreprocessor
from src.utils import (
    generate_chunk_id,
    detect_near_duplicates,
    retry_with_backoff,
    rate_limited_batch,
    logger
)

# Token counter helper using tiktoken with a safe word-split fallback
def get_token_length_function():
    try:
        import tiktoken
        encoding = tiktoken.get_encoding("cl100k_base")
        logger.info("Using tiktoken cl100k_base for token counting.")
        return lambda text: len(encoding.encode(text))
    except Exception as e:
        logger.warning(f"Could not load tiktoken ({e}). Falling back to simple word-based token estimation.")
        return lambda text: len(text.split())

token_len_func = get_token_length_function()

def load_single_file(file_path: Path) -> List[Dict[str, Any]]:
    """Loads a single document file, extracts text, and keeps track of metadata."""
    ext = file_path.suffix.lower()
    docs = []
    try:
        if ext == '.pdf':
            loader = PyPDFLoader(str(file_path))
            pages = loader.load()
            for idx, page in enumerate(pages):
                docs.append({
                    "page_content": page.page_content,
                    "metadata": {
                        "source": file_path.name,
                        "page": page.metadata.get("page", idx) + 1,
                        "file_type": ext,
                        "path": str(file_path)
                    }
                })
        elif ext in ['.txt', '.md']:
            loader = TextLoader(str(file_path), encoding='utf-8')
            loaded_docs = loader.load()
            for idx, doc in enumerate(loaded_docs):
                docs.append({
                    "page_content": doc.page_content,
                    "metadata": {
                        "source": file_path.name,
                        "page": 1,  # Text/Markdown files are typically single page
                        "file_type": ext,
                        "path": str(file_path)
                    }
                })
        else:
            logger.warning(f"Unsupported file type: {ext} for file: {file_path.name}")
    except Exception as e:
        logger.error(f"Failed to load file {file_path.name}: {e}")
        # Return empty rather than crashing, so other files still get processed
    return docs

def load_documents_parallel(directory_path: str, max_workers: int = 4) -> List[Dict[str, Any]]:
    """Loads all supported documents in parallel from the directory."""
    dir_path = Path(directory_path)
    if not dir_path.exists():
        logger.error(f"Directory path does not exist: {directory_path}")
        return []
        
    supported_extensions = {'.pdf', '.txt', '.md'}
    file_paths = [
        p for p in dir_path.glob('**/*')
        if p.is_file() and p.suffix.lower() in supported_extensions
    ]
    
    if not file_paths:
        logger.warning(f"No supported documents found in: {directory_path}")
        return []
        
    logger.info(f"Starting parallel loading of {len(file_paths)} files with {max_workers} workers...")
    
    all_docs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(load_single_file, path): path for path in file_paths}
        for future in concurrent.futures.as_completed(futures):
            file_path = futures[future]
            try:
                result = future.result()
                if result:
                    all_docs.extend(result)
                    logger.info(f"Successfully extracted {len(result)} pages/sections from {file_path.name}")
            except Exception as e:
                logger.error(f"Thread worker failed loading {file_path.name}: {e}")
                
    return all_docs

def ingest_pipeline(
    data_dir: str = None, 
    chunk_size: int = None, 
    chunk_overlap: int = None,
    progress_callback=None
) -> Tuple[int, int]:
    """
    Executes the 6-phase ingestion pipeline:
    Extract -> Normalize -> Chunk -> Dedup -> Embed -> Store.
    """
    data_dir = data_dir or config.DATA_DIR
    chunk_size = chunk_size or config.CHUNK_SIZE
    chunk_overlap = chunk_overlap or config.CHUNK_OVERLAP
    
    # Ensure data folder exists
    os.makedirs(data_dir, exist_ok=True)
    
    # Phase 1: Extract (Parallel loading)
    raw_docs = load_documents_parallel(data_dir, max_workers=config.MAX_WORKERS)
    if not raw_docs:
        logger.warning("No documents loaded. Ingestion pipeline aborted.")
        return 0, 0
        
    # Phase 2: Normalize Text
    logger.info("Phase 2: Normalizing extracted text...")
    preprocessor = TextPreprocessor()
    normalized_docs = []
    for doc in raw_docs:
        normalized_text = preprocessor.preprocess(doc["page_content"])
        if normalized_text:  # Skip empty content pages/files
            normalized_docs.append({
                "page_content": normalized_text,
                "metadata": doc["metadata"]
            })
            
    # Phase 3: Chunking
    logger.info("Phase 3: Chunking documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=token_len_func,
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunks = []
    for doc in normalized_docs:
        split_texts = text_splitter.split_text(doc["page_content"])
        total_chunks = len(split_texts)
        for idx, text in enumerate(split_texts):
            chunk_metadata = doc["metadata"].copy()
            chunk_metadata.update({
                "chunk_index": idx,
                "total_chunks": total_chunks
            })
            chunks.append({
                "page_content": text,
                "metadata": chunk_metadata
            })
            
    logger.info(f"Created {len(chunks)} text chunks.")
    
    # Phase 4: Deduplication
    logger.info("Phase 4: Deduplicating chunks...")
    # Exact deduplication: Content hash mapping
    exact_deduplicated_chunks = []
    seen_ids = set()
    for chunk in chunks:
        # Generate hash based on content and source file metadata to check unique chunks
        chunk_id = generate_chunk_id(
            chunk["page_content"], 
            chunk["metadata"]["source"], 
            chunk["metadata"]["chunk_index"]
        )
        if chunk_id not in seen_ids:
            chunk["id"] = chunk_id
            seen_ids.add(chunk_id)
            exact_deduplicated_chunks.append(chunk)
            
    dup_count = len(chunks) - len(exact_deduplicated_chunks)
    logger.info(f"Removed {dup_count} exact duplicates based on content hash.")
    
    # Near-duplicate detection (Optional, MinHash/Jaccard similarity check)
    final_chunks = exact_deduplicated_chunks
    if config.ENABLE_NEAR_DEDUP:
        logger.info(f"Running near-duplicate detection at threshold: {config.DEDUP_SIMILARITY_THRESHOLD}")
        final_chunks = detect_near_duplicates(
            exact_deduplicated_chunks, 
            threshold=config.DEDUP_SIMILARITY_THRESHOLD
        )
        near_dup_count = len(exact_deduplicated_chunks) - len(final_chunks)
        logger.info(f"Removed {near_dup_count} near-duplicate chunks.")
    
    if not final_chunks:
        logger.warning("No new or unique chunks to embed. Ingestion completed.")
        return 0, len(raw_docs)
        
    # Phase 5 & 6: Batch Embedding and Storage
    logger.info("Phases 5 & 6: Generating embeddings and storing in ChromaDB...")
    
    # Initialize embeddings
    if config.IS_MOCK_EMBEDDINGS:
        class MockEmbeddings:
            def __init__(self, model, google_api_key):
                self.dim = 3072 if "gemini-embedding" in model else 768
            def embed_documents(self, texts):
                return [[0.1] * self.dim for _ in texts]
            def embed_query(self, text):
                return [0.1] * self.dim
        embeddings = MockEmbeddings(model=config.EMBEDDING_MODEL, google_api_key=config.GEMINI_API_KEY)
    else:
        embeddings = GoogleGenerativeAIEmbeddings(
            model=config.EMBEDDING_MODEL,
            google_api_key=config.GEMINI_API_KEY
        )
    
    # Setup Chroma Vector Store
    vectordb = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=config.CHROMA_PERSIST_DIR
    )
    
    # Define safe rate-limited embedding batch function
    @retry_with_backoff(max_retries=5)
    def embed_and_store_batch(batch_chunks):
        texts = [c["page_content"] for c in batch_chunks]
        metadatas = [c["metadata"] for c in batch_chunks]
        ids = [c["id"] for c in batch_chunks]
        vectordb.add_texts(texts=texts, metadatas=metadatas, ids=ids)
        
    total_embedded = 0
    batches = list(rate_limited_batch(final_chunks, config.EMBEDDING_BATCH_SIZE))
    total_batches = len(batches)
    
    for idx, batch in enumerate(batches):
        logger.info(f"Embedding batch {idx + 1}/{total_batches} (Size: {len(batch)})...")
        embed_and_store_batch(batch)
        total_embedded += len(batch)
        
        # Report progress if callback is provided
        if progress_callback:
            progress_callback(int((idx + 1) / total_batches * 100))
            
    logger.info(f"Ingestion completed. Embedded {total_embedded} chunks from {len(raw_docs)} files.")
    return total_embedded, len(raw_docs)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents into ChromaDB.")
    parser.add_argument("--path", type=str, default=config.DATA_DIR, help="Path to documents folder")
    parser.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE, help="Size of chunk in tokens")
    parser.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP, help="Overlap in tokens")
    
    args = parser.parse_args()
    
    try:
        embedded, files = ingest_pipeline(
            data_dir=args.path,
            chunk_size=args.chunk_size,
            chunk_overlap=args.overlap
        )
        print(f"\nIngestion successful! Ingested {files} files, generated {embedded} chunks.")
    except Exception as e:
        print(f"\nIngestion failed: {e}")
