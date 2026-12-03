import os
import csv
import math
import argparse
import concurrent.futures
from html.parser import HTMLParser
from typing import List, Dict, Any, Tuple
from pathlib import Path

# LangChain imports
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Local imports
from src import config
from src.preprocessor import TextPreprocessor
from src.utils import (
    MockEmbeddings,
    generate_chunk_id,
    generate_content_hash,
    detect_near_duplicates,
    retry_with_backoff,
    rate_limited_batch,
    logger
)

class _HTMLTextExtractor(HTMLParser):
    """Minimal stdlib HTML-to-text extractor skipping script/style blocks."""
    def __init__(self):
        super().__init__()
        self._skip = False
        self._parts: List[str] = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() in ("script", "style", "noscript"):
            self._skip = True

    def handle_endtag(self, tag):
        if tag.lower() in ("script", "style", "noscript"):
            self._skip = False
        elif tag.lower() in ("p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4"):
            self._parts.append("\n")

    def handle_data(self, data):
        if not self._skip and data.strip():
            self._parts.append(data.strip() + " ")

    def get_text(self) -> str:
        return "".join(self._parts).strip()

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

def _get_embeddings():
    if config.IS_MOCK_EMBEDDINGS:
        return MockEmbeddings(model=config.EMBEDDING_MODEL, google_api_key=config.GEMINI_API_KEY)
    return GoogleGenerativeAIEmbeddings(
        model=config.EMBEDDING_MODEL,
        google_api_key=config.GEMINI_API_KEY
    )

def delete_document_from_store(source_name: str) -> int:
    """Deletes all chunks belonging to `source_name` from ChromaDB. Returns deleted count."""
    vectordb = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=_get_embeddings(),
        persist_directory=config.CHROMA_PERSIST_DIR
    )
    try:
        existing = vectordb._collection.get(where={"source": source_name}, include=[])
        ids = existing.get("ids", []) if existing else []
        if ids:
            vectordb._collection.delete(ids=ids)
            logger.info(f"Deleted {len(ids)} chunks for source '{source_name}' from ChromaDB.")
        return len(ids)
    except Exception as e:
        logger.error(f"Failed to delete chunks for '{source_name}': {e}")
        return 0

def _load_pdf_pages(file_path: Path) -> List[Dict[str, Any]]:
    """Extracts PDF pages using PyMuPDF (fitz) for layout/table fidelity, falling back to PyPDFLoader."""
    docs = []
    try:
        import fitz  # PyMuPDF
        with fitz.open(str(file_path)) as pdf:
            for idx, page in enumerate(pdf):
                text = page.get_text("text")
                if text and text.strip():
                    docs.append({
                        "page_content": text,
                        "metadata": {
                            "source": file_path.name,
                            "page": idx + 1,
                            "file_type": ".pdf",
                            "path": str(file_path)
                        }
                    })
        return docs
    except ImportError:
        loader = PyPDFLoader(str(file_path))
        pages = loader.load()
        for idx, page in enumerate(pages):
            docs.append({
                "page_content": page.page_content,
                "metadata": {
                    "source": file_path.name,
                    "page": page.metadata.get("page", idx) + 1,
                    "file_type": ".pdf",
                    "path": str(file_path)
                }
            })
        return docs

def load_single_file(file_path: Path) -> List[Dict[str, Any]]:
    """Loads a single document file (.pdf, .txt, .md, .docx, .csv, .html), extracts text, and keeps metadata."""
    ext = file_path.suffix.lower()
    docs = []
    try:
        if ext == '.pdf':
            docs.extend(_load_pdf_pages(file_path))
        elif ext in ['.txt', '.md']:
            loader = TextLoader(str(file_path), encoding='utf-8')
            for doc in loader.load():
                docs.append({
                    "page_content": doc.page_content,
                    "metadata": {
                        "source": file_path.name,
                        "page": 1,
                        "file_type": ext,
                        "path": str(file_path)
                    }
                })
        elif ext == '.docx':
            from docx import Document as DocxDocument
            docx_obj = DocxDocument(str(file_path))
            parts = [p.text.strip() for p in docx_obj.paragraphs if p.text.strip()]
            for table in docx_obj.tables:
                for row in table.rows:
                    row_vals = [cell.text.strip() for cell in row.cells]
                    if any(row_vals):
                        parts.append(" | ".join(row_vals))
            if parts:
                docs.append({
                    "page_content": "\n".join(parts),
                    "metadata": {
                        "source": file_path.name,
                        "page": 1,
                        "file_type": ext,
                        "path": str(file_path)
                    }
                })
        elif ext == '.csv':
            with open(file_path, "r", encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                rows = [", ".join(cell.strip() for cell in row) for row in reader if any(row)]
            if rows:
                docs.append({
                    "page_content": "\n".join(rows),
                    "metadata": {
                        "source": file_path.name,
                        "page": 1,
                        "file_type": ext,
                        "path": str(file_path)
                    }
                })
        elif ext in ['.html', '.htm']:
            raw_html = file_path.read_text(encoding="utf-8", errors="ignore")
            extractor = _HTMLTextExtractor()
            extractor.feed(raw_html)
            extracted = extractor.get_text()
            if extracted:
                docs.append({
                    "page_content": extracted,
                    "metadata": {
                        "source": file_path.name,
                        "page": 1,
                        "file_type": ext,
                        "path": str(file_path)
                    }
                })
        else:
            logger.warning(f"Unsupported file type: {ext} for file: {file_path.name}")
    except Exception as e:
        logger.error(f"Failed to load file {file_path.name}: {e}")
    return docs

def load_documents_parallel(directory_path: str, max_workers: int = 4) -> List[Dict[str, Any]]:
    """Loads all supported documents in parallel from the directory."""
    dir_path = Path(directory_path)
    if not dir_path.exists():
        logger.error(f"Directory path does not exist: {directory_path}")
        return []
        
    supported_extensions = {'.pdf', '.txt', '.md', '.docx', '.csv', '.html', '.htm'}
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

def _chunk_document(doc: Dict[str, Any], text_splitter: RecursiveCharacterTextSplitter) -> List[Dict[str, Any]]:
    """Splits a normalized document into chunks, using MarkdownHeaderTextSplitter for .md files."""
    file_type = doc["metadata"].get("file_type", "")
    sections_to_split = []

    if file_type == ".md":
        md_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
            strip_headers=False
        )
        md_docs = md_splitter.split_text(doc["page_content"])
        if md_docs:
            for md_doc in md_docs:
                headers = [md_doc.metadata[k] for k in ("h1", "h2", "h3") if k in md_doc.metadata]
                section_label = " > ".join(headers) if headers else None
                sections_to_split.append((md_doc.page_content, section_label))
        else:
            sections_to_split.append((doc["page_content"], None))
    else:
        sections_to_split.append((doc["page_content"], None))

    doc_chunks = []
    for section_text, section_label in sections_to_split:
        split_texts = text_splitter.split_text(section_text)
        for text in split_texts:
            chunk_metadata = doc["metadata"].copy()
            if section_label:
                chunk_metadata["section"] = section_label
            doc_chunks.append({
                "page_content": text,
                "metadata": chunk_metadata
            })

    total_chunks = len(doc_chunks)
    for idx, ch in enumerate(doc_chunks):
        ch["metadata"]["chunk_index"] = idx
        ch["metadata"]["total_chunks"] = total_chunks

    return doc_chunks

def ingest_pipeline(
    data_dir: str = None, 
    chunk_size: int = None, 
    chunk_overlap: int = None,
    progress_callback=None,
    force_reindex: bool = False
) -> Tuple[int, int]:
    """
    Executes the 6-phase ingestion pipeline:
    Extract -> Normalize -> Chunk -> Dedup -> Embed -> Store.
    """
    data_dir = data_dir or config.DATA_DIR
    chunk_size = chunk_size or config.CHUNK_SIZE
    chunk_overlap = chunk_overlap or config.CHUNK_OVERLAP
    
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
        if normalized_text:
            normalized_docs.append({
                "page_content": normalized_text,
                "metadata": doc["metadata"]
            })
            
    # Phase 3: Chunking (with Markdown header awareness)
    logger.info("Phase 3: Chunking documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=token_len_func,
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunks = []
    for doc in normalized_docs:
        chunks.extend(_chunk_document(doc, text_splitter))
            
    logger.info(f"Created {len(chunks)} text chunks.")
    
    # Phase 4: Deduplication (exact content hash + deterministic ID)
    logger.info("Phase 4: Deduplicating chunks...")
    exact_deduplicated_chunks = []
    seen_content_hashes = set()
    for chunk in chunks:
        content_hash = generate_content_hash(chunk["page_content"])
        if content_hash in seen_content_hashes:
            continue
        seen_content_hashes.add(content_hash)

        chunk_id = generate_chunk_id(
            chunk["page_content"], 
            chunk["metadata"]["source"], 
            chunk["metadata"]["chunk_index"]
        )
        chunk["id"] = chunk_id
        exact_deduplicated_chunks.append(chunk)
            
    dup_count = len(chunks) - len(exact_deduplicated_chunks)
    logger.info(f"Removed {dup_count} exact duplicates based on content hash.")
    
    # Near-duplicate detection (Optional, Jaccard similarity check)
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
        
    # Phase 5 & 6: Incremental Upsert, Batch Embedding, and Storage
    logger.info("Phases 5 & 6: Generating embeddings and storing in ChromaDB...")
    embeddings = _get_embeddings()
    vectordb = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=config.CHROMA_PERSIST_DIR
    )

    if not force_reindex:
        try:
            candidate_ids = [c["id"] for c in final_chunks]
            existing = vectordb._collection.get(ids=candidate_ids, include=[])
            existing_ids = set(existing.get("ids", [])) if existing else set()
            if existing_ids:
                final_chunks = [c for c in final_chunks if c["id"] not in existing_ids]
                logger.info(f"Incremental skip: {len(existing_ids)} chunk(s) already indexed.")
        except Exception as e:
            logger.warning(f"Could not check existing IDs for incremental upsert: {e}")

    if not final_chunks:
        logger.info("All chunks are already up-to-date in ChromaDB.")
        if progress_callback:
            progress_callback(100)
        return 0, len(raw_docs)
    
    @retry_with_backoff(max_retries=5)
    def embed_and_store_batch(batch_chunks):
        texts = [c["page_content"] for c in batch_chunks]
        metadatas = [c["metadata"] for c in batch_chunks]
        ids = [c["id"] for c in batch_chunks]
        vectordb.add_texts(texts=texts, metadatas=metadatas, ids=ids)
        
    total_embedded = 0
    batch_size = config.EMBEDDING_BATCH_SIZE
    total_batches = math.ceil(len(final_chunks) / batch_size)
    
    for idx, batch in enumerate(rate_limited_batch(final_chunks, batch_size)):
        logger.info(f"Embedding batch {idx + 1}/{total_batches} (Size: {len(batch)})...")
        embed_and_store_batch(batch)
        total_embedded += len(batch)
        
        if progress_callback:
            progress_callback(int((idx + 1) / total_batches * 100))
            
    logger.info(f"Ingestion completed. Embedded {total_embedded} chunks from {len(raw_docs)} files.")
    return total_embedded, len(raw_docs)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents into ChromaDB.")
    parser.add_argument("--path", type=str, default=config.DATA_DIR, help="Path to documents folder")
    parser.add_argument("--chunk-size", type=int, default=config.CHUNK_SIZE, help="Size of chunk in tokens")
    parser.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP, help="Overlap in tokens")
    parser.add_argument("--force", action="store_true", help="Force re-embedding of existing chunks")
    
    args = parser.parse_args()
    
    try:
        embedded, files = ingest_pipeline(
            data_dir=args.path,
            chunk_size=args.chunk_size,
            chunk_overlap=args.overlap,
            force_reindex=args.force
        )
        print(f"\nIngestion successful! Ingested {files} files, generated {embedded} chunks.")
    except Exception as e:
        print(f"\nIngestion failed: {e}")

