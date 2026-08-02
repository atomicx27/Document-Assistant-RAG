# Data Ingestion Pipeline

The ingestion pipeline (`src/ingest.py`) parses, splits, deduplicates, and indexes documents into the vector store.

## Pipeline Stages

```
[Raw Files]
     |
     | ThreadPoolExecutor (Parallel extraction)
     v
[Extracted Documents]
     |
     | Unicode Preprocessing & Normalization
     v
[Normalized Text]
     |
     | tiktoken cl100k_base splitting
     v
[Text Chunks]
     |
     | SHA-256 Check (Exact Deduplication)
     v
[Unique Text Chunks]
     |
     | Shingle sliding + Jaccard Similarity (Near-Duplicate Check)
     v
[Deduplicated Chunks]
     |
     | rate_limited_batching + Backoff Retries
     v
[ChromaDB Stored Vectors]
```

## Details of Each Stage
1. **Parallel Extraction**: Utilizes a `ThreadPoolExecutor` with 4 workers to load `.pdf`, `.md`, and `.txt` files concurrently.
2. **Parsing**: 
   * PDFs are parsed using `pdfplumber` to extract page numbers and structure.
   * Markdown/Text files are split into page sections based on headers or double newlines.
3. **Unicode Normalization**: Cleans up text encodings, repairs broken spacing, and converts characters to standard NFC format.
4. **Token-based Chunking**: Splits normalized text using a sliding window of 500 tokens with 50 tokens overlap.
5. **Deduplication Engine**: Clears exact duplicate hashes and drops near-identical paragraphs using Jaccard Similarity.
6. **Batched Store**: Embeds chunks in batches and stores them inside the ChromaDB collection.
