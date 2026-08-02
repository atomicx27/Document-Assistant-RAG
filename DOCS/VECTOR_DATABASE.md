# Vector Database Design & Indexing

The project uses **ChromaDB** as its vector storage engine.

## Structure of ChromaDB
ChromaDB is a file-based, serverless database. In persistent directory mode, it creates the following files under `chroma_db/`:
* **`chroma.sqlite3`**: A local SQLite database file that stores chunk text content, unique IDs, collections data, and metadata keys.
* **Index Files**: Flat binary files containing structural HNSW graphs optimized for rapid similarity search.

---

## Database Metadata Schema
Each vector entry is stored with metadata that allows precise tracking and filtering:
```json
{
  "id": "sha256_hash_chunk_id",
  "text": "The text content of the document chunk...",
  "metadata": {
    "source": "employee_handbook.md",
    "page": 2,
    "file_hash": "a4f91c..."
  }
}
```

## Vector Indexing: HNSW
ChromaDB uses **Hierarchical Navigable Small World (HNSW)** graphs to search vectors. Instead of comparing the query against every single document vector in the database (brute force), the graph allows log-time routing to find closest neighbors.
