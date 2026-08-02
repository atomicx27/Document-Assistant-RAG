# External Tools & Interfaces

The ACME RAG application uses external tools and Streamlit utilities to manage system state and coordinate workflows.

## 🧰 Major Tool Integrations

* **Streamlit Session State (`st.session_state`)**:
  * Persists user message logs (`messages`) across button clicks.
  * Caches the `RAGChain` instance (`rag_chain`) to prevent socket reloading.
  * Stores conversation history (`history`) for query reformulation memory.
* **File System Operations (`shutil`, `Path`)**:
  * Coordinates folder creation (`data/`, `chroma_db/`, `chroma_db_eval/`).
  * Clears legacy folders dynamically during ingestion or testing.
* **`ThreadPoolExecutor`**:
  * Parallelizes file reading in `src/ingest.py` using 4 active workers to load large document batches without blocking the Streamlit UI thread.
