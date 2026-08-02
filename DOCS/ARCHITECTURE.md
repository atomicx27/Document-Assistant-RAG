# High-Level System Architecture

The ACME RAG system is designed with a modular, decoupled architecture separating the user interface, data ingestion, vector indexing, retrieval logic, and generative AI execution.

```
       +---------------------------------------------+
       |             Streamlit UI Frontend           |
       |  (app.py, Chat.py, Ingest.py, Debug.py)     |
       +----------------------+-+--------------------+
                              | |
       +----------------------v-v--------------------+
       |              RAG Chain Controller           |
       |               (src/rag_chain.py)            |
       +-------+-----------------------------+-------+
               |                             |
  +------------v------------+   +------------v------------+
  |    Document Ingestion   |   |   Document Retriever    |
  |     (src/ingest.py)     |   |    (src/retriever.py)   |
  +------------+------------+   +------------+------------+
               |                             |
  +------------v------------+   +------------v------------+
  |    Document Loaders     |   | Keyword Fallback Ranker |
  | (pdf, markdown, text)   |   +------------+------------+
  +------------+------------+                |
               |                             |
  +------------v------------+   +------------v------------+
  |    Deduplication Engine |   |        ChromaDB         |
  |  (exact hash & Jaccard) |   |    (SQLite + Index)     |
  +------------+------------+   +------------^------------+
               |                             |
               +-----------------------------+
                             |
                +------------v------------+
                |     Answer Generator    |
                |    (src/generator.py)   |
                +------------+------------+
                             |
                +------------v------------+
                |      LiteLLM Wrapper    |
                |     (Gemini / Groq)     |
                +-------------------------+
```

## Component Roles

* **Configuration Module (`src/config.py`)**: Centralizes dotenv loading, handles path parsing, and flags mock mode runtime triggers.
* **Ingestion Module (`src/ingest.py`)**: Orchestrates parallel loading, text parsing, and vector ingestion.
* **Retriever Module (`src/retriever.py`)**: Runs vector similarity searches and handles database fallback mechanisms.
* **Generator Module (`src/generator.py`)**: Formulates the RAG prompt context and interfaces with LiteLLM for generation.
* **Chroma Vector Store**: Manages persistence of chunk embeddings in flat index files and metadata in SQLite files.
