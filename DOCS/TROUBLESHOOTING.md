# Troubleshooting Guide

Common issues encountered when running the RAG application and how to resolve them.

## 1. Mismatch Vector Dimensions (InvalidArgumentError)
* **Problem**: ChromaDB throws an error saying the collection expects 3072 dimensions, but got 768.
* **Why**: The database collection was initialized with Google embeddings (3072 dims), but the app is now running in Mock mode (which output 768 dims).
* **Fix**: Navigate to the **Ingest** tab in the dashboard, click **Clear Vector Database**, and run the ingestion again to generate matching vectors.

---

## 2. SQLite File Locks (`[WinError 32]`)
* **Problem**: The folder `chroma_db/` cannot be deleted because it is in use by another process.
* **Why**: The background Streamlit process is running and holding handles to the SQLite database.
* **Fix**: Stop the Streamlit server, delete the database folder, and restart the app. The evaluation suite uses a separate `chroma_db_eval/` folder to prevent this.
