# System Configurations

Central system configurations are managed inside [src/config.py](file:///c:/Users/HP/OneDrive/Desktop/Rag%20Model/src/config.py) and can be overridden via environment variables in `.env`.

## ⚙️ Config Parameters

| Parameter | Default Value | Description |
| --------- | ------------- | ----------- |
| `GEMINI_API_KEY` | None | API credential for Google AI Studio. |
| `GROQ_API_KEY` | None | API credential for Groq. |
| `EMBEDDING_MODEL` | `models/gemini-embedding-001` | The target model for converting text to vectors. |
| `LLM_MODEL` | `gemini/gemini-2.0-flash` | Primary text generation model. |
| `CHUNK_SIZE` | `500` | Token threshold size for each split chunk. |
| `CHUNK_OVERLAP` | `50` | Overlap size between chunks. |
| `TOP_K` | `3` | Maximum number of chunks to retrieve. |
| `SIMILARITY_THRESHOLD`| `0.4` | Minimum relevance threshold score. |
| `CHROMA_PERSIST_DIR` | `chroma_db` | Persistent folder path for ChromaDB. |
| `DATA_DIR` | `data` | Source directory for corporate documents. |
