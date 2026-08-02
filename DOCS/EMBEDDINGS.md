# Embedding Engine & Configurations

Embeddings convert text strings into high-dimensional vectors, enabling mathematical similarity comparison.

## Model Choice: `gemini-embedding-001`
We updated our default embedding model to Google's active text-only embedding model:
* **Identifier**: `models/gemini-embedding-001`
* **Output Dimension**: `3072` float vectors.
* **Supported Version**: Available in API version `v1beta` (which replaced deprecated older versions).

---

## 🛠️ Mock Embeddings (Local Fallback)
If the user's Google API Key is missing or has a `0` request limit quota, the system switches to **MockEmbeddings**:
```python
class MockEmbeddings:
    def __init__(self, model, google_api_key):
        self.dim = 3072 if "gemini-embedding" in model else 768
    def embed_documents(self, texts):
        return [[0.1] * self.dim for _ in texts]
    def embed_query(self, text):
        return [0.1] * self.dim
```

### Why we match dimensions dynamically:
ChromaDB collections enforce strict vector size validation. Inserting a `768`-dimension vector into a collection initialized for `3072` dimensions throws a database crash (`InvalidArgumentError`). 
Our `MockEmbeddings` checks the selected `EMBEDDINGS_MODEL` string, and automatically outputs vectors matching the target model's dimensions, resolving dimension mismatch crashes.
