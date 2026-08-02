# Retrieval Logic & Filtering

The `DocumentRetriever` class (`src/retriever.py`) extracts documents relevant to the optimized query from the vector database.

## 1. Distance Metric: L2
ChromaDB uses Euclidean (L2) distance by default to compare vectors:
$$D(u, v) = \sqrt{\sum (u_i - v_i)^2}$$

## 2. Distance-to-Similarity Conversion
L2 distance ranges from `0` (identical) to infinity. Because threshold filters are easier to configure with bounded ranges, we translate distance to a similarity score between `0` and `1`:
$$	ext{Similarity} = rac{1}{1.0 + 	ext{Distance}}$$

---

## 3. Parameters
* **Top K**: The maximum number of relevant documents returned (default: `3`).
* **Similarity Threshold**: The minimum similarity score required to keep a document (default: `0.4`).

If the computed similarity is `< 0.4`, the chunk is discarded as irrelevant. This prevents the LLM from receiving unrelated text and generating false answers.
