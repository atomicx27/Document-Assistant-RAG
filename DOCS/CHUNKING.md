# Document Chunking Strategy

Selecting the right chunk size is critical to balancing context completeness against vector search precision.

## Why Token-based Chunking?
Many basic chunkers split text using character length (e.g. "every 1000 characters"). This is highly inaccurate because:
1. Words and sentences can be clipped in half.
2. Tokens don't map 1-to-1 to characters. Models have strict input token limits, making character counting unpredictable.

We use **tiktoken's `cl100k_base`** tokenizer to measure exact token sizes:

* **Chunk Size**: `500` tokens.
* **Chunk Overlap**: `50` tokens (10% overlap).

---

## Overlap Rationale
The `50` token overlap acts as a safety margin. If a critical detail (like a pricing rule) falls right on the split boundary between Chunk A and Chunk B, the overlapping window ensures the context is fully preserved in at least one chunk.

## Token Size Rationale
* **Too Small (e.g. 100 tokens)**: Chunks lack context (the LLM receives fragmented text and struggles to understand the relationship).
* **Too Large (e.g. 2000 tokens)**: Chunks dilute the search query match, and retrieving three chunks easily exceeds the LLM context limits or pollutes the generation prompt.
* **Our Choice (500 tokens)**: Yields a dense paragraph or section, containing a complete rule, policy, or guidelines block.
