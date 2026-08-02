# Fallback Keyword Rerankers

If no embedding API keys are present (or if the vector database similarity query fails), the system runs a **lexical keyword-overlap ranker**.

## Why this is necessary:
In mock embedding mode, all document and query vectors are identical (`[0.1]*3072`). Because distances are identical, ChromaDB returns arbitrary first-inserted chunks. This means relevant documents (like a refund policy) are missed during retrieval.

---

## Keyword-Overlap Scoring Logic
Our retriever fallback ranks all chunks mathematically based on keyword overlap:

1. **Tokenize Query**: Extract unique words (length $> 2$), lowercase them, and convert to a set:
   $$W_{query} = \{w \mid w \in Q \land 	ext{len}(w) > 2\}$$
2. **Scan Documents**: For each chunk in the SQLite database, count how many query words are present:
   $$	ext{Score} = \sum_{w \in W_{query}} [w \in 	ext{Chunk}]$$
3. **Domain Boost**: If special domains (like `"nimbushome"`) appear in both the query and doc, add a boost value ($+5$).
4. **Mock Distance conversion**: Convert the score to a mock distance:
   $$	ext{Distance}_{mock} = \max\left(0.0, 1.0 - rac{	ext{Score}}{|W_{query}| + 1}ight)$$
5. **Sort**: Rank descending by score and keep the top $K$.
