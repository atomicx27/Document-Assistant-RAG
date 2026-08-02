# Interview Preparation Cheatsheet

Prepare for common technical questions about the RAG system design.

## Key Design Choices

### 1. Why ChromaDB instead of Pinecone?
*"ChromaDB is serverless, file-based, and runs in-process. This eliminates network latency, costs, and the overhead of managing cloud infrastructure. It is ideal for local deployments, prototypes, and secure intranets."*

### 2. Why LiteLLM?
*"LiteLLM standardizes completions using a unified API wrapper. It allows us to easily route requests to Gemini, Groq, or local mock engines simply by changing model strings, preventing API provider lock-in."*

---

## 💡 Common Interview Q&As

* **Q: How does the system handle Gemini free-tier quota limits?**
  * *A*: We implement a hybrid setup: vector embeddings run on Gemini (`gemini-embedding-001`), while LLM text generation is routed to Groq Llama, bypassing Gemini's blocked free-tier quota limit.
* **Q: How do you prevent hallucinations?**
  * *A*: We configure the model with `temperature=0.0` for deterministic outputs. We also enforce a similarity threshold (`0.4`), rejecting irrelevant documents and forcing the model to refuse to answer if no relevant chunks are found.
