# Technical Stack Decisions

We chose this lightweight, production-grade stack to ensure rapid development, local persistence, and multi-provider capability.

## 💻 Tech Stack Summary

| Technology | Role | Rationale for Choice |
| ---------- | ---- | -------------------- |
| **Streamlit** | UI Framework | Enables rapid creation of modern, responsive interfaces using pure Python. Supports native hot-reloading. |
| **ChromaDB** | Vector Database | Serverless, file-based database that requires zero configuration. Highly reliable metadata querying. |
| **LiteLLM** | LLM Wrapper | Standardizes completions across multiple model providers (Gemini, Groq, OpenAI). Solves vendor lock-in. |
| **LangChain** | DB Integration | Utilizes LangChain's vectorstore integration wrapper to simplify Chroma collection management. |
| **pdfplumber** | PDF Parser | Extremely accurate extraction of tabular data and structural text layouts from PDFs. |
| **tiktoken** | Tokenizer | Matches OpenAI's `cl100k_base` model, ensuring precise token bounds compared to character splits. |

## Why Serverless?
Using ChromaDB in local persistent mode removes the cost and networking delays of external cloud vector stores (like Pinecone or Milvus). For local corporate assistants, in-memory or file-persistent storage ensures maximum data security and fast lookups.
