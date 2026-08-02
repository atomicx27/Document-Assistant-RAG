# System Logging

The system uses standard Python logging configured inside `src/utils.py`.

## Log Formats
Logs are structured as follows:
```
[TIMESTAMP] [LEVEL] [LOGGER_NAME]: Message content
```
*Example*:
```
2026-07-31 00:37:38 [INFO] RAG_Assistant: Retrieved chunk from: 02_refund_policy.md | Distance: 0.3903 | Similarity: 0.7193
```

---

## Key Loggers
* **`RAG_Assistant`**: Tracks ingestion progress, chunk creation, and vector counts.
* **`RAG_Chain`**: Logs query reformulation prompts and retrieval outcomes.
* **`LiteLLM`**: Tracks API endpoints, latency, and success/failure states.
