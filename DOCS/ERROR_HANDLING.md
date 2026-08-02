# Error Handling & Resilience

The application implements several recovery strategies to handle API rate limits and file locking issues.

## 1. Rate Limits (HTTP 429) & Exponential Backoff
* **Problem**: Free-tier API keys frequently encounter 429 Rate Limits.
* **Solution**: We implement a `@retry_with_backoff` decorator in `src/utils.py`. When a 429 is detected, the call is retried with an increasing delay:
  ```python
  def retry_with_backoff(max_retries=6, initial_delay=3.0, backoff_factor=2.0):
      # Retries calls up to 6 times, sleeping 3s, 6s, 12s, 24s, 48s...
  ```
  This handles Groq's 18-second reset window without crashing the pipeline.

---

## 2. Windows SQLite File Locking
* **Problem**: The running Streamlit server locks the SQLite database files inside `chroma_db/`. Running the evaluation script concurrently raises `[WinError 32]` when trying to clear the folder.
* **Solution**: In `evaluate.py`, we override `config.CHROMA_PERSIST_DIR` to use `chroma_db_eval` during evaluation runtimes, resolving database conflicts.
