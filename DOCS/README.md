# ACME Q&A Document Assistant (RAG Pipeline)

Welcome to the **ACME Document Q&A Assistant**, a production-grade Retrieval-Augmented Generation (RAG) system built with Python, Streamlit, LiteLLM, and ChromaDB.

This application is designed to ingest multi-format corporate guidelines (PDFs, Markdown, text files), parse them concurrently, run advanced deduplication, and answer complex queries with source-grounded citations.

## 🚀 Key Features

* **Multi-Format Ingestion**: Parallel file processing using `ThreadPoolExecutor` supporting `.txt`, `.md`, and `.pdf` files.
* **Exact and Near-Duplicate Deduplication**:
  * **Exact Deduplication**: Utilizes SHA-256 hashes of text content to drop exact redundancy.
  * **Near-Duplicate Protection**: Compares n-gram shingles of text chunks using Jaccard Similarity thresholds.
* **Dynamic Query Reformulation**: Optimizes raw conversational query text into structured search keywords via an LLM.
* **Robust Local Vector DB**: File-persistent ChromaDB instance with L2 distance matching.
* **Smart Fallbacks**:
  * **Resilient API Retries**: Uses custom exponential backoff wrappers to survive Groq/Gemini free-tier 429 Rate Limits.
  * **Lexical Keyword Search Fallback**: Automatically shifts to SQLite-based keyword ranking if the Embedding API key is missing or fails.
* **Automated Evaluation Suite**: Implements LLM-as-a-judge evaluators to verify groundedness, correctness, and refusal responses.
* **Vibrant Modern UI**: A responsive Streamlit dashboard featuring custom HSL colors, active stats, and runtime LLM model selectors.

---

## 🛠️ Installation & Setup

1. **Clone/Copy Project Folder**:
   ```bash
   cd "Rag Model"
   ```
2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure Environment Keys**:
   Create a `.env` file in the root directory:
   ```env
   GEMINI_API_KEY=your_gemini_api_key
   GROQ_API_KEY=your_groq_api_key
   ```

---

## 💻 Running the Application

### Launch Streamlit Dashboard
```bash
streamlit run chat.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

### Run Automated Evaluation Suite
To execute the local testing framework against 12 custom cases:
```bash
python evaluate.py
```
Results are saved to `evaluation_results.json`.
