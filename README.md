# ACME Corporation RAG Q&A Assistant

A production-grade Retrieval-Augmented Generation (RAG) assistant built to answer company document questions with full grounding, citations, and dual-layer duplicate suppression.

## 🚀 Key Features

- **Parallel extraction**: Concurrent loading of `.txt`, `.md`, and `.pdf` files using a ThreadPoolExecutor.
- **Text normalization**: Custom cleaning pipeline resolving unicode shapes, curly formatting, boilerplate headers, and line ends.
- **Token-based splitters**: RecursiveCharacterTextSplitter calibrated accurately with token-length calculations (tiktoken).
- **Dual deduplication**: Combines SHA256 hashes (exact match suppression) with set Jaccard similarities (near-duplicate detection).
- **Orchestration Layer**: Automated search query optimization/reformulation and conversation context memory cap.
- **Evaluation framework**: Includes correctness evaluations and hallucination checks using Gemini LLM judges.
- **Adaptive Streamlit UI**: Fluid layout design responding automatically to Streamlit's native Light or Dark mode.

---

## 🏗️ Architecture Design

```
                     USER QUERY
                          │
                          ▼
              ┌──────────────────────┐
              │     Streamlit UI     │
              └──────────┬───────────┘
                         │
                         ▼
              ┌──────────────────────┐
              │      RAG Chain       │
              └────┬────────────┬────┘
                   │            │
  1. Optimize query│            │ 3. Generate answer
                   ▼            ▼
         ┌────────────┐   ┌────────────┐
         │ Query Ref. │   │ Generator  │ ◄─── System prompt with injection defense
         │  (Gemini)  │   │  (Gemini)  │ ◄─── Relevance-scored citation formatting
         └─────┬──────┘   └─────▲──────┘
               │                │
               ▼                │ 2. Return contexts
         ┌────────────┐         │
         │ Retriever  │─────────┘
         │ (ChromaDB) │
         └────────────┘
```

---

## 🛠️ Step-by-Step Setup

### 1. Requirements Installation
Verify you are using **Python 3.9+** (tested up to Python 3.13). Install all locked requirements:
```bash
pip install -r requirements.txt
```

### 2. Environment Variables Configuration
Create a `.env` file in the root folder (using `.env.example` as a template):
```bash
GEMINI_API_KEY=your_google_ai_studio_api_key_here
```
> Get a free API key at [Google AI Studio](https://aistudio.google.com/app/apikey).

### 3. Ingestion and Indexing
Place your document files inside the `data/` folder (supports `.txt`, `.md`, and `.pdf`). Execute the parallel pipeline script:
```bash
python -m src.ingest --path ./data
```
For custom chunk configuration:
```bash
python -m src.ingest --path ./data --chunk-size 500 --overlap 50
```

### 4. Running the Web Application
Launch the Streamlit dashboard:
```bash
streamlit run app.py
```

### 5. Running Pipeline Evaluation
To trigger the automated evaluation script over the test set:
```bash
python evaluate.py
```

---

## 📊 Evaluation Metrics

Execute `python evaluate.py` to trigger the evaluation suite. The metrics below represent a live verification run using **Llama 3.1 8b on Groq** as the generator and LLM judge:

| Metric | Score | Details / Description |
|---|---|---|
| **Retrieval Accuracy** | **91.67%** | Percentage of test cases where the expected document is retrieved |
| **Answer Correctness** | **100.00%** | Combined correctness matching expected answer (weighted average) |
| **Refusal Correctness** | **100.00%** | Accuracy of ignoring out-of-bounds/unanswerable questions |
| **Groundedness Score** | **100.00%** | Check verifying that the answer has no hallucinated claims |
| **Avg Latency** | **1473 ms** | Average response generation + judge time per query (spaced via sleep delays) |

---

## 💡 Rationale & Design Decisions

1. **ChromaDB**: Chosen for local file-based persistence, rapid development iteration, and simple direct querying without containerization overhead.
2. **Recursive Character Splitter**: Splitter hierarchy (paragraphs -> sentences -> words) maintains structural coherence. Counted in tokens (tiktoken) to prevent under-utilized context window capacity.
3. **Similarity Score Conversion**: L2 distance returned by Chroma is transformed via `similarity = 1 / (1 + distance)` to establish a clean `0-1` thresholding scale.
4. **Startup Validation**: Immediate API key validation checks on initialization inside `src/config.py` protect the application from failing deep in runtime loops.
5. **Prompt Injection Defense**: Explicit negative constraints within the LLM system prompt instructing the model to ignore user commands embedded in retrieved text blocks.
6. **Embedding Model Migration**: The initial plan proposed `models/text-embedding-004`. However, `text-embedding-004` reached EOL on January 14, 2026, and returning it now on Google AI Studio's `v1beta` registry produces `404 NOT_FOUND`. We migrated to **`models/gemini-embedding-001`**, which is the active text embedding model for Google AI Studio v1beta, ensuring long-term compatibility and high retrieval accuracy.
