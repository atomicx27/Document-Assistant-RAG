# Codebase Guide

This document maps out the repository structure and highlights the responsibility of each folder and file.

## 📂 Folder Layout

```
Rag Model/
│
├── .env                     # Local API keys and config overrides (Git ignored)
├── requirements.txt         # Project package requirements
├── chat.py                  # Main landing page for Streamlit UI
├── evaluate.py              # Automated evaluation and local QA suite
├── README.md                # Primary setup document
│
├── data/                    # Source files for ingestion (handbooks, guidelines)
│   ├── 01_faq.md
│   ├── 02_refund_policy.md
│   └── 03_getting_started_guide.pdf
│
├── pages/                   # Streamlit multi-page routes
│   ├── 1_💬_Chat.py        # Conversational bot interface
│   ├── 2_📥_Ingest.py      # File uploader and ingestion runner
│   └── 3_🔍_Debug.py       # Active database explorer
│
└── src/                     # Core python package source
    ├── __init__.py
    ├── config.py            # API validation and environment setup
    ├── generator.py         # Prompt formulation and LiteLLM generation
    ├── ingest.py            # Ingestion pipeline, parsers, and deduplicators
    ├── rag_chain.py         # Query reformulation and workflow coordinator
    ├── retriever.py         # Vector similarity search and fallback ranker
    └── utils.py             # Math helper functions and retry decorators
```

## 📄 Key File Roles

* **`src/config.py`**: Initializes system variables and activates Mock mode triggers.
* **`src/ingest.py`**: Reads raw documents, chunks them by token boundaries, removes duplicates, and embeds.
* **`src/retriever.py`**: Queries vectors and manages the SQLite keyword-overlap backup query path.
* **`src/generator.py`**: Appends chat history, structures system context, and calls LiteLLM.
* **`evaluate.py`**: Sets up 12 standard QA cases, evaluates accuracy using LLM judges, and writes JSON results.
