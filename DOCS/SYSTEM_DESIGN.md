# System Design Document

This document outlines key technical decisions made during the design and implementation of the ACME RAG system.

## 1. Modularity & Decoupling
To ensure maintainability, we strictly separated concerns:
* **No global pipeline states**: The `RAGChain` acts as the controller. `DocumentRetriever` and `AnswerGenerator` are distinct instances, allowing them to be imported and tested independently.
* **Environment-Driven Configuration**: The pipeline adjusts behavior (like switching to mock modes) based on environment flags, rather than hardcoding credentials or configurations inside functional scripts.

## 2. Stateless Web Interface with Session State
Streamlit runs the script from top to bottom on every user interaction. To prevent resource reloading:
* The `RAGChain` is instantiated and cached inside `st.session_state` (`pages/1_💬_Chat.py`).
* Conversation memory is handled via a list of query-answer tuples stored inside `st.session_state.history`.

## 3. Database Folder Isolation
* **Problem**: Streamlit holds lock handles on the persistent `chroma_db` files. Running tests against the same directory in parallel causes file lock errors (`[WinError 32]`) on Windows.
* **Solution**: The evaluation suite (`evaluate.py`) overrides `config.CHROMA_PERSIST_DIR` to use a separate `chroma_db_eval` folder, completely isolating live client requests from test executions.
