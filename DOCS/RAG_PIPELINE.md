# RAG Pipeline Workflow

This file describes the active Retrieval-Augmented Generation (RAG) execution path inside the `RAGChain.run()` method.

## 1. Input Processing
* User inputs query $Q$.
* Chat history memory $H$ is fetched from `st.session_state.history`.

## 2. Dynamic Query Reformulation
* If $H$ is present, $Q$ is sent to the LLM with a reformulation system prompt.
* Output is the optimized search query $Q_{opt}$. 
* *Example*: $Q$: "Do they roll over?" + $H$: [("What are the rules for sick leave?", "Employees get 24 hours of sick leave.")] $ightarrow$ $Q_{opt}$: *"sick leave roll over rollover hours"*

## 3. Retriever Search
* Query $Q_{opt}$ is converted to vector $V_{q}$ using the active embedding model.
* A $k$-Nearest Neighbors ($k$-NN) search is executed on ChromaDB using Euclidean (L2) distance:
  $$D(u, v) = \sqrt{\sum (u_i - v_i)^2}$$

## 4. Similarity Calculation & Filtering
* Distances are translated to similarity scores:
  $$	ext{Similarity} = rac{1}{1 + D}$$
* Chunks with similarity scores below `SIMILARITY_THRESHOLD` (default `0.4`) are discarded.

## 5. Augmentation & Prompt Generation
* The surviving document snippets are formatted with source metadata (e.g. `[Source: company_policy.txt, Page: 1]`).
* The system prompt is constructed, enclosing these snippets under a strict instruction boundary.

## 6. Generative Inference
* The prompt is sent via LiteLLM to the generative model.
* The model generates a clean, citation-referenced response or a standard refusal if no chunks survived the similarity gate.
