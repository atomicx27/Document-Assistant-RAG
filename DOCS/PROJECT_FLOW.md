# End-to-End Project Flow

This document details the step-by-step execution path of a user request in the RAG Q&A Assistant.

```mermaid
graph TD
    User([User Question]) --> Input[Streamlit Chat Input]
    Input --> History{Has Chat History?}
    
    History -- Yes --> Reformulate[Query Reformulation: LLM optimizes keywords]
    History -- No --> UseRaw[Use raw user question]
    
    Reformulate --> EmbedQuery[Embed optimized keywords]
    UseRaw --> EmbedQuery
    
    EmbedQuery --> VectorSearch{Vector DB Query}
    
    VectorSearch -- API Success --> DistanceCalc[Retrieve Top-K Chunks & compute L2 distance]
    VectorSearch -- API/Key Fail --> KeywordSearch[Bypass vector search, run Lexical Keyword Matching]
    
    DistanceCalc --> SimilarityFilter[Convert distance to similarity score & filter by threshold]
    KeywordSearch --> SimilarityFilter
    
    SimilarityFilter -- Chunks Found --> Augment[Augment Context Prompt]
    SimilarityFilter -- Empty Chunks --> Refusal[Refuse gracefully: Info not found]
    
    Augment --> Generation[Inference: LLM writes grounded answer]
    Generation --> Citations[Extract document names & page citations]
    Citations --> Display([Display response & citations in UI])
    Refusal --> Display
```

## Step Details

1. **User Submission**: The query is captured in the Streamlit input interface.
2. **Query Reformulation**: The selected LLM is queried to convert chat-dependent questions (e.g. "does it roll over?") into standalone search phrases using the conversation history.
3. **Retrieval Search**: 
   * Compares the query embedding with the document embeddings inside ChromaDB.
   * If a `RateLimitError` or `AuthenticationError` occurs, the system automatically redirects the query to a local SQLite keyword-ranking parser.
4. **Relevance Filtering**: Translates L2 distance to similarity via `1 / (1 + distance)`. Chunks with similarity score `< 0.4` are dropped.
5. **Answer Generation**: The LLM reads the verified context, formats source metadata, and answers factually without hallucinating.
