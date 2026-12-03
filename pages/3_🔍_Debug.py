import html
import streamlit as st
import os

# Set up page configurations
st.set_page_config(
    page_title="Debug - Diagnostic Console",
    page_icon="🔍",
    layout="wide"
)

# Custom fonts
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    .debug-box {
        padding: 16px;
        border-radius: 8px;
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128,128,128,0.2);
        margin-bottom: 12px;
    }
    .badge {
        font-size: 11px;
        padding: 2px 6px;
        border-radius: 4px;
        background: rgba(128, 128, 128, 0.15);
        font-weight: 600;
    }
    .pass-badge {
        background: rgba(46, 204, 113, 0.15);
        color: #2ecc71;
    }
    .fail-badge {
        background: rgba(231, 76, 60, 0.15);
        color: #e74c3c;
    }
</style>
""", unsafe_allow_html=True)

st.title("🔍 Diagnostics & Debug Console")

try:
    from src import config
    from src.rag_chain import RAGChain
    from src.guardrails import sanitize_retrieved_chunks
    setup_successful = True
except Exception as e:
    setup_successful = False
    setup_error = e

if not setup_successful:
    st.error("⚠️ Config setup error")
    st.markdown(f"**Failed to load modules:**\n```\n{setup_error}\n```")
else:
    tab1, tab2, tab3 = st.tabs(["🚀 Query Debugger", "📦 Collection Inspector", "⚙️ System Configuration"])
    
    rag_chain = RAGChain()
    
    # ------------------
    # TAB 1: Query Debugger
    # ------------------
    with tab1:
        st.subheader("Interactive Query Step-by-Step Execution")
        test_query = st.text_input("Enter a query to inspect RAG pipeline internals:", value="Does the Hub work without internet access?")
        debug_hybrid = st.checkbox("Use Hybrid Search (Vector + BM25 RRF)", value=config.ENABLE_HYBRID_SEARCH)
        
        if st.button("Inspect Pipeline Flow"):
            search_query = rag_chain.reformulate_query(test_query)
            
            st.markdown("### 1. Query Reformulation Phase")
            st.markdown(f"""
            - **User Query**: `{test_query}`
            - **Optimized Keyword Vector Query**: `{search_query}`
            """)
            
            st.markdown("### 2. Retrieval & Hybrid Score Calculations")
            retrieved = rag_chain.retriever.retrieve(
                query=search_query,
                top_k=config.TOP_K,
                similarity_threshold=0.0,
                use_hybrid=debug_hybrid,
            )
            
            if not retrieved:
                st.info("No documents returned from collection (database empty).")
            else:
                for idx, chunk in enumerate(retrieved):
                    meta = chunk.get("metadata", {})
                    similarity = chunk["similarity"]
                    passed = similarity >= config.SIMILARITY_THRESHOLD
                    badge_class = "pass-badge" if passed else "fail-badge"
                    badge_text = "PASS" if passed else "FILTERED"
                    safe_source = html.escape(str(meta.get("source", "unknown")))
                    safe_content = html.escape(str(chunk["page_content"]))
                    
                    st.markdown(f"""
                    <div class="debug-box">
                        <strong>Chunk #{idx+1} from {safe_source} (Page {meta.get('page', 1)})</strong>
                        <span class="badge {badge_class}">{badge_text}</span>
                        <br/>
                        <code style="font-size: 12px;">
                            Similarity: {similarity:.4f} | Vector: {chunk.get('vector_score', 0.0):.4f} |
                            BM25: {chunk.get('bm25_score', 0.0):.4f} | RRF: {chunk.get('rrf_score', 0.0):.5f} |
                            Threshold: {config.SIMILARITY_THRESHOLD}
                        </code>
                        <div style="margin-top: 8px; font-size: 14px; padding: 8px; background: rgba(0,0,0,0.15); border-radius: 4px;">
                            {safe_content}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            
            st.markdown("### 3. IPI Sanitization & Prompt Context Preview")
            passed_chunks = [c for c in retrieved if c["similarity"] >= config.SIMILARITY_THRESHOLD]
            ipi_flags = []
            if passed_chunks and config.ENABLE_IPI_SCANNER:
                passed_chunks, ipi_flags = sanitize_retrieved_chunks(passed_chunks)
            
            if ipi_flags:
                st.warning(f"🛡️ IPI Scanner neutralized {len(ipi_flags)} suspicious chunk(s): {ipi_flags}")
            
            if not passed_chunks:
                st.warning("No chunks passed the similarity/safety filter. The generator will trigger an automatic refusal.")
            else:
                context_str = rag_chain.generator.format_context(passed_chunks)
                st.text_area("Formulated <retrieved_context> sent to System Prompt:", value=context_str, height=200, disabled=True)
                
    # ------------------
    # TAB 2: Collection Inspector
    # ------------------
    with tab2:
        st.subheader("Vector Store Content Explorer")
        count = rag_chain.retriever.get_collection_size()
        st.markdown(f"Total stored vector nodes in collection: `{count}`")
        
        if count > 0:
            try:
                collection_data = rag_chain.retriever.vectordb._collection.get(
                    limit=100, 
                    include=["metadatas", "documents"]
                )
                
                doc_list = collection_data["documents"]
                meta_list = collection_data["metadatas"]
                id_list = collection_data["ids"]
                
                for idx, (doc_text, meta, cid) in enumerate(zip(doc_list, meta_list, id_list)):
                    meta = meta or {}
                    safe_cid = html.escape(str(cid))
                    safe_src = html.escape(str(meta.get("source")))
                    safe_text = html.escape(str(doc_text))
                    st.markdown(f"""
                    <div class="debug-box">
                        <strong>Node ID:</strong> <code style="font-size:11px;">{safe_cid}</code> | 
                        <strong>Source:</strong> <code>{safe_src}</code> | 
                        <strong>Page:</strong> <code>{meta.get('page')}</code>
                        <br/>
                        <div style="font-size: 13px; margin-top: 6px; padding: 6px; background: rgba(128,128,128,0.05); border-radius: 4px; max-height: 100px; overflow-y: auto;">
                            {safe_text}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Failed to fetch stored database list: {e}")
        else:
            st.info("The collection is empty. Run ingestion to load text snippets.")

    # ------------------
    # TAB 3: System Configuration
    # ------------------
    with tab3:
        st.subheader("Active System Configuration Values")
        
        key = config.GEMINI_API_KEY
        obfuscated_key = f"{key[:5]}...{key[-5:]}" if key and len(key) > 10 and key != "mock_key" else "MISSING / MOCK"
        
        st.markdown(f"""
        - **GEMINI_API_KEY**: `{obfuscated_key}`
        - **Embedding Model**: `{config.EMBEDDING_MODEL}`
        - **Generative LLM Model**: `{config.LLM_MODEL}`
        - **Default Chunk Size (Tokens)**: `{config.CHUNK_SIZE}`
        - **Default Chunk Overlap (Tokens)**: `{config.CHUNK_OVERLAP}`
        - **Default Retrieval Top-K**: `{config.TOP_K}`
        - **Default Similarity Threshold**: `{config.SIMILARITY_THRESHOLD}`
        - **Hybrid Search (`ENABLE_HYBRID_SEARCH`)**: `{config.ENABLE_HYBRID_SEARCH}` (RRF k=`{config.HYBRID_RRF_K}`)
        - **Reranking (`ENABLE_RERANKING`)**: `{config.ENABLE_RERANKING}`
        - **IPI Scanner (`ENABLE_IPI_SCANNER`)**: `{config.ENABLE_IPI_SCANNER}`
        - **Chroma Persist Directory**: `{config.CHROMA_PERSIST_DIR}`
        - **Ingest Data Source Directory**: `{config.DATA_DIR}`
        - **Near-Duplicate Filter (`ENABLE_NEAR_DEDUP`)**: `{config.ENABLE_NEAR_DEDUP}`
        - **Query Reformulation (`ENABLE_QUERY_REFORMULATION`)**: `{config.ENABLE_QUERY_REFORMULATION}`
        """)
