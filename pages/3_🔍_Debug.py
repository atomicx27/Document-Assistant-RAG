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
    setup_successful = True
except Exception as e:
    setup_successful = False
    setup_error = e

if not setup_successful:
    st.error("⚠️ Config setup error")
    st.markdown(f"**Failed to load modules:**\n```\n{setup_error}\n```")
else:
    tab1, tab2, tab3 = st.tabs(["🚀 Query Debugger", "📦 Collection Inspector", "⚙️ System Configuration"])
    
    # Initialize RAGChain
    rag_chain = RAGChain()
    
    # ------------------
    # TAB 1: Query Debugger
    # ------------------
    with tab1:
        st.subheader("Interactive Query Step-by-Step Execution")
        test_query = st.text_input("Enter a query to inspect RAG pipeline internals:", value="Does the Hub work without internet access?")
        
        if st.button("Inspect Pipeline Flow"):
            # Step 1: Reformulate
            search_query = rag_chain.reformulate_query(test_query)
            
            st.markdown("### 1. Query Reformulation Phase")
            st.markdown(f"""
            - **User Query**: `{test_query}`
            - **Optimized Keyword Vector Query**: `{search_query}`
            """)
            
            # Step 2: Retrieve Chunks
            st.markdown("### 2. Retrieval & Score Calculations")
            
            # Fetch results directly from vectordb with similarity distance mapping
            results = rag_chain.retriever.vectordb.similarity_search_with_score(search_query, k=config.TOP_K)
            
            if not results:
                st.info("No documents returned from collection (database empty).")
            else:
                for idx, (doc, distance) in enumerate(results):
                    similarity = 1.0 / (1.0 + distance)
                    passed = similarity >= config.SIMILARITY_THRESHOLD
                    badge_class = "pass-badge" if passed else "fail-badge"
                    badge_text = "PASS" if passed else "FILTERED"
                    
                    st.markdown(f"""
                    <div class="debug-box">
                        <strong>Chunk #{idx+1} from {doc.metadata.get('source')} (Page {doc.metadata.get('page')})</strong>
                        <span class="badge {badge_class}">{badge_text}</span>
                        <br/>
                        <code style="font-size: 12px;">Distance: {distance:.4f} | Similarity: {similarity:.4f} | Threshold: {config.SIMILARITY_THRESHOLD}</code>
                        <div style="margin-top: 8px; font-size: 14px; padding: 8px; background: rgba(0,0,0,0.15); border-radius: 4px;">
                            {doc.page_content}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            
            # Step 3: Prompt preview
            st.markdown("### 3. Prompt Construction & Grounding Instructions")
            passed_chunks = [
                {
                    "page_content": doc.page_content,
                    "metadata": doc.metadata,
                    "similarity": 1.0 / (1.0 + distance)
                }
                for doc, distance in results if (1.0 / (1.0 + distance)) >= config.SIMILARITY_THRESHOLD
            ]
            
            if not passed_chunks:
                st.warning("No chunks passed the similarity filter. The generator will trigger an automatic refusal.")
            else:
                context_str = rag_chain.generator.format_context(passed_chunks)
                st.text_area("Formulated Context Blocks sent to System Prompt:", value=context_str, height=200, disabled=True)
                
    # ------------------
    # TAB 2: Collection Inspector
    # ------------------
    with tab2:
        st.subheader("Vector Store Content Explorer")
        count = rag_chain.retriever.get_collection_size()
        st.markdown(f"Total stored vector nodes in collection: `{count}`")
        
        if count > 0:
            try:
                # Retrieve all documents inside collection (up to 100 max)
                collection_data = rag_chain.retriever.vectordb._collection.get(
                    limit=100, 
                    include=["metadatas", "documents"]
                )
                
                doc_list = collection_data["documents"]
                meta_list = collection_data["metadatas"]
                id_list = collection_data["ids"]
                
                for idx, (doc_text, meta, cid) in enumerate(zip(doc_list, meta_list, id_list)):
                    st.markdown(f"""
                    <div class="debug-box">
                        <strong>Node ID:</strong> <code style="font-size:11px;">{cid}</code> | 
                        <strong>Source:</strong> <code>{meta.get('source')}</code> | 
                        <strong>Page:</strong> <code>{meta.get('page')}</code>
                        <br/>
                        <div style="font-size: 13px; margin-top: 6px; padding: 6px; background: rgba(128,128,128,0.05); border-radius: 4px; max-height: 100px; overflow-y: auto;">
                            {doc_text}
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
        
        # Obfuscate API key
        key = config.GEMINI_API_KEY
        obfuscated_key = f"{key[:5]}...{key[-5:]}" if key and len(key) > 10 else "MISSING"
        
        st.markdown(f"""
        - **GEMINI_API_KEY**: `{obfuscated_key}`
        - **Embedding Model**: `{config.EMBEDDING_MODEL}`
        - **Generative LLM Model**: `{config.LLM_MODEL}`
        - **Default Chunk Size (Tokens)**: `{config.CHUNK_SIZE}`
        - **Default Chunk Overlap (Tokens)**: `{config.CHUNK_OVERLAP}`
        - **Default Retrieval Top-K**: `{config.TOP_K}`
        - **Default Similarity Threshold**: `{config.SIMILARITY_THRESHOLD}`
        - **Chroma Persist Directory**: `{config.CHROMA_PERSIST_DIR}`
        - **Ingest Data Source Directory**: `{config.DATA_DIR}`
        - **Near-Duplicate Filter (`ENABLE_NEAR_DEDUP`)**: `{config.ENABLE_NEAR_DEDUP}`
        - **Query Reformulation (`ENABLE_QUERY_REFORMULATION`)**: `{config.ENABLE_QUERY_REFORMULATION}`
        """)
