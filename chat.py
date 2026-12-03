import html
import streamlit as st
import time
import requests
from src import config

@st.cache_data(ttl=3600)
def get_available_models():
    models = {"Mock Local Generator": "mock"}
    
    if config.GEMINI_API_KEY and config.GEMINI_API_KEY != "mock_key":
        try:
            import google.generativeai as genai
            genai.configure(api_key=config.GEMINI_API_KEY)
            for m in genai.list_models():
                if 'generateContent' in m.supported_generation_methods:
                    name = m.name.replace('models/', '')
                    models[f"Gemini: {name}"] = f"gemini/{name}"
        except Exception:
            pass
            
    if config.GROQ_API_KEY:
        try:
            headers = {"Authorization": f"Bearer {config.GROQ_API_KEY}"}
            resp = requests.get("https://api.groq.com/openai/v1/models", headers=headers, timeout=5)
            if resp.status_code == 200:
                for m in resp.json().get("data", []):
                    models[f"Groq: {m['id']}"] = f"groq/{m['id']}"
        except Exception:
            pass
            
    if len(models) == 1:
        # Fallback if APIs fail or keys are missing
        models = {
            "Gemini 2.0 Flash (Fallback)": "gemini/gemini-2.0-flash",
            "Groq Llama 3.1 8B (Fallback)": "groq/llama-3.1-8b-instant",
            "Mock Local Generator": "mock"
        }
    return models


# Set up page configurations
st.set_page_config(
    page_title="Chat - Q&A Assistant",
    page_icon="💬",
    layout="wide"
)

# Inject design style matching main app
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    .citation-container {
        padding: 12px 18px;
        margin: 8px 0;
        border-radius: 10px;
        background-color: var(--secondary-background-color);
        border-left: 4px solid var(--primary-color);
        font-size: 14px;
        opacity: 0.95;
    }
    .citation-header {
        font-weight: 600;
        margin-bottom: 6px;
        color: var(--primary-color);
    }
    .citation-score {
        float: right;
        font-size: 12px;
        padding: 2px 6px;
        border-radius: 4px;
        background: rgba(128, 128, 128, 0.15);
    }
    
    /* Premium Instructions Cards Styling */
    .guide-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
        gap: 16px;
        margin: 24px 0;
    }
    .guide-card {
        padding: 20px;
        border-radius: 12px;
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.15);
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        transition: transform 0.2s, border-color 0.2s;
    }
    .guide-card:hover {
        transform: translateY(-2px);
        border-color: var(--primary-color);
        box-shadow: 0 6px 12px rgba(0,0,0,0.1);
    }
    .guide-icon {
        font-size: 30px;
        margin-bottom: 12px;
    }
    .guide-title {
        font-weight: 600;
        font-size: 16px;
        margin-bottom: 8px;
        color: var(--text-color);
    }
    .guide-desc {
        font-size: 13.5px;
        color: rgba(128, 128, 128, 0.85);
        line-height: 1.5;
    }
    .hero-subtitle {
        font-size: 16px;
        opacity: 0.85;
        margin-bottom: 24px;
    }
</style>
""", unsafe_allow_html=True)


def show_chat():
    st.title("💬 Document Q&A Chat")
    
    # Initialize RAG chain dynamically (catches missing API keys cleanly)
    try:
        from src.rag_chain import RAGChain
        if 'rag_chain' not in st.session_state:
            st.session_state.rag_chain = RAGChain()
        rag_chain = st.session_state.rag_chain
        setup_successful = True
    except Exception as e:
        setup_successful = False
        setup_error = e
    
    # Check database state
    if setup_successful:
        try:
            db_size = rag_chain.retriever.get_collection_size()
        except Exception:
            db_size = 0
    else:
        db_size = 0
    
    # Sidebar Settings
    st.sidebar.header("🛠️ Retrieval Settings")
    top_k = st.sidebar.slider("Top K Chunks", min_value=1, max_value=8, value=3)
    threshold = st.sidebar.slider("Similarity Threshold", min_value=0.0, max_value=1.0, value=0.4, step=0.05)
    use_hybrid = st.sidebar.toggle("Hybrid Search (Vector + BM25)", value=config.ENABLE_HYBRID_SEARCH)
    available_sources = rag_chain.retriever.get_available_sources() if setup_successful and db_size > 0 else []
    source_filter = st.sidebar.multiselect(
        "Filter by Source Documents",
        options=available_sources,
        default=[],
        help="Leave empty to search across all indexed documents."
    )
    
    # Model Settings
    st.sidebar.markdown("---")
    st.sidebar.header("🤖 Model Settings")
    model_options = get_available_models()
    
    # Auto-detect default index for config.LLM_MODEL or Gemini Flash
    model_values = list(model_options.values())
    default_index = 0
    if config.LLM_MODEL in model_values:
        default_index = model_values.index(config.LLM_MODEL)
    elif "gemini/gemini-2.0-flash" in model_values:
        default_index = model_values.index("gemini/gemini-2.0-flash")
    elif "gemini/gemini-1.5-flash" in model_values:
        default_index = model_values.index("gemini/gemini-1.5-flash")
        
    selected_model_label = st.sidebar.selectbox(
        "Select LLM Model",
        options=list(model_options.keys()),
        index=default_index
    )
    selected_model = model_options[selected_model_label]
    
    st.sidebar.markdown("---")
    if st.sidebar.button("🧹 Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.history = []
        st.session_state.pop("pending_query", None)
        st.rerun()
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    <div style="font-size: 12px; opacity: 0.6; text-align: center; margin-top: 20px;">
        ACME Document Q&A Assistant • v1.2
    </div>
    """, unsafe_allow_html=True)
    
    # Welcome/Guide panel if errors exist
    if not setup_successful:
        st.error("⚠️ System Configuration Error")
        st.markdown(f"""
        **Failed to initialize RAG Chain:**
        ```
        {setup_error}
        ```
        
        Please verify that your `.env` file is created and contains a valid `GEMINI_API_KEY`. 
        Refer to the main Home page or `README.md` for setup instructions.
        """)
    elif db_size == 0:
        st.warning("⚠️ No documents indexed yet!")
        st.markdown("""
        The vector database is currently empty.
        
        Please go to the **📥 Document Ingest** page to load and index documents (e.g. employee handbook, company policy, etc.) before asking questions.
        """)
    else:
        # Initialize message log
        if 'messages' not in st.session_state:
            st.session_state.messages = []
        if 'history' not in st.session_state:
            st.session_state.history = []
    
        # Empty State: show guidance and example question chips
        if not st.session_state.messages and not st.session_state.get("pending_query"):
            st.markdown("### 👋 Welcome to the ACME Q&A Assistant!")
            st.markdown(
                "<div class='hero-subtitle'>Ask any questions regarding company policies, guidelines, "
                "product catalogs, or hardware user manuals. Let's see how you can get started:</div>", 
                unsafe_allow_html=True
            )
            
            # Interactive Premium Guide Cards
            st.markdown("""
            <div class="guide-grid">
                <div class="guide-card">
                    <div class="guide-icon">📥</div>
                    <div class="guide-title">1. Index Documents</div>
                    <div class="guide-desc">Navigate to the <b>Ingest</b> page to upload guides or manuals. The system splits, embeds, and indexes them into the database automatically.</div>
                </div>
                <div class="guide-card">
                    <div class="guide-icon">🔍</div>
                    <div class="guide-title">2. Grounded Answers</div>
                    <div class="guide-desc">Submit questions below. Hybrid retrieval pulls matching context chunks and cites references (source document and page) in its reply.</div>
                </div>
                <div class="guide-card">
                    <div class="guide-icon">🛡️</div>
                    <div class="guide-title">3. Safety Guardrails</div>
                    <div class="guide-desc">Equipped with prompt injection defenses, XML context isolation, and leakage filters to ensure safe, reliable generation.</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("<h4 style='margin-top: 30px;'>💡 Suggested questions to try:</h4>", unsafe_allow_html=True)
            
            suggestions = [
                "What is the Nimbus Home Hub?",
                "Does the Hub work without internet access?",
                "What is the return window for standard items?",
                "What does a solid orange status light indicate?"
            ]
            
            # Grid of suggestion buttons
            cols = st.columns(2)
            for i, sug in enumerate(suggestions):
                with cols[i % 2]:
                    if st.button(sug, use_container_width=True):
                        st.session_state.pending_query = sug
                        st.rerun()
    
        # Display chat log
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("sources"):
                    with st.expander("📚 View Document Citations"):
                        for src in msg["sources"]:
                            safe_source = html.escape(str(src["source"]))
                            safe_snippet = html.escape(str(src["snippet"]))
                            section_badge = f" • {html.escape(str(src['section']))}" if src.get("section") else ""
                            st.markdown(f"""
                            <div class="citation-container">
                                <span class="citation-score">Relevance: {src['score']:.3f}</span>
                                <div class="citation-header">📄 {safe_source} (Page {src['page']}{section_badge})</div>
                                <i>"{safe_snippet}"</i>
                            </div>
                            """, unsafe_allow_html=True)
    
        # Chat Input Box or Pending Suggested Question
        typed_query = st.chat_input("Ask a question about ACME documents...")
        user_query = typed_query or st.session_state.pop("pending_query", None)

        if user_query:
            st.session_state.messages.append({"role": "user", "content": user_query})
            with st.chat_message("user"):
                st.markdown(user_query)
    
            with st.chat_message("assistant"):
                try:
                    from src.guardrails import check_output_guardrails
                    stream_res = rag_chain.run_stream(
                        query=user_query,
                        history=st.session_state.history,
                        top_k=top_k,
                        similarity_threshold=threshold,
                        model=selected_model,
                        use_hybrid=use_hybrid,
                        source_filter=source_filter or None,
                    )

                    if stream_res.get("ipi_flags"):
                        st.caption("🛡️ Suspicious embedded instructions in retrieved context were neutralized.")

                    stream_placeholder = st.empty()
                    answer = stream_placeholder.write_stream(stream_res["token_stream"])

                    is_safe_output, output_fallback_msg = check_output_guardrails(answer)
                    if not is_safe_output:
                        answer = output_fallback_msg
                        stream_placeholder.markdown(answer)

                    refusal_text = "I could not find this information in the available documents."
                    is_refusal = (
                        stream_res.get("is_refusal", False)
                        or refusal_text.lower() in answer.lower()
                        or answer == refusal_text
                    )
                    sources = stream_res.get("sources", [])

                    if sources and not is_refusal:
                        with st.expander("📚 View Document Citations"):
                            for src in sources:
                                safe_source = html.escape(str(src["source"]))
                                safe_snippet = html.escape(str(src["snippet"]))
                                section_badge = f" • {html.escape(str(src['section']))}" if src.get("section") else ""
                                st.markdown(f"""
                                <div class="citation-container">
                                    <span class="citation-score">Relevance: {src['score']:.3f}</span>
                                    <div class="citation-header">📄 {safe_source} (Page {src['page']}{section_badge})</div>
                                    <i>"{safe_snippet}"</i>
                                </div>
                                """, unsafe_allow_html=True)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": [] if is_refusal else sources
                    })

                    if not is_refusal:
                        st.session_state.history.append((user_query, answer))

                except Exception as e:
                    st.error(f"❌ Error executing RAG chain: {e}")



# Configure dynamic navigation to ensure beautiful capital letters and emojis in the sidebar
chat_page = st.Page(show_chat, title="Chat", icon="💬", default=True)
ingest_page = st.Page("pages/2_📥_Ingest.py", title="Ingest", icon="📥")
debug_page = st.Page("pages/3_🔍_Debug.py", title="Debug", icon="🔍")

pg = st.navigation([chat_page, ingest_page, debug_page])
pg.run()
