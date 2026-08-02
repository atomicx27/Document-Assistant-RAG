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
</style>
""", unsafe_allow_html=True)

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

# Model Settings
st.sidebar.markdown("---")
st.sidebar.header("🤖 Model Settings")
model_options = get_available_models()
selected_model_label = st.sidebar.selectbox(
    "Select LLM Model",
    options=list(model_options.keys()),
    index=0
)
selected_model = model_options[selected_model_label]

st.sidebar.markdown("---")
if st.sidebar.button("🧹 Clear Chat History"):
    st.session_state.messages = []
    st.session_state.history = []
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.subheader("ℹ️ How to Use")
st.sidebar.markdown("""
- **Ask Questions**: Type your queries in the chat input below.
- **Model Usage**: Gemini is used for document embedding and LLM retrieval. Groq, if configured, is only used for fast LLM retrieval.
- **Dynamic Model Selection**: Select your preferred model from the dropdown above. Models are fetched dynamically based on your API keys.
- **Ingestion**: If the database is empty, go to the **📥 Document Ingest** page to upload files.
""")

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
    if not st.session_state.messages:
        st.markdown("""
        ### 👋 Welcome to the ACME Q&A Assistant!
        Ask any question based on the corporate policy documents, employee handbook, or catalog.
        
        **Suggested questions to try:**
        """)
        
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
                    # Simulate user message submission
                    st.session_state.messages.append({"role": "user", "content": sug})
                    st.rerun()

    # Display chat log
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            # Display source citations if assistant output has them
            if msg["role"] == "assistant" and "sources" in msg and msg["sources"]:
                with st.expander("📚 View Document Citations"):
                    for src in msg["sources"]:
                        st.markdown(f"""
                        <div class="citation-container">
                            <span class="citation-score">Relevance: {src['score']:.3f}</span>
                            <div class="citation-header">📄 {src['source']} (Page {src['page']})</div>
                            <i>"{src['snippet']}"</i>
                        </div>
                        """, unsafe_allow_html=True)

    # Chat Input Box
    if user_query := st.chat_input("Ask a question about ACME documents..."):
        # Display user bubble
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        # Generate Assistant response
        with st.chat_message("assistant"):
            with st.spinner("Searching documents & generating answer..."):
                start_time = time.time()
                # Run the chain using config parameters
                try:
                    result = rag_chain.run(
                        query=user_query,
                        history=st.session_state.history,
                        top_k=top_k,
                        similarity_threshold=threshold,
                        model=selected_model
                    )
                    
                    elapsed = time.time() - start_time
                    answer = result["answer"]
                    sources = result["sources"]
                    is_refusal = result["is_refusal"]
                    
                    # Display response text
                    st.markdown(answer)
                    
                    # Render citations
                    if sources and not is_refusal:
                        with st.expander("📚 View Document Citations"):
                            for src in sources:
                                st.markdown(f"""
                                <div class="citation-container">
                                    <span class="citation-score">Relevance: {src['score']:.3f}</span>
                                    <div class="citation-header">📄 {src['source']} (Page {src['page']})</div>
                                    <i>"{src['snippet']}"</i>
                                </div>
                                """, unsafe_allow_html=True)
                                
                    # Save to state message logs
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })
                    
                    # Save to memory tuple (only if not a query failure/refusal to avoid polluting history)
                    if not is_refusal:
                        st.session_state.history.append((user_query, answer))
                        
                except Exception as e:
                    st.error(f"❌ Error executing RAG chain: {e}")
