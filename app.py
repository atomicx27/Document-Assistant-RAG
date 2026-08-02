import streamlit as st
from pathlib import Path

# Set up page configurations
st.set_page_config(
    page_title="ACME RAG Q&A Assistant",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS for design aesthetics (respecting native theme variables)
st.markdown("""
<style>
    /* Import modern Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    /* Apply Font Family globally */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Styling for visual cards */
    .metric-card {
        padding: 24px;
        border-radius: 16px;
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.15);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        text-align: center;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-4px);
        border-color: var(--primary-color);
    }
    .metric-title {
        font-size: 14px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        opacity: 0.7;
        margin-bottom: 8px;
    }
    .metric-value {
        font-size: 36px;
        font-weight: 800;
        color: var(--primary-color);
    }
    
    /* Custom hero header block */
    .hero-container {
        padding: 48px;
        border-radius: 24px;
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.1) 0%, rgba(168, 85, 247, 0.1) 100%);
        border: 1.5px solid rgba(99, 102, 241, 0.2);
        margin-bottom: 32px;
        text-align: center;
    }
    .hero-title {
        font-size: 42px;
        font-weight: 800;
        margin-bottom: 12px;
    }
    .hero-subtitle {
        font-size: 18px;
        opacity: 0.8;
        max-width: 600px;
        margin: 0 auto;
    }
</style>
""", unsafe_allow_html=True)

# Main Hero Header
st.markdown("""
<div class="hero-container">
    <div class="hero-title">🤖 ACME Document Q&A Assistant</div>
    <div class="hero-subtitle">
        A production-grade RAG pipeline featuring parallel file extraction, text normalization, exact and near-duplicate deduplication, and automated evaluation metrics.
    </div>
</div>
""", unsafe_allow_html=True)

# Quick stats layout
st.subheader("📊 System Snapshot")

# Dynamically count database size if possible
try:
    from src.retriever import DocumentRetriever
    retriever = DocumentRetriever()
    total_chunks = retriever.get_collection_size()
except Exception:
    total_chunks = 0

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Vector DB Count</div>
        <div class="metric-value">{total_chunks} Chunks</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    # Count input files in data/
    data_dir = Path("data")
    file_count = 0
    if data_dir.exists():
        file_count = len([p for p in data_dir.glob("*") if p.is_file() and p.suffix.lower() in ['.pdf', '.txt', '.md']])
    
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Source Documents</div>
        <div class="metric-value">{file_count} Files</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    # Load evaluation scores if they exist
    eval_file = Path("evaluation_results.json")
    score_str = "N/A"
    if eval_file.exists():
        try:
            with open(eval_file, "r") as f:
                eval_data = json.load(f)
                score_str = f"{eval_data['summary']['answer_correctness_percent']}%"
        except Exception:
            pass
            
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Evaluation Grounding</div>
        <div class="metric-value">{score_str} Correct</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# Details section
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("💡 Key Features")
    st.markdown("""
    - **Modular RAG Chain**: Robust decoupling of preprocessors, retriever pipelines, LLM prompts, and loaders.
    - **Dynamic Query Reformulation**: Translates user questions to optimize retrieval accuracy automatically.
    - **Dual Deduplication**: Leverages content hashing (SHA256) for exact match suppression, and set Jaccard overlaps for near-duplicate protection.
    - **Evaluation Suite**: Runs automated checks covering correctness and hallucination detection with LLM judges.
    - **Flexible Styling**: Beautiful responsive cards adapting seamlessly to your choice of Light or Dark mode.
    """)

with col_right:
    st.subheader("🚀 Quick Action Links")
    st.info("👈 Use the left sidebar to navigate between sections:")
    
    st.markdown("""
    1. **💬 Chat Interface**: Submit questions, explore source chunk details, see relevance metrics, and test follow-ups.
    2. **📥 Document Ingestion**: Upload new PDFs or Markdown notes, edit parameters, and trigger parallel embeds.
    3. **🔍 Debug & Diagnostics**: Inspect stored vectors, query raw documents, look at reformulations, or check API connection states.
    """)
