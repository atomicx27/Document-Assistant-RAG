import streamlit as st
import os
import shutil
from pathlib import Path

# Set up page configurations
st.set_page_config(
    page_title="Ingest - Document Manager",
    page_icon="📥",
    layout="wide"
)

# Custom fonts and premium cards styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Premium Instructions Cards Styling */
    .guide-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
        gap: 16px;
        margin: 10px 0;
    }
    .guide-card {
        padding: 16px;
        border-radius: 10px;
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.15);
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        transition: transform 0.2s, border-color 0.2s;
    }
    .guide-card:hover {
        transform: translateY(-1px);
        border-color: var(--primary-color);
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    .guide-icon {
        font-size: 24px;
        margin-bottom: 8px;
    }
    .guide-title {
        font-weight: 600;
        font-size: 15px;
        margin-bottom: 6px;
        color: var(--text-color);
    }
    .guide-desc {
        font-size: 13px;
        color: rgba(128, 128, 128, 0.85);
        line-height: 1.45;
    }
</style>
""", unsafe_allow_html=True)

st.title("📥 Ingest Document Store")

# Ingestion config folders
try:
    from src import config
    from src.ingest import ingest_pipeline
    from src.retriever import DocumentRetriever
    setup_successful = True
except Exception as e:
    setup_successful = False
    setup_error = e

if setup_successful:
    # Beautiful Ingestion Guide Expander
    with st.expander("📖 Ingestion Instructions & Operations Guide", expanded=True):
        st.markdown("""
        <div class="guide-grid">
            <div class="guide-card">
                <div class="guide-icon">📥</div>
                <div class="guide-title">Adding New Documents</div>
                <div class="guide-desc">
                    1. Drag and drop your files (<b>.txt, .md, .pdf</b>) into the uploader panel below.<br>
                    2. Click the <b>Ingest & Index Documents</b> button to run splitting and generate embeddings.
                </div>
            </div>
            <div class="guide-card">
                <div class="guide-icon">🔄</div>
                <div class="guide-title">Updating & Appending</div>
                <div class="guide-desc">
                    You can add new files or updated manuals at any time. When you re-run ingestion, the system embeds and appends the new chunks to the active collection.
                </div>
            </div>
            <div class="guide-card">
                <div class="guide-icon">🗑️</div>
                <div class="guide-title">Clearing / Rebuilding</div>
                <div class="guide-desc">
                    To completely reset the RAG database, click <b>Clear Vector Database</b>. This deletes all persisted vectors so you can index a fresh set of documents.
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

if not setup_successful:
    st.error("⚠️ Setup Configuration Error")
    st.markdown(f"**Failed to import ingestion modules:**\n```\n{setup_error}\n```")
else:
    # Sidebar stats
    st.sidebar.header("📊 Current Stats")
    retriever = DocumentRetriever()
    current_count = retriever.get_collection_size()
    st.sidebar.metric("Persisted Chunks", f"{current_count} chunks")
    
    col_left, col_right = st.columns([1, 1])
    
    with col_left:
        st.subheader("📁 Upload New Files")
        uploaded_files = st.file_uploader(
            "Upload files to ingest (.txt, .md, .pdf)",
            type=["txt", "md", "pdf"],
            accept_multiple_files=True
        )
        
        if uploaded_files:
            # Ensure data folder exists
            os.makedirs(config.DATA_DIR, exist_ok=True)
            saved_count = 0
            
            for file in uploaded_files:
                target_path = Path(config.DATA_DIR) / file.name
                # Save uploaded file contents
                with open(target_path, "wb") as f:
                    f.write(file.getbuffer())
                saved_count += 1
                
            st.success(f"Successfully saved {saved_count} files to data folder: `{config.DATA_DIR}`")
            
        st.markdown("---")
        st.subheader("⚙️ Processing Settings")
        
        with st.container(border=True):
            chunk_size = st.slider(
                "Chunk Size (Tokens)", 
                min_value=100, 
                max_value=2000, 
                value=int(config.CHUNK_SIZE), 
                step=50,
                help="Determines the size of each document snippet in tokens. Smaller chunks capture local facts better, while larger chunks preserve broad context."
            )
            
            # Ensure overlap doesn't exceed chunk size
            max_overlap = min(500, chunk_size - 50)
            chunk_overlap = st.slider(
                "Chunk Overlap (Tokens)", 
                min_value=0, 
                max_value=max_overlap, 
                value=min(int(config.CHUNK_OVERLAP), max_overlap), 
                step=10,
                help="Number of tokens shared between adjacent chunks. Overlap prevents information loss at chunk boundaries."
            )
            
            st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
            
            # Trigger Ingestion
            ingest_clicked = st.button("🚀 Ingest & Index Documents", use_container_width=True, type="primary")
            
        if ingest_clicked:
            progress_bar = st.progress(0, text="Reading and converting documents...")
            
            def update_progress(percent):
                progress_bar.progress(percent, text=f"Embedding and storing chunks... {percent}%")
                
            try:
                with st.spinner("Processing pipeline active..."):
                    embedded, files = ingest_pipeline(
                        data_dir=config.DATA_DIR,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        progress_callback=update_progress
                    )
                
                progress_bar.empty()
                if files > 0:
                    st.balloons()
                    st.success(f"🎉 Ingestion Success! Embedded {embedded} chunks from {files} documents.")
                    st.rerun()
                else:
                    st.warning("No new files found or all files skipped. Ensure supported files exist in the data folder.")
            except Exception as e:
                progress_bar.empty()
                st.error(f"❌ Ingestion failed: {e}")
                
        st.markdown("---")
        st.subheader("🗑️ Reset database Store")
        st.warning("Deletes all indexed document chunks in the active database collection.")
        if st.button("🗑️ Clear Vector Database", use_container_width=True):
            try:
                retriever.vectordb.delete_collection()
                from langchain_community.vectorstores import Chroma
                retriever.vectordb = Chroma(
                    collection_name=config.COLLECTION_NAME,
                    embedding_function=retriever.embeddings,
                    persist_directory=config.CHROMA_PERSIST_DIR
                )
                st.success("Successfully cleared all chunks in database!")
                st.toast("Database cleared successfully!", icon="🗑️")
            except Exception as e:
                st.error(f"Failed to clear database: {e}")
                
    with col_right:
        st.subheader("📄 Available Source Files")
        data_path = Path(config.DATA_DIR)
        
        if not data_path.exists() or not os.listdir(data_path):
            st.info("📂 The data folder is currently empty. Ingest sample documents to get started.")
            st.markdown("""
            **How to get started:**
            1. Drag and drop PDF or text files into the upload box on the left.
            2. Or place documents manually inside the `data/` folder in the project root.
            3. Click the **Ingest & Index Documents** button to embed and persist.
            """)
        else:
            files = [p for p in data_path.glob("*") if p.is_file() and p.suffix.lower() in ['.pdf', '.txt', '.md']]
            
            for file in files:
                file_size_kb = os.path.getsize(file) / 1024.0
                st.markdown(f"**📄 {file.name}** ({file_size_kb:.2f} KB)")
                

