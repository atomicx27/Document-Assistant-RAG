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
    from src.ingest import ingest_pipeline, delete_document_from_store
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
                <div class="guide-title">Incremental Updates</div>
                <div class="guide-desc">
                    Add new files or updated manuals at any time. Unchanged chunks are skipped automatically so re-indexing is fast and idempotent.
                </div>
            </div>
            <div class="guide-card">
                <div class="guide-icon">🗑️</div>
                <div class="guide-title">Deleting / Rebuilding</div>
                <div class="guide-desc">
                    Remove individual source documents from the list on the right, or click <b>Clear Vector Database</b> to reset the entire collection.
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
            "Upload files to ingest (.txt, .md, .pdf, .docx, .csv, .html)",
            type=["txt", "md", "pdf", "docx", "csv", "html", "htm"],
            accept_multiple_files=True
        )
        
        if uploaded_files:
            os.makedirs(config.DATA_DIR, exist_ok=True)
            saved_count = 0
            
            for file in uploaded_files:
                safe_name = Path(file.name).name
                target_path = Path(config.DATA_DIR) / safe_name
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
            
            max_overlap = min(500, chunk_size - 50)
            chunk_overlap = st.slider(
                "Chunk Overlap (Tokens)", 
                min_value=0, 
                max_value=max_overlap, 
                value=min(int(config.CHUNK_OVERLAP), max_overlap), 
                step=10,
                help="Number of tokens shared between adjacent chunks. Overlap prevents information loss at chunk boundaries."
            )

            force_reindex = st.checkbox(
                "Force full re-index (re-embed existing chunks)",
                value=False
            )
            
            st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
            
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
                        progress_callback=update_progress,
                        force_reindex=force_reindex
                    )
                
                progress_bar.empty()
                st.session_state.pop("rag_chain", None)
                if files > 0:
                    st.balloons()
                    st.success(f"🎉 Ingestion Success! Embedded {embedded} new chunks across {files} document sections.")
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
                from langchain_chroma import Chroma
                retriever.vectordb = Chroma(
                    collection_name=config.COLLECTION_NAME,
                    embedding_function=retriever.embeddings,
                    persist_directory=config.CHROMA_PERSIST_DIR
                )
                st.session_state.pop("rag_chain", None)
                st.toast("Database cleared successfully!", icon="🗑️")
                st.rerun()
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
            files = sorted(
                [p for p in data_path.glob("*") if p.is_file() and p.suffix.lower() in ['.pdf', '.txt', '.md', '.docx', '.csv', '.html', '.htm']],
                key=lambda p: p.name
            )
            
            for file in files:
                file_size_kb = os.path.getsize(file) / 1024.0
                f_col1, f_col2 = st.columns([5, 1])
                with f_col1:
                    st.markdown(f"**📄 {file.name}** ({file_size_kb:.2f} KB)")
                with f_col2:
                    if st.button("🗑️", key=f"del_{file.name}", help=f"Delete {file.name} from disk & index"):
                        deleted_chunks = delete_document_from_store(file.name)
                        try:
                            file.unlink()
                        except Exception as del_err:
                            st.error(f"Failed to delete file {file.name}: {del_err}")
                        st.session_state.pop("rag_chain", None)
                        st.toast(f"Removed {file.name} ({deleted_chunks} chunks)", icon="🗑️")
                        st.rerun()
                

