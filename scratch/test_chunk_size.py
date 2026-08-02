import sys
import shutil
import os
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.ingest import ingest_pipeline
from src import config
from langchain_community.vectorstores import Chroma

def test_chunk_size(chunk_size, chunk_overlap):
    base_dir = Path(__file__).resolve().parent.parent
    temp_db_dir = base_dir / f"chroma_db_temp_{chunk_size}"
    
    # Clean temp db if it exists
    if temp_db_dir.exists():
        try:
            shutil.rmtree(temp_db_dir)
        except Exception:
            pass
        
    print(f"\n======================================")
    print(f"Testing CHUNK_SIZE={chunk_size}, OVERLAP={chunk_overlap}")
    print(f"======================================")
    
    # Save original persist dir
    orig_persist_dir = config.CHROMA_PERSIST_DIR
    config.CHROMA_PERSIST_DIR = str(temp_db_dir)
    
    try:
        # Run ingestion
        embedded, files = ingest_pipeline(
            data_dir=config.DATA_DIR,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        print(f"Ingested {files} files, generated {embedded} chunks.")
        
        # Load vectordb
        if config.IS_MOCK_EMBEDDINGS:
            class MockEmbeddings:
                def __init__(self, model, google_api_key):
                    self.dim = 3072 if "gemini-embedding" in model else 768
                def embed_documents(self, texts):
                    return [[0.1] * self.dim for _ in texts]
                def embed_query(self, text):
                    return [0.1] * self.dim
            embeddings = MockEmbeddings(model=config.EMBEDDING_MODEL, google_api_key=config.GEMINI_API_KEY)
        else:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            embeddings = GoogleGenerativeAIEmbeddings(
                model=config.EMBEDDING_MODEL,
                google_api_key=config.GEMINI_API_KEY
            )
            
        vectordb = Chroma(
            collection_name=config.COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=config.CHROMA_PERSIST_DIR
        )
        
        # Query 1
        q = "Does the Hub work without internet access?"
        print(f"\nQuerying: '{q}'")
        results = vectordb.similarity_search_with_score(q, k=4)
        for doc, dist in results:
            sim = 1.0 / (1.0 + dist)
            print(f"- Doc: {doc.metadata.get('source')} | Similarity: {sim:.4f}")
            print(f"  Content snippet: {doc.page_content[:150].replace(chr(10), ' ')}...")
        
        # Release database locks
        vectordb.delete_collection()
            
    finally:
        # Restore original persist dir and clean up
        config.CHROMA_PERSIST_DIR = orig_persist_dir
        if temp_db_dir.exists():
            try:
                shutil.rmtree(temp_db_dir)
            except Exception as e:
                pass



if __name__ == "__main__":
    # Test a few configurations
    test_chunk_size(500, 50)
    test_chunk_size(200, 20)
    test_chunk_size(150, 15)
