import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import os
from langchain_community.vectorstores import Chroma
from src import config

# We need to use the exact same embedding class as the retriever to load the collection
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

print("Connecting to ChromaDB at:", config.CHROMA_PERSIST_DIR)
vectordb = Chroma(
    collection_name=config.COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=config.CHROMA_PERSIST_DIR
)

try:
    count = vectordb._collection.count()
    print(f"Total chunks in collection: {count}")
    
    if count > 0:
        print("\nStored Chunks Details:")
        # Fetch all items in the collection
        data = vectordb._collection.get(include=["metadatas", "documents"])
        
        # Aggregate unique sources
        sources = set()
        for meta in data["metadatas"]:
            sources.add(meta.get("source", "unknown"))
            
        print("Unique documents indexed:")
        for src in sorted(sources):
            print(f"- {src}")
            
        print("\nSample of chunk records:")
        for idx, (doc, meta) in enumerate(zip(data["documents"][:5], data["metadatas"][:5])):
            src = meta.get("source", "unknown")
            page = meta.get("page", "N/A")
            snippet = doc.replace('\n', ' ')[:100]
            print(f"{idx+1}. [{src} (Page {page})]: {snippet}...")
            
        if len(data["documents"]) > 5:
            print(f"... and {len(data['documents']) - 5} more chunks.")
    else:
        print("The vector database is currently empty.")
except Exception as e:
    print("Error querying database:", e)
