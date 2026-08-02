import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.retriever import DocumentRetriever
import json

def test():
    retriever = DocumentRetriever()
    q = "Does the Hub work without internet access?"
    print(f"Original Query: {q}")
    
    # 1. Similarity with original query
    print("\n--- 1. Results with original query ---")
    results = retriever.vectordb.similarity_search_with_score(q, k=9)
    for doc, dist in results:
        sim = 1.0 / (1.0 + dist)
        print(f"Doc: {doc.metadata.get('source')} | Page: {doc.metadata.get('page')} | Distance: {dist:.4f} | Similarity: {sim:.4f}")
        print(f"Snippet: {doc.page_content[:150].replace(chr(10), ' ')}...")
        print()

    # 2. Similarity with reformulated query
    ref = "hub, internet access, offline functionality, device connectivity, connectivity issues, offline mode, no internet, device functionality"
    print("\n--- 2. Results with reformulated query ---")
    results_ref = retriever.vectordb.similarity_search_with_score(ref, k=9)
    for doc, dist in results_ref:
        sim = 1.0 / (1.0 + dist)
        print(f"Doc: {doc.metadata.get('source')} | Page: {doc.metadata.get('page')} | Distance: {dist:.4f} | Similarity: {sim:.4f}")
        print(f"Snippet: {doc.page_content[:150].replace(chr(10), ' ')}...")
        print()

if __name__ == "__main__":
    test()
