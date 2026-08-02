import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.retriever import DocumentRetriever
import json

def test():
    retriever = DocumentRetriever()
    queries = [
        "What is the Nimbus Home Hub?",
        "Does the Hub work without internet access?",
        "How many devices can I connect?",
        "Is a subscription required?"
    ]
    
    for q in queries:
        print(f"\n======================================")
        print(f"Query: {q}")
        print(f"======================================")
        
        # Original query similarity search
        results = retriever.vectordb.similarity_search_with_score(q, k=3)
        for doc, dist in results:
            sim = 1.0 / (1.0 + dist)
            print(f"- Doc: {doc.metadata.get('source')} | Similarity: {sim:.4f}")
            print(f"  Snippet: {doc.page_content[:150].replace(chr(10), ' ')}...")

if __name__ == "__main__":
    test()
