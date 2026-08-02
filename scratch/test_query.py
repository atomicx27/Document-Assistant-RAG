import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.rag_chain import RAGChain
import json

def test():
    chain = RAGChain()
    
    # Test query 1
    q1 = "What is the Nimbus Home Hub?"
    print(f"Query: {q1}")
    res1 = chain.run(q1)
    print("Answer:")
    print(res1["answer"])
    print("Sources:")
    print(json.dumps(res1["sources"], indent=2))
    print("-" * 50)
    
    # Test query 2
    q2 = "Does the Hub work without internet access?"
    print(f"Query: {q2}")
    res2 = chain.run(q2)
    print("Answer:")
    print(res2["answer"])
    print("Sources:")
    print(json.dumps(res2["sources"], indent=2))
    print("-" * 50)

if __name__ == "__main__":
    test()
