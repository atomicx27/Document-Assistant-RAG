import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.rag_chain import RAGChain
from src import config

# Initialize chain (runs in Mock Generator mode if no Groq/Gemini key is configured for completions,
# but we have the Groq key active in .env, so it will call Groq!)
chain = RAGChain()

questions = [
    "Who are you?",
    "what can you do for me?",
    "How many days do I have to return an item purchased directly from nimbushome.com?"
]

print("Testing dynamic LLM persona queries:")
for q in questions:
    print(f"\nQuery: {q}")
    result = chain.run(query=q, model="groq/llama-3.1-8b-instant")
    print(f"Answer: {result['answer']}")
    print(f"Sources citation list size: {len(result['sources'])}")
