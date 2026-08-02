# LLM Configurations & Parameters

We integrate LLM execution via the LiteLLM library, enabling runtime model switching.

## Supported Model Targets

1. **Gemini 2.0 Flash (`gemini/gemini-2.0-flash`)**:
   * *Provider*: Google AI Studio API.
   * *Parameters*: `temperature=0.0`.
   * *Role*: Primary choice for detailed reasoning and query reformulation.
2. **Groq Llama 3.1 8B (`groq/llama-3.1-8b-instant`)**:
   * *Provider*: Groq API.
   * *Parameters*: `temperature=0.0`.
   * *Role*: Highly recommended fallback for text generation when Gemini keys exceed free tier limits.
3. **Mock Generator (`mock`)**:
   * *Provider*: Local CPU execution.
   * *Role*: Simulates answers directly using retrieved context snippets. Useful for offline demonstrations.

---

## Key Parameter: `temperature=0.0`
We set temperature strictly to `0.0`. In a RAG pipeline, creativity is a liability. Setting temperature to 0 forces the model to choose the most likely token, ensuring deterministic, highly factual answers grounded strictly in the context.
