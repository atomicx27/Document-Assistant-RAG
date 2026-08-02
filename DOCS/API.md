# API Integration Guide

This guide details our API integrations via the LiteLLM library.

## 1. Google Gemini Embeddings API
* **Endpoint**: `https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents`
* **Request Structure**:
  ```json
  {
    "requests": [
      {
        "model": "models/gemini-embedding-001",
        "content": { "parts": [ { "text": "chunk text here..." } ] }
      }
    ]
  }
  ```
* **Response**: Returns a 3072-dimensional vector float array.

---

## 2. Groq Llama Chat Completions API
* **Endpoint**: `https://api.groq.com/openai/v1/chat/completions`
* **Request Structure**:
  ```json
  {
    "model": "llama-3.1-8b-instant",
    "messages": [
      { "role": "system", "content": "system prompt here" },
      { "role": "user", "content": "context + question" }
    ],
    "temperature": 0.0
  }
  ```
