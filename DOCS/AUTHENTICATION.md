# Authentication & Key Security

This application uses API-key based authentication configured locally.

## Key Configuration
API keys are loaded at runtime from `.env` inside the project root:
```env
GEMINI_API_KEY=AQ.Ab8RN6Jnd4...
GROQ_API_KEY=gsk_ShbRq...
```

---

## Security Safeguards
1. **Never Hardcode Keys**: The repository excludes `.env` inside `.gitignore` to prevent committing secrets to GitHub.
2. **In-Memory Routing**: Credentials are read into memory at startup via `dotenv` and passed directly to LiteLLM's `api_key` parameter.
3. **Graceful Fallbacks**: If keys are missing or invalid, the system redirects to local mock embedding generators instead of crashing, ensuring full offline functionality.
