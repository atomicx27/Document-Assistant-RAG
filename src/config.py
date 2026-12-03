import os
from pathlib import Path
from dotenv import load_dotenv

# Base directory setup
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

import logging
logger = logging.getLogger("RAG_Assistant_Config")

# Validate Keys and set mock flags
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

has_gemini_key = bool(GEMINI_API_KEY)
has_groq_key = bool(GROQ_API_KEY)

IS_MOCK_EMBEDDINGS = False
IS_MOCK_GENERATOR = False

if not has_gemini_key:
    logger.warning("GEMINI_API_KEY not found. Ingestion will run in Mock Embeddings mode.")
    IS_MOCK_EMBEDDINGS = True
    GEMINI_API_KEY = "mock_key"

# Determine LLM model default based on keys
default_llm = "gemini/gemini-2.0-flash"
if has_groq_key and not os.getenv("LLM_MODEL"):
    default_llm = "groq/llama-3.1-8b-instant"
    logger.info(f"GROQ_API_KEY found. Routing LLM generation to Groq: {default_llm}")
elif not has_gemini_key and not has_groq_key:
    logger.warning("No generative LLM keys found. Generator will run in Mock mode.")
    IS_MOCK_GENERATOR = True

# Model Settings
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
LLM_MODEL = os.getenv("LLM_MODEL", default_llm)

# RAG Pipeline Configuration
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))  # in tokens
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))  # in tokens
TOP_K = int(os.getenv("TOP_K", "3"))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.4"))

# ChromaDB Settings
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "documents")
CHROMA_PERSIST_DIR = str(BASE_DIR / os.getenv("CHROMA_PERSIST_DIR", "chroma_db"))

# Directories
DATA_DIR = str(BASE_DIR / os.getenv("DATA_DIR", "data"))
PROMPTS_DIR = str(BASE_DIR / os.getenv("PROMPTS_DIR", "prompts"))

# Memory
MAX_CONVERSATION_HISTORY = int(os.getenv("MAX_CONVERSATION_HISTORY", "5"))
MAX_HISTORY_TOKENS = 4000  # Token cap for memory

# Advanced settings
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "50"))
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "4"))
DEDUP_SIMILARITY_THRESHOLD = float(os.getenv("DEDUP_SIMILARITY_THRESHOLD", "0.95"))
ENABLE_NEAR_DEDUP = os.getenv("ENABLE_NEAR_DEDUP", "false").lower() == "true"
ENABLE_QUERY_REFORMULATION = os.getenv("ENABLE_QUERY_REFORMULATION", "true").lower() == "true"
ENABLE_HYBRID_SEARCH = os.getenv("ENABLE_HYBRID_SEARCH", "true").lower() == "true"
HYBRID_RRF_K = int(os.getenv("HYBRID_RRF_K", "60"))
ENABLE_RERANKING = os.getenv("ENABLE_RERANKING", "false").lower() == "true"
ENABLE_IPI_SCANNER = os.getenv("ENABLE_IPI_SCANNER", "true").lower() == "true"

# API Server Settings
RAG_API_KEY = os.getenv("RAG_API_KEY")  # Optional; if set, requires X-API-Key or Bearer token
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]


