# Local & Cloud Deployment Guide

The RAG assistant is built to be easily deployed to a server or run locally.

## 1. Local Deployment
Run in a local network:
```bash
streamlit run chat.py --server.port 8501 --server.address 0.0.0.0
```
This serves the application across your local network at `http://[YOUR_IP]:8501`.

---

## 2. Cloud Deployment (Streamlit Community Cloud)
1. Push your project files (excluding `.env` and `chroma_db`) to a GitHub repository.
2. Log in to [Streamlit Share](https://share.streamlit.io/).
3. Connect your repository and select `chat.py` as the main entrypoint.
4. Add your API keys (`GEMINI_API_KEY` and `GROQ_API_KEY`) to the **Advanced Secrets** tab in Streamlit's settings panel.
