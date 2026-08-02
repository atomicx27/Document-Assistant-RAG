# Frequently Asked Questions

### Q1: Can I run this offline without internet access?
Yes! Select **Mock Local Generator** from the model dropdown in the chat sidebar, and ensure the `.env` has no active API keys. The system will use direct SQLite lookups and keyword matching to search documents locally on your CPU.

### Q2: What is the maximum file upload size?
By default, Streamlit allows file uploads up to 200MB. However, we recommend uploading files under 10MB to maintain fast ingestion speeds.

---

### Q3: How do I change the chunk sizes?
Go to the **Ingest** tab in the sidebar. You can dynamically adjust **Chunk Size** and **Chunk Overlap** values before running ingestion on your files.
