import json
import os
from pathlib import Path
from typing import List, Optional, Tuple
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src import config
from src.ingest import ingest_pipeline, delete_document_from_store
from src.rag_chain import RAGChain

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx", ".csv", ".html", ".htm"}

app = FastAPI(
    title="ACME Document Assistant RAG API",
    version="1.2.0",
    description="REST & SSE streaming API for grounded document Q&A and file ingestion."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_rag_chain: Optional[RAGChain] = None


def get_rag_chain() -> RAGChain:
    global _rag_chain
    if _rag_chain is None:
        _rag_chain = RAGChain()
    return _rag_chain


def verify_api_key(
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
) -> None:
    """Enforces API key auth only when RAG_API_KEY is configured in environment."""
    expected = config.RAG_API_KEY
    if not expected:
        return

    token = x_api_key
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()

    if token != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    history: Optional[List[Tuple[str, str]]] = None
    top_k: Optional[int] = None
    similarity_threshold: Optional[float] = None
    model: Optional[str] = None
    use_hybrid: Optional[bool] = None
    source_filter: Optional[List[str]] = None


class IngestRequest(BaseModel):
    data_dir: Optional[str] = None
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None
    force_reindex: bool = False


@app.get("/health")
def health():
    chain = get_rag_chain()
    return {
        "status": "ok",
        "collection": config.COLLECTION_NAME,
        "indexed_chunks": chain.retriever.get_collection_size(),
        "mock_embeddings": config.IS_MOCK_EMBEDDINGS,
        "mock_generator": config.IS_MOCK_GENERATOR,
    }


@app.get("/documents", dependencies=[Depends(verify_api_key)])
def list_documents():
    chain = get_rag_chain()
    return {
        "sources": chain.retriever.get_available_sources(),
        "total_chunks": chain.retriever.get_collection_size(),
    }


@app.post("/documents/upload", dependencies=[Depends(verify_api_key)])
async def upload_documents(
    files: List[UploadFile] = File(...),
    auto_ingest: bool = Query(default=True, description="Automatically run ingestion after saving files"),
    force_reindex: bool = Query(default=False, description="Force re-embedding of existing chunks"),
):
    os.makedirs(config.DATA_DIR, exist_ok=True)
    saved_files = []
    rejected_files = []

    for upload in files:
        safe_name = Path(upload.filename or "").name
        ext = Path(safe_name).suffix.lower()
        if not safe_name or ext not in SUPPORTED_EXTENSIONS:
            rejected_files.append(upload.filename or "unnamed")
            continue

        target_path = Path(config.DATA_DIR) / safe_name
        content = await upload.read()
        target_path.write_bytes(content)
        saved_files.append(safe_name)

    if not saved_files:
        raise HTTPException(
            status_code=400,
            detail=f"No supported files uploaded. Supported extensions: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    embedded_chunks = 0
    files_processed = 0
    if auto_ingest:
        embedded_chunks, files_processed = ingest_pipeline(
            data_dir=config.DATA_DIR,
            force_reindex=force_reindex,
        )
        get_rag_chain().retriever.refresh_index()

    return {
        "uploaded_files": saved_files,
        "rejected_files": rejected_files,
        "auto_ingested": auto_ingest,
        "embedded_chunks": embedded_chunks,
        "files_processed": files_processed,
    }


@app.post("/query", dependencies=[Depends(verify_api_key)])
def query_rag(req: QueryRequest):
    chain = get_rag_chain()
    return chain.run(
        query=req.query,
        history=req.history,
        top_k=req.top_k,
        similarity_threshold=req.similarity_threshold,
        model=req.model,
        use_hybrid=req.use_hybrid,
        source_filter=req.source_filter,
    )


@app.post("/query/stream", dependencies=[Depends(verify_api_key)])
def query_rag_stream(req: QueryRequest):
    chain = get_rag_chain()
    res = chain.run_stream(
        query=req.query,
        history=req.history,
        top_k=req.top_k,
        similarity_threshold=req.similarity_threshold,
        model=req.model,
        use_hybrid=req.use_hybrid,
        source_filter=req.source_filter,
    )

    def event_generator():
        meta = {
            "sources": res.get("sources", []),
            "reformulated_query": res.get("reformulated_query"),
            "ipi_flags": res.get("ipi_flags", []),
            "is_refusal": res.get("is_refusal", False),
        }
        yield f"event: metadata\ndata: {json.dumps(meta)}\n\n"
        for token in res["token_stream"]:
            yield f"event: token\ndata: {json.dumps({'token': token})}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/ingest", dependencies=[Depends(verify_api_key)])
def trigger_ingest(req: IngestRequest):
    embedded, files = ingest_pipeline(
        data_dir=req.data_dir,
        chunk_size=req.chunk_size,
        chunk_overlap=req.chunk_overlap,
        force_reindex=req.force_reindex,
    )
    get_rag_chain().retriever.refresh_index()
    return {"embedded_chunks": embedded, "files_processed": files}


@app.delete("/documents/{source_name}", dependencies=[Depends(verify_api_key)])
def delete_document(
    source_name: str,
    delete_file: bool = Query(default=False, description="Also remove the source file from DATA_DIR"),
):
    safe_name = Path(source_name).name
    deleted = delete_document_from_store(safe_name)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"No indexed chunks found for '{safe_name}'.")

    file_deleted = False
    if delete_file:
        target_path = Path(config.DATA_DIR) / safe_name
        if target_path.exists() and target_path.is_file():
            target_path.unlink()
            file_deleted = True

    get_rag_chain().retriever.refresh_index()
    return {"source": safe_name, "deleted_chunks": deleted, "file_deleted": file_deleted}
