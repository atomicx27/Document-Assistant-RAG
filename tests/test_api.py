from fastapi.testclient import TestClient
import api
from src import config


def test_api_end_to_end(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "policy.md").write_text(
        "# Leave Policy\nStandard return window is 30 days.\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(config, "DATA_DIR", str(data_dir))
    monkeypatch.setattr(config, "CHROMA_PERSIST_DIR", str(tmp_path / "api_db"))
    monkeypatch.setattr(config, "COLLECTION_NAME", "api_test_col")
    monkeypatch.setattr(config, "IS_MOCK_EMBEDDINGS", True)
    monkeypatch.setattr(config, "IS_MOCK_GENERATOR", True)
    monkeypatch.setattr(api, "_rag_chain", None)

    client = TestClient(api.app)

    # 1. Health
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    # 2. Ingest
    ing = client.post("/ingest", json={"data_dir": str(data_dir)})
    assert ing.status_code == 200
    assert ing.json()["files_processed"] == 1
    assert ing.json()["embedded_chunks"] >= 1

    # 3. List documents
    docs = client.get("/documents")
    assert docs.status_code == 200
    assert "policy.md" in docs.json()["sources"]

    # 4. Query
    q = client.post("/query", json={"query": "What is the return window?", "similarity_threshold": 0.0})
    assert q.status_code == 200
    assert q.json()["is_refusal"] is False
    assert "policy.md" in q.json()["answer"]

    # 5. Stream query (SSE)
    with client.stream("POST", "/query/stream", json={"query": "What is the return window?", "similarity_threshold": 0.0}) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
        assert "event: metadata" in body
        assert "event: token" in body
        assert "event: done" in body

    # 6. Upload new file via API with auto-ingest
    up = client.post(
        "/documents/upload",
        files=[("files", ("nav_guide.md", b"# Navigation\nUse /reset to restart the chatbot flow.\n", "text/markdown"))],
    )
    assert up.status_code == 200
    assert up.json()["uploaded_files"] == ["nav_guide.md"]
    assert up.json()["embedded_chunks"] >= 1

    # 7. Delete document (and disk file)
    d = client.delete("/documents/nav_guide.md?delete_file=true")
    assert d.status_code == 200
    assert d.json()["deleted_chunks"] >= 1
    assert d.json()["file_deleted"] is True

    # 8. Optional API key auth check
    monkeypatch.setattr(config, "RAG_API_KEY", "secret-token")
    unauth = client.get("/documents")
    assert unauth.status_code == 401
    auth_ok = client.get("/documents", headers={"Authorization": "Bearer secret-token"})
    assert auth_ok.status_code == 200

