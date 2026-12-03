from src import config
from src.ingest import ingest_pipeline
from src.retriever import DocumentRetriever


def test_retriever_empty_collection(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHROMA_PERSIST_DIR", str(tmp_path / "empty_db"))
    monkeypatch.setattr(config, "COLLECTION_NAME", "empty_col")
    monkeypatch.setattr(config, "IS_MOCK_EMBEDDINGS", True)

    retriever = DocumentRetriever()
    assert retriever.get_collection_size() == 0
    assert retriever.retrieve("anything") == []


def test_retriever_hybrid_and_falsy_zero_threshold(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "handbook.md").write_text(
        "# Engineering\n## Incidents\nP1 critical incident response time is 15 minutes.\n",
        encoding="utf-8",
    )
    (data_dir / "travel.txt").write_text(
        "Executive travel meal stipend is $120 USD per day.",
        encoding="utf-8",
    )

    db_dir = tmp_path / "db"
    monkeypatch.setattr(config, "CHROMA_PERSIST_DIR", str(db_dir))
    monkeypatch.setattr(config, "COLLECTION_NAME", "hybrid_col")
    monkeypatch.setattr(config, "IS_MOCK_EMBEDDINGS", True)
    monkeypatch.setattr(config, "SIMILARITY_THRESHOLD", 0.99)

    ingest_pipeline(data_dir=str(data_dir), chunk_size=200, chunk_overlap=20)
    retriever = DocumentRetriever()

    # Explicitly passing similarity_threshold=0.0 must NOT fall back to config (0.99)
    results = retriever.retrieve("P1 incident response time", top_k=2, similarity_threshold=0.0, use_hybrid=True)
    assert len(results) >= 1
    assert results[0]["metadata"]["source"] == "handbook.md"
    assert "rrf_score" in results[0]
    assert "bm25_score" in results[0]

    # Metadata source_filter scoping
    sources = retriever.get_available_sources()
    assert sources == ["handbook.md", "travel.txt"]

    filtered = retriever.retrieve(
        "P1 incident response time",
        top_k=3,
        similarity_threshold=0.0,
        use_hybrid=True,
        source_filter=["travel.txt"],
    )
    assert all(r["metadata"]["source"] == "travel.txt" for r in filtered)

