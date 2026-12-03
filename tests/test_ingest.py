from pathlib import Path
from src import config
from src.ingest import ingest_pipeline, delete_document_from_store
from src.utils import rate_limited_batch


def test_rate_limited_batch_does_not_sleep_for_single_batch(monkeypatch):
    sleeps = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
    batches = list(rate_limited_batch([1, 2, 3], batch_size=10, delay=5.0))
    assert batches == [[1, 2, 3]]
    assert sleeps == []


def test_ingest_markdown_headers_incremental_skip_and_delete(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    db_dir = tmp_path / "chroma_db"

    md_file = data_dir / "policy.md"
    md_file.write_text(
        "# Travel Policy\n\n## Meal Stipend\nDaily meal stipend is $75 USD.\n",
        encoding="utf-8",
    )

    txt_file = data_dir / "notes.txt"
    txt_file.write_text("Hardware warranty is 1 year.", encoding="utf-8")

    monkeypatch.setattr(config, "CHROMA_PERSIST_DIR", str(db_dir))
    monkeypatch.setattr(config, "COLLECTION_NAME", "test_ingest_col")
    monkeypatch.setattr(config, "IS_MOCK_EMBEDDINGS", True)

    embedded_1, files_1 = ingest_pipeline(data_dir=str(data_dir), chunk_size=200, chunk_overlap=20)
    assert files_1 == 2
    assert embedded_1 >= 2

    # Second run should incrementally skip already-indexed chunks
    embedded_2, files_2 = ingest_pipeline(data_dir=str(data_dir), chunk_size=200, chunk_overlap=20)
    assert files_2 == 2
    assert embedded_2 == 0

    # Delete a single document from ChromaDB
    deleted = delete_document_from_store("notes.txt")
    assert deleted >= 1


def test_ingest_docx_csv_html(tmp_path, monkeypatch):
    from docx import Document as DocxDocument

    data_dir = tmp_path / "multi_fmt"
    data_dir.mkdir()

    # DOCX with paragraph + table
    doc = DocxDocument()
    doc.add_paragraph("Remote work stipend is $500.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Tier"
    table.cell(0, 1).text = "Limit"
    table.cell(1, 0).text = "Gold"
    table.cell(1, 1).text = "$1000"
    doc.save(str(data_dir / "benefits.docx"))

    # CSV
    (data_dir / "rates.csv").write_text("role,stipend\nManager,120\n", encoding="utf-8")

    # HTML
    (data_dir / "guide.html").write_text(
        "<html><head><style>body{}</style></head><body><h1>FAQ</h1><p>Warranty is 2 years.</p></body></html>",
        encoding="utf-8",
    )

    monkeypatch.setattr(config, "CHROMA_PERSIST_DIR", str(tmp_path / "db_fmt"))
    monkeypatch.setattr(config, "COLLECTION_NAME", "test_fmt_col")
    monkeypatch.setattr(config, "IS_MOCK_EMBEDDINGS", True)

    embedded, files = ingest_pipeline(data_dir=str(data_dir), chunk_size=300, chunk_overlap=20)
    assert files == 3
    assert embedded >= 3

