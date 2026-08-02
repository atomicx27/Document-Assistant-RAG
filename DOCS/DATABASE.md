# Database Schema & Metadata

The system uses **ChromaDB** with a local **SQLite** database file (`chroma.sqlite3`) for metadata persistence.

## SQLite Schema Details
Internally, Chroma maintains tables to map collection structures:

### `collections` Table
* `uuid`: Unique identifier for the document collection.
* `name`: Collection name (default: `documents`).
* `metadata`: Configuration dictionaries.

### `embedding_metadata` Table
* `id`: Hash reference of the chunk.
* `key`: Metadata attribute name (e.g. `source`, `page`, `file_hash`).
* `value`: Metadata value (e.g. `employee_handbook.md`, `2`).

---

## Verification
You can inspect the contents of the database at any time using the **Debug** tab inside the dashboard, which queries the collection directly and prints the stored record count.
