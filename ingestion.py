"""
Ingestion pipeline: takes uploaded files, splits them into chunks,
embeds each chunk, and stores them in a local Chroma vector database.

This is the "knowledge base" the agent will search later.
"""

import uuid
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader

CHROMA_PATH = "data/chroma_db"
COLLECTION_NAME = "notes"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

_embedding_fn = embedding_functions.DefaultEmbeddingFunction()

_client = chromadb.PersistentClient(path=CHROMA_PATH)
_collection = _client.get_or_create_collection(
    COLLECTION_NAME,
    embedding_function=_embedding_fn,
)


def read_file(file_path: str) -> str:
    path = Path(file_path)
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(file_path)
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        text = path.read_text(errors="ignore")
    return text


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def ingest_file(file_path: str, source_name: str | None = None) -> int:
    source_name = source_name or Path(file_path).name
    text = read_file(file_path)
    if not text.strip():
        raise ValueError(f"No extractable text found in {source_name}")
    chunks = chunk_text(text)
    ids = [str(uuid.uuid4()) for _ in chunks]
    metadatas = [{"source": source_name, "chunk_index": i} for i in range(len(chunks))]
    _collection.add(
        ids=ids,
        documents=chunks,
        metadatas=metadatas,
    )
    return len(chunks)


def search_notes(query: str, top_k: int = 4) -> list[dict]:
    results = _collection.query(
        query_texts=[query],
        n_results=top_k,
    )
    hits = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    for doc, meta in zip(docs, metas):
        hits.append({"text": doc, "source": meta.get("source", "unknown")})
    return hits


def clear_notes():
    global _collection
    _client.delete_collection(COLLECTION_NAME)
    _collection = _client.get_or_create_collection(
        COLLECTION_NAME,
        embedding_function=_embedding_fn,
    )


def notes_count() -> int:
    return _collection.count()


if __name__ == "__main__":
    upload_dir = Path("data/uploads")
    files = list(upload_dir.glob("*"))
    if not files:
        print("No files found in data/uploads. Add a .pdf or .txt file to test.")
    else:
        for f in files:
            n = ingest_file(str(f))
            print(f"Ingested {f.name}: {n} chunks")
        print("\nTest query:")
        results = search_notes("What is this document about?")
        for r in results:
            print(f"- [{r['source']}] {r['text'][:100]}...")
