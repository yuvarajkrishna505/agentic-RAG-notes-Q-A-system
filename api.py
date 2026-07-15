"""
FastAPI backend for the Notes Q&A Agent.

Exposes REST endpoints so any frontend (React, Antigravity-built UI, etc.)
can talk to the ingestion + agent pipeline over HTTP.

Run with: uvicorn api:app --reload --port 8000
API docs auto-generated at: http://localhost:8000/docs
"""

import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ingestion import ingest_file, notes_count, clear_notes
from agent import ask_agent

app = FastAPI(title="Notes Q&A Agent API")

# Allow your frontend (running on a different port/domain) to call this API.
# Tighten allow_origins to your actual frontend URL before deploying publicly.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Request/response schemas ----------

class ChatMessage(BaseModel):
    role: str          # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    question: str
    chat_history: Optional[list[ChatMessage]] = None


class ChatResponse(BaseModel):
    answer: str
    tool_calls: list[str]     # queries the agent searched for (for UI transparency)
    sources: list[str]        # source filenames used


class UploadResponse(BaseModel):
    filename: str
    chunks_indexed: int


class StatusResponse(BaseModel):
    chunk_count: int


# ---------- Endpoints ----------

@app.post("/upload", response_model=UploadResponse)
async def upload_note(file: UploadFile = File(...)):
    """Upload a PDF or text file to be ingested into the knowledge base."""
    suffix = Path(file.filename).suffix
    if suffix.lower() not in [".pdf", ".txt"]:
        raise HTTPException(400, "Only .pdf and .txt files are supported")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        n_chunks = ingest_file(tmp_path, source_name=file.filename)
    except ValueError as e:
        raise HTTPException(400, str(e))

    return UploadResponse(filename=file.filename, chunks_indexed=n_chunks)


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Ask the agent a question. Optionally pass prior chat_history for context."""
    if notes_count() == 0:
        raise HTTPException(400, "No notes uploaded yet. Upload a file first via /upload")

    history = None
    if request.chat_history:
        history = [{"role": m.role, "content": m.content} for m in request.chat_history]

    result = ask_agent(request.question, chat_history=history)
    return ChatResponse(
        answer=result["answer"],
        tool_calls=result["tool_calls"],
        sources=result["sources"],
    )


@app.get("/status", response_model=StatusResponse)
async def status():
    """Check how many chunks are currently in the knowledge base."""
    return StatusResponse(chunk_count=notes_count())


@app.delete("/notes")
async def delete_notes():
    """Clear the entire knowledge base."""
    clear_notes()
    return {"message": "Knowledge base cleared"}


@app.get("/health")
async def health():
    return {"status": "ok"}
