# 📚 Notes Q&A Agent

An agentic RAG system: upload your notes, ask questions, and a tool-calling
LLM agent decides *when and how* to search your notes — including searching
multiple times for multi-part questions — instead of one fixed retrieve-then-answer step.

## How it works

1. **Ingestion** (`ingestion.py`) — uploaded PDFs/text files are split into
   overlapping chunks, embedded locally with `sentence-transformers`, and
   stored in a local Chroma vector database.
2. **Agent** (`agent.py`) — the LLM is given a `search_notes` tool via
   function calling. It decides on its own whether to search, what to search
   for, and whether one search was enough — up to 3 iterations before it must
   answer.
3. **UI** (`app.py`) — a Streamlit chat interface for uploading files and
   asking questions, showing both the final answer and *what the agent
   searched for* (great for demos/interviews — this is the part that proves
   it's agentic, not just RAG).

## Setup

### 1. Install dependencies
```bash
python3 -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Get a free API key
This project uses [Groq](https://console.groq.com/keys) by default — it's
free and fast, and supports the same function-calling format as OpenAI.

Copy `.env.example` to `.env` and paste in your key:
```bash
cp .env.example .env
```
Then edit `.env`:
```
GROQ_API_KEY=your_actual_key_here
```

(To use OpenAI instead, just change `BASE_URL` to `https://api.openai.com/v1`,
`MODEL` to `gpt-4o-mini`, and set `GROQ_API_KEY` to your OpenAI key — the
code works with any OpenAI-compatible API.)

### 3. Run it
```bash
streamlit run app.py
```
This opens the app in your browser. Upload a PDF or text file in the
sidebar, then start asking questions.

## Using this as an API backend (for a custom frontend, e.g. built with Antigravity)

Instead of the Streamlit UI, run the FastAPI backend and call it from any
frontend:

```bash
uvicorn api:app --reload --port 8000
```

Interactive API docs (auto-generated, test endpoints right in the browser):
`http://localhost:8000/docs`

### Endpoints

**Upload a note**
```
POST /upload
Content-Type: multipart/form-data
Body: file=<your .pdf or .txt file>

Response: { "filename": "...", "chunks_indexed": 12 }
```

**Ask a question**
```
POST /chat
Content-Type: application/json
Body: {
  "question": "Compare X and Y from my notes",
  "chat_history": [
    { "role": "user", "content": "previous question..." },
    { "role": "assistant", "content": "previous answer..." }
  ]
}

Response: {
  "answer": "...",
  "tool_calls": ["query 1 the agent searched", "query 2 the agent searched"],
  "sources": ["file1.pdf", "file2.pdf"]
}
```
`chat_history` is optional — omit it for a fresh question with no prior context.
`tool_calls` and `sources` are what you'd show in a "how the agent thought"
panel on the frontend, same as the Streamlit expander does.

**Check knowledge base status**
```
GET /status
Response: { "chunk_count": 42 }
```

**Clear all notes**
```
DELETE /notes
```

### Example fetch call from a frontend
```javascript
// Upload a file
const formData = new FormData();
formData.append("file", fileInput.files[0]);
await fetch("http://localhost:8000/upload", { method: "POST", body: formData });

// Ask a question
const res = await fetch("http://localhost:8000/chat", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ question: "What is chapter 2 about?" }),
});
const data = await res.json();
console.log(data.answer, data.sources, data.tool_calls);
```

**Before deploying publicly:** tighten `allow_origins=["*"]` in `api.py` to
your actual frontend's URL — CORS wide open to `*` is fine for local dev but
not for production.

## Testing the pieces separately

**Test ingestion only:**
```bash
# Put a .pdf or .txt file in data/uploads/, then:
python3 ingestion.py
```

**Test the agent from the terminal (no UI):**
```bash
python3 agent.py
```

## Project structure
```
notes-qa-agent/
├── ingestion.py      # load, chunk, embed, store notes
├── agent.py           # agentic loop with search_notes tool
├── app.py              # Streamlit UI
├── requirements.txt
├── .env.example
└── data/
    ├── uploads/        # (optional) manual test files
    └── chroma_db/       # persistent vector DB (auto-created)
```

## What to demo in an interview

1. Ask a **simple factual question** ("What does chapter 2 say about X?") —
   show it searches once and answers with a source.
2. Ask a **multi-part question** ("Compare X and Y from my notes") — show
   the "Agent's search steps" expander revealing it searched *twice*, once
   per concept. This is the core proof that it's agentic, not plain RAG.
3. Ask something **not in your notes** — show it says so honestly instead
   of hallucinating.
4. Point out the `MAX_ITERATIONS` cap in `agent.py` — shows you thought
   about cost/safety, not just "make it work."

## Next steps / extensions (see project plan for full details)

- Add OCR support for scanned/handwritten notes
- Add a "generate quiz questions" tool alongside `search_notes`
- Deploy to HuggingFace Spaces or Render for a live demo link
- Add an evaluation script: a fixed set of test questions, scored
  before/after comparing plain RAG vs. this agentic version
