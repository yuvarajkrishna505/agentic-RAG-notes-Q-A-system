"""
The agentic core of the project.

Unlike plain RAG (search once -> answer), this gives the LLM a "search_notes"
tool it can call on its own. The model decides:
  - whether it needs to search at all
  - what query to search with
  - whether one search was enough, or it needs to search again
  - when to stop and give a final answer

We cap the loop at MAX_ITERATIONS so it can't loop forever / burn API credits.
"""

import json
import os

from dotenv import load_dotenv
from openai import OpenAI

from ingestion import search_notes

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url=os.getenv("BASE_URL", "https://api.groq.com/openai/v1"),
)
MODEL = os.getenv("MODEL", "llama-3.1-70b-versatile")
MAX_ITERATIONS = 3

SYSTEM_PROMPT = """You are a study assistant that answers questions ONLY using
the user's uploaded notes. You have a tool called `search_notes` that searches
those notes.

Rules:
- Always search the notes before answering a factual question.
- If a question has multiple parts, you may call search_notes more than once
  (once per part) with different, specific queries.
- If the notes don't contain enough information to answer, say so clearly
  instead of guessing or using outside knowledge.
- When you do answer, mention which source(s) the answer came from.
- Be concise and direct.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_notes",
            "description": "Search the user's uploaded notes for relevant passages. "
                            "Use a focused, specific query (not the whole original question).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "A specific search query, e.g. 'definition of photosynthesis'",
                    }
                },
                "required": ["query"],
            },
        },
    }
]


def _execute_tool_call(tool_call) -> str:
    """Run the actual search and format results as a string for the model."""
    args = json.loads(tool_call.function.arguments)
    query = args["query"]
    results = search_notes(query, top_k=4)

    if not results:
        return "No relevant notes found for this query."

    formatted = "\n\n".join(
        f"[Source: {r['source']}]\n{r['text']}" for r in results
    )
    return formatted


def ask_agent(question: str, chat_history: list[dict] | None = None) -> dict:
    """
    Run the full agent loop for one question.

    Returns a dict: {"answer": str, "tool_calls": list, "sources": list}
    so the UI can show both the final answer and what the agent searched for
    (useful for debugging / demoing the agentic behavior).
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if chat_history:
        messages.extend(chat_history)
    messages.append({"role": "user", "content": question})

    tool_call_log = []
    sources_used = set()

    for _ in range(MAX_ITERATIONS):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )
        msg = response.choices[0].message

        if not msg.tool_calls:
            # Model decided it's ready to give a final answer
            return {
                "answer": msg.content,
                "tool_calls": tool_call_log,
                "sources": sorted(sources_used),
            }

        # Model wants to search — append its tool-call message, then run each tool
        messages.append(msg)
        for tool_call in msg.tool_calls:
            result_text = _execute_tool_call(tool_call)
            args = json.loads(tool_call.function.arguments)
            tool_call_log.append(args["query"])

            for line in result_text.split("[Source: "):
                if "]" in line:
                    sources_used.add(line.split("]")[0])

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result_text,
            })

    # Hit max iterations — force a final answer from whatever was gathered
    messages.append({
        "role": "user",
        "content": "Please give your best answer now based on what you've found so far.",
    })
    final = client.chat.completions.create(model=MODEL, messages=messages)
    return {
        "answer": final.choices[0].message.content,
        "tool_calls": tool_call_log,
        "sources": sorted(sources_used),
    }


if __name__ == "__main__":
    # Quick manual test from the terminal
    print("Ask a question about your ingested notes (Ctrl+C to quit):")
    while True:
        q = input("\n> ")
        result = ask_agent(q)
        print(f"\nAgent searched for: {result['tool_calls']}")
        print(f"Sources used: {result['sources']}")
        print(f"\nAnswer: {result['answer']}")
