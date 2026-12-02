"""FastAPI backend: /chat endpoint with multi-turn session support."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).parent.parent

# Load .env
try:
    from dotenv import load_dotenv
    load_dotenv(REPO_ROOT / ".env")
except ImportError:
    pass

from carag.config import get_eval_config, get_strategies_config
from carag.data import build_faiss_index
from carag.llm import get_chat_llm
from carag.pipeline import run_turn
from carag.strategies import get_strategy

app = FastAPI(
    title="Conversation-aware RAG",
    description="Multi-turn RAG assistant for web accessibility standards",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Shared state (loaded once at startup) ─────────────────────────────────────

_index = None
_llm = None
_sessions: dict[str, list[tuple[str, str]]] = {}  # session_id → history
_strategy = None


@app.on_event("startup")
async def startup():
    global _index, _llm, _strategy
    cfg = get_eval_config()
    strats_cfg = get_strategies_config()

    # Use the winning strategy for the app (S5 uses it internally)
    app_strategy_id = "S5"
    _strategy = get_strategy(app_strategy_id, k=cfg["k"])

    _llm = get_chat_llm(temperature=0)
    _index, delta_version = build_faiss_index()
    print(f"[api] Ready. Strategy={app_strategy_id}, Delta version={delta_version}")


# ── Request / Response models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    session_id: str | None = Field(default=None, description="Omit to start a new session")
    message: str = Field(..., description="The user's message")


class Citation(BaseModel):
    chunk_id: str
    section_title: str
    url: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    citations: list[Citation]


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "index_ready": _index is not None}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if _index is None:
        raise HTTPException(status_code=503, detail="Index not ready")

    session_id = req.session_id or str(uuid.uuid4())
    history = _sessions.get(session_id, [])

    result = run_turn(history, req.message, _strategy, _index, _llm)

    history.append(("human", req.message))
    history.append(("assistant", result.answer))
    _sessions[session_id] = history

    citations = [
        Citation(
            chunk_id=doc.metadata.get("chunk_id", ""),
            section_title=doc.metadata.get("section_title", ""),
            url=doc.metadata.get("url", ""),
        )
        for doc in result.retrieval.docs
    ]

    return ChatResponse(
        session_id=session_id,
        answer=result.answer,
        citations=citations,
    )


@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    _sessions.pop(session_id, None)
    return {"cleared": session_id}
