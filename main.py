"""
main.py  –  FastAPI backend
===========================

Endpoints
---------
  GET  /api/health              health check
  GET  /api/status              processing state + stats
  POST /api/process             kick off CSV processing (background thread)
  POST /api/chat                RAG question answering
  GET  /api/persona             full persona JSON
  GET  /api/checkpoints         paginated checkpoint list
  GET  /api/checkpoints/{id}    single checkpoint + sample messages
  GET  /api/messages            paginated raw messages
"""

from __future__ import annotations

import os
import threading
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag_system import RAGSystem

load_dotenv()

# ── Globals ───────────────────────────────────────────────────────────────────
_rag: Optional[RAGSystem] = None

_status: Dict[str, Any] = {
    "state":        "idle",   # idle | running | done | error
    "step":         "",
    "message":      "",
    "progress_log": [],
    "stats":        {},
}
_lock = threading.Lock()


def _get_rag() -> RAGSystem:
    global _rag
    if _rag is None:
        _rag = RAGSystem(groq_api_key=os.getenv("GROQ_API_KEY", ""))
    return _rag


# ── Startup ───────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    rag = _get_rag()
    if rag.load():
        _status["state"]   = "done"
        _status["message"] = "Loaded from disk"
        _status["stats"]   = rag.get_stats()
        print("[Startup] RAG data loaded from disk ✓")
    else:
        print("[Startup] No pre-built data. Use POST /api/process to start.")
    yield


app = FastAPI(title="ConvoRAG API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic models ───────────────────────────────────────────────────────────

class ProcessRequest(BaseModel):
    groq_api_key: Optional[str] = None

class ChatRequest(BaseModel):
    question:        str
    include_sources: bool = True

class ChatResponse(BaseModel):
    answer:  str
    sources: List[Dict[str, Any]] = []


# ── Background processing ─────────────────────────────────────────────────────

def _run_processing(api_key: str):
    global _rag

    from process_csv import process

    def cb(step: str, msg: str):
        _status["step"]    = step
        _status["message"] = msg
        log_entry = f"[{step}] {msg}"
        _status["progress_log"].append(log_entry)
        if len(_status["progress_log"]) > 300:
            _status["progress_log"] = _status["progress_log"][-300:]

    _status["state"]        = "running"
    _status["progress_log"] = []
    _status["stats"]        = {}

    try:
        stats = process(api_key, status_callback=cb)
        # reload into global
        _rag = RAGSystem(groq_api_key=api_key)
        _rag.load()
        _status["state"]   = "done"
        _status["message"] = "Processing complete ✅"
        _status["stats"]   = stats
    except Exception as e:
        import traceback
        _status["state"]   = "error"
        _status["message"] = str(e)
        _status["progress_log"].append(traceback.format_exc())


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/status")
def get_status():
    return dict(_status)


@app.post("/api/process")
def start_processing(req: ProcessRequest):
    with _lock:
        if _status["state"] == "running":
            return {"message": "Already running", "state": "running"}

    api_key = req.groq_api_key or os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise HTTPException(status_code=400, detail="GROQ_API_KEY not provided")

    t = threading.Thread(target=_run_processing, args=(api_key,), daemon=True)
    t.start()
    return {"message": "Processing started", "state": "running"}


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    rag = _get_rag()
    if not rag.is_processed():
        raise HTTPException(status_code=503, detail="Data not processed yet. Run POST /api/process first.")
    if not rag._is_indexed:
        if not rag.load():
            raise HTTPException(status_code=503, detail="Failed to load RAG index.")

    result = rag.answer_question(req.question)
    return ChatResponse(
        answer  = result["answer"],
        sources = result["sources"] if req.include_sources else [],
    )


@app.get("/api/persona")
def get_persona():
    rag = _get_rag()
    if not rag.is_processed():
        raise HTTPException(status_code=503, detail="Data not processed yet.")
    if not rag.persona:
        rag.load()
    return rag.persona


@app.get("/api/checkpoints")
def list_checkpoints(
    cp_type:   Optional[str] = Query(None, description="topic | message"),
    page:      int           = Query(1,  ge=1),
    page_size: int           = Query(20, ge=1, le=100),
):
    rag = _get_rag()
    if not rag._is_indexed and not rag.load():
        raise HTTPException(status_code=503, detail="Data not loaded.")

    cps = rag.checkpoints
    if cp_type:
        cps = [c for c in cps if c.checkpoint_type == cp_type]

    total  = len(cps)
    start  = (page - 1) * page_size
    paged  = cps[start: start + page_size]

    return {
        "total":       total,
        "page":        page,
        "page_size":   page_size,
        "checkpoints": [
            {
                "id":            c.checkpoint_id,
                "type":          c.checkpoint_type,
                "range":         f"{c.start_msg_idx}–{c.end_msg_idx}",
                "message_count": c.message_count,
                "summary":       c.summary[:300],
                "key_themes":    c.key_themes,
                "topic_number":  c.topic_number,
                "window_number": c.window_number,
            }
            for c in paged
        ],
    }


@app.get("/api/checkpoints/{checkpoint_id}")
def get_checkpoint(checkpoint_id: str):
    rag = _get_rag()
    if not rag._is_indexed and not rag.load():
        raise HTTPException(status_code=503, detail="Data not loaded.")

    for cp in rag.checkpoints:
        if cp.checkpoint_id == checkpoint_id:
            msgs = rag.all_messages[cp.start_msg_idx: cp.end_msg_idx]
            return {**cp.to_dict(), "messages": msgs[:30]}

    raise HTTPException(status_code=404, detail="Checkpoint not found.")


@app.get("/api/messages")
def get_messages(
    start: int = Query(0,  ge=0),
    count: int = Query(20, ge=1, le=100),
):
    rag = _get_rag()
    if not rag._is_indexed and not rag.load():
        raise HTTPException(status_code=503, detail="Data not loaded.")

    msgs = rag.all_messages[start: start + count]
    return {
        "start": start,
        "count": len(msgs),
        "total": len(rag.all_messages),
        "messages": msgs,
    }
