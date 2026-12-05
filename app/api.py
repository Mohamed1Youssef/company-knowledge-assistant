# app/api.py
from __future__ import annotations
import asyncio, time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from sqlalchemy import text

from .rag import answer_with_docs_async, clear_answer_cache
from .ingest import run_ingest_async
from .utils import PG_ENGINE

app = FastAPI(title="Company Knowledge Assistant")

# Static frontend
static_dir = Path(__file__).with_name("static")
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# Ingestion status
_ingest_lock = asyncio.Lock()
_ingest_task: asyncio.Task | None = None
_ingest_last = {
    "status": "idle",      # idle | running | succeeded | failed
    "started_at": None,
    "finished_at": None,
    "stats": None,         # {"documents":..., "chunks":...}
    "error": None,
}

class Ask(BaseModel):
    question: str
    category: Optional[str] = None   # None / "" / "all" -> search every document

@app.get("/")
async def root_page():
    return FileResponse(static_dir / "index.html")

@app.get("/health")
async def health():
    """Used by the Docker healthcheck."""
    return {"ok": True}

async def _ingest_job():
    _ingest_last.update({"status": "running", "started_at": time.time(), "finished_at": None, "stats": None, "error": None})
    try:
        stats = await run_ingest_async()
        await clear_answer_cache()   # documents changed -> cached answers may be stale
        _ingest_last.update({"status": "succeeded", "finished_at": time.time(), "stats": stats})
    except Exception as e:
        _ingest_last.update({"status": "failed", "finished_at": time.time(), "error": str(e)})

@app.post("/ingest")
async def kick_off_ingest():
    global _ingest_task
    async with _ingest_lock:
        if _ingest_task and not _ingest_task.done():
            return JSONResponse({"ok": False, "message": "Ingestion already running"}, status_code=409)
        _ingest_task = asyncio.create_task(_ingest_job())
    return {"ok": True, "message": "Ingestion started"}

@app.get("/ingest/status")
async def ingest_status():
    return {"ok": True, **_ingest_last}

@app.get("/categories")
async def list_categories():
    """Distinct categories that actually exist in the vector table (filled by ingest from folder names).
    Read from the DB, so a newly ingested folder shows up in the dropdown automatically."""
    async def _fetch():
        async with PG_ENGINE._pool.connect() as conn:
            rows = await conn.execute(text(
                "SELECT DISTINCT category FROM langchain_pg_embedding "
                "WHERE category IS NOT NULL ORDER BY category"
            ))
            return [r[0] for r in rows]
    try:
        # Run on the request's own event loop (same as AsyncPGVectorStore does).
        # Don't use PG_ENGINE._run_as_async here: it uses a background loop, and the pooled
        # connection it creates then breaks /ask with "Future attached to a different loop".
        return {"ok": True, "categories": await _fetch()}
    except Exception as e:
        return JSONResponse({"ok": False, "categories": [], "error": str(e)}, status_code=500)

@app.post("/ask")
async def ask(q: Ask):
    start = time.perf_counter()

    # category comes from the UI dropdown (optional)
    category = q.category if q.category and q.category.lower() != "all" else None
    answer, sources, contexts = await answer_with_docs_async(q.question, category)

    elapsed = time.perf_counter() - start
    print(f"⏱️ /ask execution took {elapsed:.2f} seconds")

    return {"answer": answer, "sources": sources, "contexts": contexts}
