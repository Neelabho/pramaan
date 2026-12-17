"""FastAPI app: REST API + the web UI."""

from __future__ import annotations

import json
import os
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import ollama
from .config import settings
from .index import Index, section_header
from .pipeline import ask, ask_stream
from .retrieve import search

WEB = Path(__file__).parent / "web"
state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["index"] = Index()

    def warm() -> None:  # load the NLI model off the request path
        from .verify import get_nli

        get_nli()
        state["nli_ready"] = True

    if os.environ.get("PRAMAAN_WARM_NLI", "1") == "1":
        threading.Thread(target=warm, daemon=True).start()
    yield


app = FastAPI(
    title="Pramaan API",
    version="0.1.0",
    description="Verified-citation question answering over the Bharatiya Nyaya Sanhita, 2023. "
    "Every answer sentence is checked against the cited section with a local NLI model.",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["What is the punishment for murder?"])
    model: str | None = Field(None, description="Ollama chat model; defaults to the server's model")
    strict: bool = Field(True, description="Drop sentences the verifier could not support")


def _index() -> Index:
    return state["index"]


@app.get("/api/health")
def health() -> dict:
    idx = _index()
    return {
        "status": "ok",
        "chat_model": settings.chat_model,
        "embed_model": idx.meta.get("embed_model"),
        "nli_model": settings.nli_model,
        "nli_ready": state.get("nli_ready", False),
        "sections": len(idx.sections),
        "chunks": len(idx.chunks),
        "ollama_models": ollama.available_models(),
    }


@app.post("/api/ask")
def api_ask(req: AskRequest) -> dict:
    try:
        return ask(_index(), req.question, model=req.model, strict=req.strict).to_dict()
    except ollama.OllamaError as e:
        raise HTTPException(503, f"Local model unavailable: {e}") from e


@app.get("/api/ask/stream")
def api_ask_stream(q: str = Query(min_length=3, max_length=500), model: str | None = None) -> StreamingResponse:
    def events():
        try:
            for ev in ask_stream(_index(), q, model=model):
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        except ollama.OllamaError as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/api/search")
def api_search(q: str = Query(min_length=2, max_length=500), k: int = Query(8, ge=1, le=30)) -> list[dict]:
    hits = search(_index(), q, k=k)
    return [
        {
            "section_id": h.chunk.section_id,
            "number": h.chunk.number,
            "title": h.chunk.title,
            "header": h.chunk.header,
            "score": round(h.score, 5),
            "retrievers": list(h.sources),
            "snippet": h.chunk.text[:300],
        }
        for h in hits
    ]


@app.get("/api/sections")
def api_sections() -> list[dict]:
    return [
        {
            "id": s.id,
            "number": s.number,
            "title": s.title,
            "chapter": s.chapter,
            "chapter_title": s.chapter_title,
            "subheading": s.subheading,
        }
        for s in _index().sections.values()
    ]


@app.get("/api/sections/{number}")
def api_section(number: str, act: str = "BNS") -> dict:
    s = _index().sections.get(f"{act}-{number.upper()}")
    if not s:
        raise HTTPException(404, f"{act} section {number} not found")
    return asdict(s) | {"id": s.id, "header": section_header(s)}


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(WEB / "index.html")


app.mount("/static", StaticFiles(directory=WEB), name="static")
