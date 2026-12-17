"""Thin Ollama HTTP client for embeddings and chat (no SDK needed)."""

from __future__ import annotations

import json
from collections.abc import Iterator

import httpx
import numpy as np

from .config import settings


class OllamaError(RuntimeError):
    pass


def _client() -> httpx.Client:
    return httpx.Client(base_url=settings.ollama_url, timeout=httpx.Timeout(300.0, connect=5.0))


def embed(texts: list[str], model: str | None = None, batch: int = 32) -> np.ndarray:
    """Return L2-normalised embeddings, shape (len(texts), dim)."""
    vecs: list[list[float]] = []
    with _client() as c:
        for i in range(0, len(texts), batch):
            r = c.post("/api/embed", json={"model": model or settings.embed_model, "input": texts[i : i + batch]})
            if r.status_code != 200:
                raise OllamaError(f"embed failed: {r.status_code} {r.text[:200]}")
            vecs.extend(r.json()["embeddings"])
    arr = np.asarray(vecs, dtype=np.float32)
    return arr / np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12, None)


def chat(
    messages: list[dict], model: str | None = None, temperature: float = 0.0, max_tokens: int | None = None
) -> str:
    return "".join(chat_stream(messages, model, temperature, max_tokens))


def chat_stream(
    messages: list[dict], model: str | None = None, temperature: float = 0.0, max_tokens: int | None = None
) -> Iterator[str]:
    options: dict = {"temperature": temperature, "num_ctx": 12288}
    if max_tokens:
        options["num_predict"] = max_tokens
    body = {
        "model": model or settings.chat_model,
        "messages": messages,
        "stream": True,
        "think": False,
        "options": options,
    }
    with _client() as c, c.stream("POST", "/api/chat", json=body) as r:
        if r.status_code != 200:
            raise OllamaError(f"chat failed: {r.status_code} {r.read()[:200]!r}")
        for line in r.iter_lines():
            if not line:
                continue
            msg = json.loads(line)
            if "error" in msg:
                raise OllamaError(msg["error"])
            if piece := msg.get("message", {}).get("content"):
                yield piece


def available_models() -> list[str]:
    try:
        with _client() as c:
            return [m["name"] for m in c.get("/api/tags").json().get("models", [])]
    except httpx.HTTPError:
        return []
