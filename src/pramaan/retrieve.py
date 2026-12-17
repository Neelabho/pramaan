"""Hybrid retrieval: explicit section references, BM25 and dense search fused with RRF."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import ollama
from .config import settings
from .index import Chunk, Index

SECTION_REF = re.compile(r"\b(?:section|sec\.?|s\.)\s*(\d{1,3}[A-Z]?)\b", re.IGNORECASE)
# "IPC 420", "420 IPC", "section 302 of the IPC", "IPC section 498A"
IPC_REF = re.compile(
    r"\bIPC\s*(?:section|sec\.?|s\.)?\s*(\d{1,3}[A-Z]?)\b"
    r"|\b(?:section|sec\.?|s\.)?\s*(\d{1,3}[A-Z]?)\s*(?:of\s+(?:the\s+)?)?(?:IPC|Indian Penal Code)\b",
    re.IGNORECASE,
)
QUERY_INSTRUCT = (
    "Instruct: Given a question about Indian criminal law, retrieve the statute sections that answer it\nQuery: "
)
RRF_K = 60
REWRITE_PROMPT = """Rewrite the question below as a short search query for the Bharatiya Nyaya Sanhita, 2023 (India's criminal code). Use the statute's own terms for the offence or concept (for example: snatching, causing death by negligence, criminal breach of trust, cruelty by husband or relative, voyeurism, organised crime). Output only the query, at most 15 words.

Question: {q}
Query:"""


@dataclass
class Hit:
    chunk: Chunk
    score: float
    sources: tuple[str, ...]  # which retrievers found it: "ref", "bm25", "dense"


def _rank(scores: np.ndarray, n: int) -> list[int]:
    n = min(n, len(scores))
    idx = np.argpartition(-scores, n - 1)[:n]
    return [int(i) for i in idx[np.argsort(-scores[idx])]]


@lru_cache(maxsize=1)
def _crosswalk() -> dict:
    return json.loads((settings.data_dir / "ipc_to_bns.json").read_text())


def ipc_to_bns(query: str) -> list[tuple[str, str]]:
    """Return [(ipc_section, bns_section)] for IPC references in the query."""
    table = {r["ipc"].upper(): r["bns"] for r in _crosswalk()["rows"]}
    out = []
    for m in IPC_REF.finditer(query):
        ipc = (m.group(1) or m.group(2) or "").upper()
        if ipc in table:
            out.append((ipc, table[ipc]))
    return out


def expand_glossary(query: str) -> str:
    """Append statutory wording for colloquial terms the Sanhita never uses (e.g. "hit-and-run")."""
    q = query.lower()
    extra = [v for k, v in _crosswalk()["glossary"].items() if k in q]
    return f"{query} ({'; '.join(extra)})" if extra else query


def rewrite_query(query: str, model: str | None = None) -> str:
    """Ask the chat model for a statute-vocabulary version of a colloquial question."""
    out = ollama.chat([{"role": "user", "content": REWRITE_PROMPT.format(q=query)}], model=model, max_tokens=40)
    return out.strip().strip('"').splitlines()[0][:200] if out.strip() else ""


def search(
    index: Index,
    query: str,
    k: int | None = None,
    use_dense: bool = True,
    act: str = "BNS",
    dense_weight: float | None = None,
    bm25_weight: float | None = None,
    rewrite: bool | None = None,
    rewritten: str | None = None,
) -> list[Hit]:
    """Return the top-k sections. ``rewritten`` may be passed in to reuse an earlier rewrite."""
    k = k or settings.top_k
    rewrite = settings.rewrite if rewrite is None else rewrite
    if rewrite and rewritten is None:
        rewritten = rewrite_query(query)
    dw = settings.dense_weight if dense_weight is None else dense_weight
    bw = settings.bm25_weight if bm25_weight is None else bm25_weight
    fused: dict[int, float] = {}
    found: dict[int, set[str]] = {}

    def add(ranked: list[int], name: str, weight: float = 1.0) -> None:
        for r, i in enumerate(ranked):
            fused[i] = fused.get(i, 0.0) + weight / (RRF_K + r + 1)
            found.setdefault(i, set()).add(name)

    # 1. Explicit references go straight in, ahead of everything. IPC numbers are mapped to BNS first.
    ipc = ipc_to_bns(query)
    ipc_nums = {i for i, _ in ipc}
    refs = [b for _, b in ipc] + [
        m.group(1).upper() for m in SECTION_REF.finditer(query) if m.group(1).upper() not in ipc_nums
    ]
    if ipc:  # old IPC numbers must not keyword-match unrelated BNS sections with the same number
        query = IPC_REF.sub(" ", query)
    query = expand_glossary(query)
    ref_ids = [i for n in refs for i in index.by_section.get(f"{act}-{n}", [])]
    add(ref_ids, "ref", weight=100.0)  # always ahead of fused search results

    # 2. Lexical.
    queries = [query] + ([rewritten] if rewrite and rewritten else [])
    if bw > 0:
        for qq in queries:
            add(_rank(np.asarray(index.bm25.scores(qq)), 40), "bm25", bw)

    # 3. Dense.
    if use_dense and dw > 0 and index.dense is not None:
        for qv in ollama.embed([QUERY_INSTRUCT + qq for qq in queries]):
            add(_rank(index.dense @ qv, 40), "dense", dw)

    order = sorted(fused, key=fused.get, reverse=True)
    hits: list[Hit] = []
    seen_sections: set[str] = set()
    for i in order:  # one hit per section: k means k distinct sections
        c = index.chunks[i]
        if c.section_id in seen_sections:
            continue
        hits.append(Hit(c, fused[i], tuple(sorted(found[i]))))
        seen_sections.add(c.section_id)
        if len(hits) >= k:
            break
    return _add_punishment_companions(index, hits, k)


def _add_punishment_companions(index: Index, hits: list[Hit], k: int) -> list[Hit]:
    """Definitions and their punishments are often adjacent sections (101 Murder, 103 Punishment
    for murder). If a definition is retrieved, pull in the next "Punishment for ..." section."""
    have = {h.chunk.section_id for h in hits}
    extra: list[Hit] = []
    for h in hits[: max(3, k // 2)]:
        c = h.chunk
        if not c.number.isdigit() or c.title.lower().startswith("punishment"):
            continue
        for step in (1, 2):
            nxt = f"{c.act}-{int(c.number) + step}"
            s = index.sections.get(nxt)
            if s and s.title.lower().startswith("punishment for") and nxt not in have:
                head = re.sub(r"[^a-z]", "", c.title.lower())[:6]
                if head and head in re.sub(r"[^a-z]", "", s.title.lower()):
                    i = index.by_section[nxt][0]
                    extra.append(Hit(index.chunks[i], h.score * 0.9, ("companion",)))
                    have.add(nxt)
                    break
    return hits + extra
