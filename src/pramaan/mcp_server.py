"""MCP server: lets Claude Desktop, Cursor or any MCP client query the BNS with verified citations.

Run with ``pramaan mcp`` (stdio transport).
"""

from __future__ import annotations

from functools import lru_cache

from mcp.server.mcpserver import MCPServer

from .index import Index, section_header
from .pipeline import ask
from .retrieve import search

mcp = MCPServer(
    "pramaan",
    version="0.1.0",
    instructions="Look up India's Bharatiya Nyaya Sanhita, 2023 (the criminal code that replaced the IPC). "
    "Use search_sections to find relevant sections, get_section to read one in full, and ask_bns for a "
    "short answer whose every sentence has been checked against the cited section text.",
)


@lru_cache(maxsize=1)
def _index() -> Index:
    return Index()


@mcp.tool()
def search_sections(query: str, k: int = 6) -> list[dict]:
    """Hybrid (keyword + semantic) search over BNS sections. Returns section numbers, titles and snippets."""
    return [
        {"section": h.chunk.number, "title": h.chunk.title, "header": h.chunk.header, "snippet": h.chunk.text[:400]}
        for h in search(_index(), query, k=max(1, min(k, 20)))
    ]


@mcp.tool()
def get_section(number: str) -> dict:
    """Full text of one BNS section, e.g. number="103"."""
    s = _index().sections.get(f"BNS-{number.strip().upper()}")
    if not s:
        return {"error": f"BNS section {number} not found (valid: 1-358)"}
    return {"section": s.number, "header": section_header(s), "text": s.text, "pdf_page": s.page}


@mcp.tool()
def ask_bns(question: str) -> dict:
    """Answer a question from the BNS text using a local model. Every sentence is verified against
    the cited section by an NLI model; unverified sentences are removed. May abstain."""
    a = ask(_index(), question)
    return {
        "answer": a.answer or "No verified answer found in the BNS text.",
        "abstained": a.abstained,
        "verified_sentences": f"{sum(s.verdict == 'supported' for s in a.sentences)}/{len(a.sentences)}",
        "citations": [{"section": s.number, "title": s.title} for s in a.sources],
    }


def main() -> None:
    mcp.run()
