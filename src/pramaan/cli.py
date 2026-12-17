"""Command line: pramaan ingest | index | ask | serve | mcp | eval"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import ROOT, settings

ACTS = {"BNS": ("Bharatiya Nyaya Sanhita, 2023", ROOT / "data" / "raw" / "bns_2023.pdf")}


def cmd_ingest(_: argparse.Namespace) -> None:
    from .ingest import parse_act, write_jsonl

    sections = []
    for code, (title, pdf) in ACTS.items():
        secs = parse_act(pdf, code, title)
        print(f"{code}: {len(secs)} sections from {pdf.name}")
        sections.extend(secs)
    write_jsonl(sections, settings.sections_path)
    print(f"wrote {settings.sections_path}")


def cmd_index(_: argparse.Namespace) -> None:
    from .index import build
    from .ingest import read_jsonl

    n = build(read_jsonl(settings.sections_path))
    print(f"indexed {n} chunks with {settings.embed_model} -> {settings.index_dir}")


def cmd_ask(a: argparse.Namespace) -> None:
    from .index import Index
    from .pipeline import ask

    ans = ask(Index(), a.question, model=a.model, strict=not a.all)
    if a.json:
        print(json.dumps(ans.to_dict(), indent=2, ensure_ascii=False))
        return
    if ans.abstained:
        print("I could not find a verified answer in the BNS text.")
    else:
        print(ans.answer)
    print()
    marks = {"supported": "✓", "uncited": "~", "unsupported": "✗", "contradicted": "!"}
    for s in ans.sentences:
        print(f"  {marks[s.verdict]} {s.entailment:.2f} {s.text} {s.citations}")
    print("\nSources:", ", ".join(f"§{s.number} {s.title}" for s in ans.sources))
    print("Timings (ms):", {k: round(v) for k, v in ans.timings_ms.items()})


def cmd_serve(a: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run("pramaan.api:app", host=a.host, port=a.port, reload=False)


def cmd_mcp(_: argparse.Namespace) -> None:
    from .mcp_server import main

    main()


def cmd_eval(a: argparse.Namespace) -> None:
    from .evals import main

    sys.exit(main(a))


def main() -> None:
    p = argparse.ArgumentParser(prog="pramaan", description="Verified-citation RAG over Indian criminal law")
    sub = p.add_subparsers(required=True)
    sub.add_parser("ingest", help="parse act PDFs into sections.jsonl").set_defaults(fn=cmd_ingest)
    sub.add_parser("index", help="embed sections with Ollama").set_defaults(fn=cmd_index)
    q = sub.add_parser("ask", help="ask a question")
    q.add_argument("question")
    q.add_argument("--model")
    q.add_argument("--all", action="store_true", help="show unverified sentences too")
    q.add_argument("--json", action="store_true")
    q.set_defaults(fn=cmd_ask)
    s = sub.add_parser("serve", help="run the web app and REST API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)
    sub.add_parser("mcp", help="run the MCP server over stdio").set_defaults(fn=cmd_mcp)
    e = sub.add_parser("eval", help="run the evaluation suite")
    e.add_argument("--suite", choices=["retrieval", "ablation", "full"], default="retrieval")
    e.add_argument("--model")
    e.add_argument("--no-dense", action="store_true", help="BM25 only (no Ollama needed)")
    e.add_argument("--limit", type=int)
    e.add_argument("--out", type=Path)
    e.add_argument("--min-recall", type=float, default=0.0, help="fail if recall@k is below this")
    e.set_defaults(fn=cmd_eval)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
