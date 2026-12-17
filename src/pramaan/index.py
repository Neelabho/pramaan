"""Build and load the hybrid (BM25 + dense) index over act sections."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from . import ollama
from .bm25 import BM25
from .config import settings
from .ingest import Section, read_jsonl

MAX_CHUNK_CHARS = 1400


@dataclass
class Chunk:
    id: str  # "BNS-103#0"
    section_id: str  # "BNS-103"
    act: str
    number: str
    title: str
    header: str
    text: str
    page: int

    @property
    def full(self) -> str:
        return f"{self.header}\n{self.text}"


def section_header(s: Section) -> str:
    if s.number == "SOR":
        return f"{s.act_title} — Statement of Objects and Reasons"
    where = f"Chapter {s.chapter}: {s.chapter_title.title()}" if s.chapter else ""
    if s.subheading:
        where += f" — {s.subheading}"
    return f"{s.act} Section {s.number}. {s.title} ({where})"


def chunk_section(s: Section) -> list[Chunk]:
    paras = s.text.split("\n")
    groups: list[list[str]] = [[]]
    size = 0
    for p in paras:
        if groups[-1] and size + len(p) > MAX_CHUNK_CHARS:
            groups.append([])
            size = 0
        groups[-1].append(p)
        size += len(p)
    header = section_header(s)
    out = []
    for k, g in enumerate(groups):
        h = header if k == 0 else f"{header} (continued, part {k + 1})"
        out.append(Chunk(f"{s.id}#{k}", s.id, s.act, s.number, s.title, h, "\n".join(g), s.page))
    return out


def build(sections: list[Section], out_dir: Path | None = None) -> int:
    out_dir = out_dir or settings.index_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks = [c for s in sections for c in chunk_section(s)]
    vecs = ollama.embed([c.full for c in chunks])
    np.save(out_dir / "dense.npy", vecs)
    with (out_dir / "chunks.jsonl").open("w") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    (out_dir / "meta.json").write_text(
        json.dumps({"embed_model": settings.embed_model, "chunks": len(chunks), "dim": int(vecs.shape[1])}, indent=2)
    )
    return len(chunks)


class Index:
    def __init__(self, index_dir: Path | None = None, sections_path: Path | None = None) -> None:
        d = index_dir or settings.index_dir
        self.chunks = [Chunk(**json.loads(ln)) for ln in (d / "chunks.jsonl").read_text().splitlines()]
        self.meta = json.loads((d / "meta.json").read_text())
        dense_path = d / "dense.npy"
        self.dense = np.load(dense_path) if dense_path.exists() else None
        self.sections = {s.id: s for s in read_jsonl(sections_path or settings.sections_path)}
        self.by_section: dict[str, list[int]] = {}
        for i, c in enumerate(self.chunks):
            self.by_section.setdefault(c.section_id, []).append(i)

    @cached_property
    def bm25(self) -> BM25:
        return BM25([c.full for c in self.chunks])
