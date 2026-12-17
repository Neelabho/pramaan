"""End-to-end question answering: retrieve, generate, verify."""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field

from . import ollama, prompts
from .config import settings
from .index import Index, section_header
from .retrieve import Hit, ipc_to_bns, search
from .verify import SentenceCheck, verify

ABSTAIN = "NOT_IN_SOURCES"


@dataclass
class Source:
    section_id: str
    number: str
    title: str
    header: str
    text: str
    page: int
    retrievers: list[str]


@dataclass
class Answer:
    question: str
    answer: str  # verified answer text, shown to users
    raw_answer: str  # what the model wrote
    abstained: bool
    sentences: list[SentenceCheck]
    sources: list[Source]
    model: str
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def supported_ratio(self) -> float:
        if not self.sentences:
            return 0.0
        return sum(s.verdict == "supported" for s in self.sentences) / len(self.sentences)

    def to_dict(self) -> dict:
        d = asdict(self)
        for s in d["sentences"]:
            s.pop("evidence_text", None)
        d["supported_ratio"] = round(self.supported_ratio, 3)
        return d


def _sources(index: Index, hits: list[Hit]) -> list[Source]:
    by_sec: dict[str, Source] = {}
    for h in hits:
        sid = h.chunk.section_id
        if sid in by_sec:
            by_sec[sid].retrievers = sorted(set(by_sec[sid].retrievers) | set(h.sources))
            continue
        s = index.sections[sid]
        by_sec[sid] = Source(sid, s.number, s.title, section_header(s), s.text, s.page, list(h.sources))
    return list(by_sec.values())


def _context(sources: list[Source], per_section: int = 6000, budget: int = 24000) -> str:
    """Whole sections where possible (punishments often sit in the last sub-section), best-ranked first."""
    parts, used = [], 0
    for s in sources:
        room = min(per_section, budget - used)
        if room < 400:
            break
        body = s.text if len(s.text) <= room else s.text[:room] + " …"
        parts.append(f"[{s.number}] {s.header}\n{body}")
        used += len(body)
    return "\n\n".join(parts)


XREF = re.compile(r"\bsection (\d{1,3}[A-Z]?)\b(?! of the Bharatiya Nagarik| of Bharatiya Nagarik)")


def _premise(index: Index, s: Source, ipc_notes: dict[str, str]) -> str:
    """Text the verifier checks against: the section, with cross-references named
    ("section 64" -> "section 64 (Punishment for rape)") and any IPC mapping used."""

    def name(m: re.Match) -> str:
        ref = index.sections.get(f"BNS-{m.group(1)}")
        return f"{m.group(0)} ({ref.title.rstrip('.')})" if ref else m.group(0)

    text = XREF.sub(name, s.text)
    note = ipc_notes.get(s.number, "")
    return f"{note}{s.header}\n{text}"


def _ipc_notes(index: Index, question: str) -> dict[str, str]:
    notes: dict[str, str] = {}
    for ipc, bns in ipc_to_bns(question):
        title = index.sections[f"BNS-{bns}"].title.rstrip(".")
        notes[bns] = notes.get(bns, "") + f"IPC section {ipc} corresponds to BNS section {bns} ({title}). "
    return notes


def prepare(index: Index, question: str, k: int | None = None) -> tuple[list[Source], list[dict], float]:
    t = time.perf_counter()
    hits = search(index, question, k=k)
    sources = _sources(index, hits)
    note = ""
    if notes := _ipc_notes(index, question):
        note = (
            "Note: the question uses old Indian Penal Code (IPC) numbers. "
            + "".join(notes.values())
            + "Answer with the BNS section numbers.\n\n"
        )
    messages = [
        {"role": "system", "content": prompts.SYSTEM},
        {"role": "user", "content": note + prompts.user_prompt(question, _context(sources))},
    ]
    return sources, messages, (time.perf_counter() - t) * 1000


def finish(
    question: str,
    raw: str,
    sources: list[Source],
    model: str,
    timings: dict[str, float],
    strict: bool = True,
    index: Index | None = None,
) -> Answer:
    t = time.perf_counter()
    raw = raw.strip()
    if ABSTAIN in raw or not raw:
        timings["verify"] = 0.0
        return Answer(question, "", raw, True, [], sources, model, timings)
    notes = _ipc_notes(index, question) if index else {}
    texts = {s.number: _premise(index, s, notes) if index else f"{s.header}\n{s.text}" for s in sources}
    checks = verify(raw, texts, [s.number for s in sources])
    timings["verify"] = (time.perf_counter() - t) * 1000
    kept = [c for c in checks if c.verdict == "supported"] if strict else checks
    abstained = not any(c.verdict == "supported" for c in checks)
    text = " ".join(f"{c.text} [{', '.join(c.citations)}]" if c.citations else c.text for c in kept)
    return Answer(question, "" if abstained else text, raw, abstained, checks, sources, model, timings)


def ask(index: Index, question: str, model: str | None = None, k: int | None = None, strict: bool = True) -> Answer:
    model = model or settings.chat_model
    sources, messages, t_ret = prepare(index, question, k)
    t = time.perf_counter()
    raw = ollama.chat(messages, model=model)
    timings = {"retrieve": t_ret, "generate": (time.perf_counter() - t) * 1000}
    return finish(question, raw, sources, model, timings, strict, index)


def ask_stream(index: Index, question: str, model: str | None = None, k: int | None = None) -> Iterator[dict]:
    """Yield events: sources, token..., answer (verified)."""
    model = model or settings.chat_model
    sources, messages, t_ret = prepare(index, question, k)
    yield {"type": "sources", "sources": [asdict(s) for s in sources]}
    t = time.perf_counter()
    raw = []
    for piece in ollama.chat_stream(messages, model=model):
        raw.append(piece)
        yield {"type": "token", "text": piece}
    timings = {"retrieve": t_ret, "generate": (time.perf_counter() - t) * 1000}
    yield {"type": "answer", "answer": finish(question, "".join(raw), sources, model, timings, index=index).to_dict()}
