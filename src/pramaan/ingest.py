"""Parse an India Code act PDF into structured sections.

India Code PDFs share one layout: a cover, an "ARRANGEMENT OF SECTIONS"
table of contents (chapters and numbered section titles), then the enacted
text where each section starts with ``<n>. <title>.—``. The parser reads the
table of contents first, then walks the body looking for each section in
order, which keeps footnotes such as ``1. Subs. by Act ...`` from being
mistaken for section starts.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import pymupdf

TOC_SECTION = re.compile(r"^(\d+[A-Z]?)\.\s+(.*)$")
CHAPTER = re.compile(r"^CHAPTER\s+([IVXLC]+[A-Z]?)\s*$")
SUBHEADING = re.compile(r"^Of [a-z]")
FOOTNOTE = re.compile(r"^\d+\.\s+(Subs\.|Ins\.|Omitted|The words|\d{1,2}(st|nd|rd|th)\s+\w+,\s+\d{4})")


@dataclass
class Section:
    act: str  # short code, e.g. "BNS"
    act_title: str
    number: str  # "103", or "SOR" for the statement of objects
    title: str
    chapter: str  # e.g. "VI"
    chapter_title: str
    subheading: str  # e.g. "Of theft"; empty when the chapter has none
    text: str
    page: int  # 1-based page where the section starts

    @property
    def id(self) -> str:
        return f"{self.act}-{self.number}"


def _clean_page(text: str) -> list[str]:
    lines = [ln.rstrip() for ln in text.splitlines()]
    # Drop the printed page number (first non-empty line) and the IndiaCode footer.
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and lines[0].strip().isdigit():
        lines.pop(0)
    return [ln for ln in lines if ln.strip() and ln.strip() != "IndiaCode"]


def _read_pages(pdf_path: Path) -> list[list[str]]:
    with pymupdf.open(pdf_path) as doc:
        return [_clean_page(page.get_text()) for page in doc]


def _parse_toc(pages: list[list[str]]) -> tuple[list[tuple[str, str, str, str, str]], int]:
    """Return [(number, title, chapter, chapter_title, subheading)] and the body's first page index."""
    entries: list[tuple[str, str, str, str, str]] = []
    chapter, chapter_title, sub = "", "", ""
    in_toc = False
    pending_chapter = False
    for p, lines in enumerate(pages):
        if not in_toc:
            if any("ARRANGEMENT OF SECTIONS" in ln for ln in lines):
                in_toc = True
            else:
                continue
        if any(ln.strip().startswith("BE it enacted") for ln in lines):
            return entries, p
        for raw in lines:
            ln = raw.strip()
            if m := CHAPTER.match(ln):
                chapter, chapter_title, sub, pending_chapter = m.group(1), "", "", True
                continue
            if SUBHEADING.match(ln):
                sub, pending_chapter = ln, False
                continue
            if pending_chapter and not TOC_SECTION.match(ln):
                if ln != "SECTIONS":
                    chapter_title = f"{chapter_title} {ln}".strip()
                continue
            pending_chapter = False
            if m := TOC_SECTION.match(ln):
                entries.append((m.group(1), m.group(2).strip(), chapter, chapter_title, sub))
            elif entries and ln not in ("SECTIONS", "________") and not ln.startswith("THE "):
                num, title, *rest = entries[-1]
                entries[-1] = (num, f"{title} {ln}".strip(), *rest)
    raise ValueError("Could not find the start of the enacted text")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def parse_act(pdf_path: Path, act: str, act_title: str) -> list[Section]:
    pages = _read_pages(pdf_path)
    toc, body_start = _parse_toc(pages)

    # Flatten the body into (page, line) so we can search sequentially.
    body: list[tuple[int, str]] = []
    for p in range(body_start, len(pages)):
        body.extend((p + 1, ln) for ln in pages[p])

    # Stop before the Statement of Objects and Reasons, keep it as its own document.
    sor_at = next((i for i, (_, ln) in enumerate(body) if "STATEMENT OF OBJECTS AND REASONS" in ln), None)
    sor_lines = body[sor_at:] if sor_at is not None else []
    if sor_at is not None:
        body = body[:sor_at]

    starts: list[int] = []
    cursor = 0
    for number, title, *_ in toc:
        head = _norm(title)[:20]
        pattern = re.compile(rf"^\s*{re.escape(number)}\.\s*(.*)$")
        for i in range(cursor, len(body)):
            m = pattern.match(body[i][1])
            if not m:
                continue
            # The section title may wrap onto the next line before the dash.
            window = m.group(1) + " " + (body[i + 1][1] if i + 1 < len(body) else "")
            if _norm(window).startswith(head[:8]):
                starts.append(i)
                cursor = i + 1
                break
        else:
            raise ValueError(f"Section {number} ({title!r}) not found in body")

    sections: list[Section] = []
    for k, (number, title, chapter, chapter_title, sub) in enumerate(toc):
        a, b = starts[k], (starts[k + 1] if k + 1 < len(starts) else len(body))
        lines = [ln for _, ln in body[a:b] if not FOOTNOTE.match(ln.strip())]
        # Drop a trailing chapter heading that belongs to the next section.
        while lines and (
            CHAPTER.match(lines[-1].strip()) or lines[-1].strip().isupper() or SUBHEADING.match(lines[-1].strip())
        ):
            lines.pop()
        text = _join_lines(lines)
        sections.append(Section(act, act_title, number, title, chapter, chapter_title, sub, text, body[a][0]))

    if sor_lines:
        text = _join_lines([ln for _, ln in sor_lines])
        sections.append(
            Section(act, act_title, "SOR", "Statement of Objects and Reasons", "", "", "", text, sor_lines[0][0])
        )
    return sections


def _join_lines(lines: list[str]) -> str:
    """Join PDF lines into paragraphs: a new paragraph starts at clause markers."""
    out: list[str] = []
    for raw in lines:
        ln = raw.strip()
        starts_block = bool(re.match(r"^(\(\w{1,4}\)|Explanation|Illustration|Provided|Exception|\d+[A-Z]?\.)", ln))
        if out and not starts_block:
            out[-1] = f"{out[-1]} {ln}"
        else:
            out.append(ln)
    text = "\n".join(out)
    text = re.sub(r"(?<=[a-z,])(\d{1,2})(?=\s)", "", text)  # inline footnote markers like "date1 as"
    return re.sub(r"[ \t]+", " ", text).strip()


def write_jsonl(sections: list[Section], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for s in sections:
            f.write(json.dumps(asdict(s) | {"id": s.id}, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[Section]:
    sections = []
    for line in path.read_text().splitlines():
        d = json.loads(line)
        d.pop("id", None)
        sections.append(Section(**d))
    return sections
