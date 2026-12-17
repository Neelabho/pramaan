"""Sentence-level citation verification with a local NLI model.

Each answer sentence must cite sections like ``[103]``. For every sentence we
check, with a local NLI cross-encoder (BART-large-MNLI by default), whether the cited section text
entails it. Long sections are split into overlapping windows and the best
window wins. Sentences without a citation are checked against all retrieved
context but are marked ``uncited``.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from functools import lru_cache

from .config import settings

CITATION = re.compile(r"\[([^\[\]]{1,60})\]")
# "103", "106(1)", "64(2)(a)" -> the section number only; sub-section markers are dropped.
SECTION_NUM = re.compile(r"(?<![\d(])(\d{1,3}[A-Z]?)(?:\(\w{1,4}\))*")
WINDOW_CHARS = 2400
WINDOW_STRIDE = 1800


@dataclass
class SentenceCheck:
    text: str  # the sentence as shown, citations stripped
    citations: list[str]  # section numbers, e.g. ["103"]
    verdict: str = "unsupported"  # supported | unsupported | contradicted | uncited
    entailment: float = 0.0
    contradiction: float = 0.0
    evidence: str = ""  # the section id + window that scored best
    evidence_text: str = field(default="", repr=False)


ABBREV = re.compile(r"\b(s|ss|sec|secs|no|nos|rs|e\.g|i\.e|viz|cl|art|sub-s)\.$", re.IGNORECASE)
LEADING_CITES = re.compile(r"^((?:\[[^\[\]]{1,60}\]\s*)+)")


def split_sentences(answer: str) -> list[tuple[str, list[str]]]:
    """Split an answer into (sentence_without_citations, [section numbers]).

    Handles citations placed before or after the full stop ("... fine [103]." and "... fine. [103]")
    and abbreviations such as "s. 303" or "Rs. 5,000".
    """
    text = re.sub(r"\s+", " ", answer.replace("\n", " ")).strip()
    parts = re.split(r"(?<=[.!?])\s+(?=(?:\[|[A-Z0-9“\"(]))", text)
    merged: list[str] = []
    for p in parts:
        if merged and ABBREV.search(merged[-1]):
            merged[-1] += " " + p
            continue
        # Citations that open a part belong to the sentence before it.
        m = LEADING_CITES.match(p)
        if merged and m:
            merged[-1] += " " + m.group(1).strip()
            p = p[m.end() :].strip()
            if not p:
                continue
        merged.append(p)
    out = []
    for s in merged:
        cites: list[str] = []
        for group in CITATION.findall(s):
            cites.extend(n.upper() for n in SECTION_NUM.findall(group))
        clean = CITATION.sub("", s)
        clean = re.sub(r"\s+([.,;:!?])", r"\1", clean)
        clean = re.sub(r"\s{2,}", " ", clean).strip()
        if len(re.sub(r"[^A-Za-z]", "", clean)) >= 3:
            out.append((clean, list(dict.fromkeys(cites))))
    return out


def windows(text: str) -> list[str]:
    if len(text) <= WINDOW_CHARS:
        return [text]
    out = []
    for i in range(0, len(text), WINDOW_STRIDE):
        out.append(text[i : i + WINDOW_CHARS])
        if i + WINDOW_CHARS >= len(text):
            break
    return out


class NLI:
    """Lazily loaded NLI cross-encoder; thread-safe for the API server."""

    def __init__(self, model_name: str | None = None) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        name = model_name or settings.nli_model
        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(self.device).eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.ent, self.con = labels["entailment"], labels["contradiction"]
        self.lock = threading.Lock()

    def score(self, pairs: list[tuple[str, str]], batch: int = 16) -> list[tuple[float, float]]:
        """Return (P(entailment), P(contradiction)) for each (premise, hypothesis)."""
        out: list[tuple[float, float]] = []
        with self.lock, self.torch.inference_mode():
            for i in range(0, len(pairs), batch):
                prem, hyp = zip(*pairs[i : i + batch], strict=True)
                enc = self.tok(
                    list(prem), list(hyp), truncation="only_first", max_length=1024, padding=True, return_tensors="pt"
                ).to(self.device)
                probs = self.model(**enc).logits.float().softmax(-1).cpu()
                out.extend((float(p[self.ent]), float(p[self.con])) for p in probs)
        return out


@lru_cache(maxsize=1)
def get_nli() -> NLI:
    return NLI()


def verify(
    answer: str,
    cited_texts: dict[str, str],
    context_ids: list[str],
    nli: NLI | None = None,
    threshold: float | None = None,
) -> list[SentenceCheck]:
    """cited_texts maps a section number ("103") to its header + text."""
    nli = nli or get_nli()
    threshold = settings.support_threshold if threshold is None else threshold
    checks = [SentenceCheck(s, c) for s, c in split_sentences(answer)]
    pairs: list[tuple[str, str]] = []
    owners: list[tuple[int, str, str]] = []  # (check index, section, window)
    for ci, chk in enumerate(checks):
        targets = [n for n in chk.citations if n in cited_texts] or context_ids
        for n in targets:
            for w in windows(cited_texts.get(n, "")):
                pairs.append((w, chk.text))
                owners.append((ci, n, w))
    for (ci, n, w), (ent, con) in zip(owners, nli.score(pairs) if pairs else [], strict=True):
        chk = checks[ci]
        if ent > chk.entailment:
            chk.entailment, chk.evidence, chk.evidence_text = ent, n, w
        chk.contradiction = max(chk.contradiction, con)
    for chk in checks:
        cited_ok = any(n in cited_texts for n in chk.citations)
        if chk.entailment >= threshold:
            chk.verdict = "supported" if cited_ok else "uncited"
        elif chk.contradiction >= 0.5 and chk.entailment < 0.2:
            chk.verdict = "contradicted"
        else:
            chk.verdict = "unsupported"
    return checks
