# Pramaan · प्रमाण

**Ask India's new criminal code a question. Every sentence of the answer is checked against the section it cites, on your own machine.**

Pramaan is a retrieval-augmented QA system over the **Bharatiya Nyaya Sanhita, 2023 (BNS)**, the law that replaced the Indian Penal Code on 1 July 2024. Most RAG demos stop at "the model added citations". Pramaan goes one step further: a local NLI model reads each cited section and **removes any sentence the statute does not actually support**, and the system **abstains** when nothing survives.

![Pramaan answering a colloquial question with section citations](docs/screenshot.jpg)

It runs fully offline on a laptop (built and measured on a 24 GB M-series Mac): no API keys, no cloud, no per-query cost.


## What it does

- **Web app**: ask in plain English ("someone grabbed my phone and ran"), get a short answer, hover a sentence to see the words it rests on in the source section, and open the verification report.
- **REST API** (FastAPI, OpenAPI docs at `/docs`): `/api/ask`, a streaming `/api/ask/stream` (SSE), `/api/search`, `/api/sections/{n}`.
- **MCP server**: exposes `search_sections`, `get_section` and `ask_bns` to Claude Desktop, Cursor or any MCP client.
- **Old IPC numbers work**: "What is IPC 420 now?" is mapped to BNS §318 through a 60-row crosswalk. Every row is unit-tested against the BNS section title.
- **Evaluation suite** with an ablation of retrievers and a CI gate.

## How it works

```
question ──► explicit refs ("section 304", "IPC 420" → §318)
         ├─► BM25 (lexical)            ┐
         └─► qwen3-embedding:0.6b      ┘─ reciprocal-rank fusion (8:1, dense-heavy) ─► top 6 sections
                                                                        │
             qwen3:8b drafts ≤5 sentences, each ending in [section]  ◄──┘
                                                                        │
   BART-large-MNLI: P(entailment | cited section, sentence) per sentence (sliding windows over long sections)
                                                                        │
          keep ≥ 0.5 ─► verified answer        drop the rest ─► shown, struck through, in the report
          nothing kept ─► abstain ("no verified answer in the BNS text")
```

Details that mattered, each found by the evals:

| Problem the evals exposed | Fix |
|---|---|
| Keyword search misses lay phrasing ("grabbed my phone" ≠ "snatching"): BM25 found the gold section for only 27% of colloquial questions | Dense retrieval with `qwen3-embedding:0.6b` (100%) fused with BM25 as a tie-breaker |
| The model cited sub-sections like `[106(1)]`, which parsed as sections 106 *and* 1, so verification failed | Citation parser keeps the section, drops sub-section markers |
| Sections were cut at 2,400 characters, so the model said "the punishment isn't stated" (it's in the last sub-section) | Whole sections, best-ranked first, within a 24k-character budget |
| "IPC 302" keyword-matched BNS §302 (an unrelated offence) | IPC numbers are mapped, then removed from the keyword query |
| The verifier rejected true sentences about victims "of an offence under section 64" because it doesn't know §64 is rape | Cross-references in the premise are expanded with the cited section's title |
| "hit-and-run" and "sedition" never appear in the statute | A small glossary adds the statute's own wording |

The PDF parser reads India Code's official PDF. It parses the "Arrangement of Sections" first, then walks the body looking for each section in order, so amendment footnotes (`1. Subs. by Act…`) are never mistaken for sections. It recovers all 358 sections, their chapters and sub-headings, plus the Statement of Objects and Reasons. Tests pin this down.

## Results

80 hand-written questions in [`evals/questions.jsonl`](evals/questions.jsonl): 55 formal, 15 colloquial, 5 using old IPC numbers, and 10 out of scope (bail procedure, income tax, helmet fines…) that should be refused. Every gold fact was checked to appear in its gold section.

### Retrieval ablation (k = 6 sections)

| retriever | recall@1 | recall@6 | colloquial recall@6 | IPC-number recall@6 | MRR |
|---|---|---|---|---|---|
| bm25 | 60.0% | 84.0% | 26.7% | 100.0% | 0.700 |
| dense | 84.0% | 100.0% | 100.0% | 100.0% | 0.905 |
| hybrid 1:1 | 80.0% | 93.3% | 66.7% | 100.0% | 0.849 |
| hybrid 8:1 (default) | 84.0% | 100.0% | 100.0% | 100.0% | 0.902 |
| bm25 + rewrite | 61.3% | 86.7% | 33.3% | 100.0% | 0.715 |
| dense + rewrite | 84.0% | 98.7% | 93.3% | 100.0% | 0.898 |
| hybrid 8:1 + rewrite | 82.7% | 98.7% | 93.3% | 100.0% | 0.896 |

Two findings worth stating plainly:

- **Hybrid fusion at 1:1 is worse than dense alone** (93% vs 100%), because BM25's confident misses on lay phrasing outvote the embedding model. Weighting dense 8:1 keeps BM25 only as a tie-breaker.
- **LLM query rewriting made retrieval worse.** Asked to rewrite questions "in the statute's terms", `qwen3:8b` copied the prompt's example terms. "Selling milk mixed with water" became "criminal breach of trust by selling adulterated milk". It ships switched off (`PRAMAAN_REWRITE=1` turns it on). The rewrites are saved in `evals/results/rewrites.json`.

### End to end (qwen3:8b + BART-large-MNLI verifier)

| model | answer rate (75 in scope) | fact accuracy | cites a gold section | refuses out-of-scope (10) | draft sentences removed | p50 latency |
|---|---|---|---|---|---|---|
| qwen3:8b | 96.0% | 88.0% | 93.3% | 90.0% | 19.3% | 7.5 s |

The fixes in the table above came from reading this eval's failures. Between the first full run and this one they raised the answer rate from 92.0% to 96.0% and fact accuracy from 85.3% to 88.0%.

- *Fact accuracy*: the verified answer contains every required fact (e.g. "seven years" for cheating under §318).
- *Draft sentences removed*: the share of the model's sentences the verifier refused to show. These are the hallucinations, misapplied sections and unsupported claims a plain RAG system would have shown the user.

Reproduce: `pramaan eval --suite ablation` and `pramaan eval --suite full`. CI runs the unit tests plus a BM25-only retrieval gate (no model server needed) on every push.

## Run it

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com).

```bash
ollama pull qwen3:8b && ollama pull qwen3-embedding:0.6b
uv sync
uv run pramaan serve            # http://127.0.0.1:8000
```

The parsed sections and the embedding index are committed, so there is nothing to build. To rebuild from the PDF: `uv run pramaan ingest && uv run pramaan index`. The verifier (`facebook/bart-large-mnli`, 1.6 GB) downloads from Hugging Face on first use.

The CLI:

```bash
uv run pramaan ask "What is IPC 420 called now, and what is the punishment?"
uv run pramaan ask "Is attempting suicide still a crime?" --all    # also show the sentences that were removed
```

With Docker (Ollama included, models pulled on first start):

```bash
docker compose up
```

### Use it from Claude Desktop / Cursor (MCP)

```json
{
  "mcpServers": {
    "pramaan": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/pramaan", "pramaan", "mcp"]
    }
  }
}
```

### Configuration

Set these as environment variables.

| Variable | Default |
|---|---|
| `PRAMAAN_CHAT_MODEL` | `qwen3:8b` (any Ollama chat model; `qwen3:4b` is faster) |
| `PRAMAAN_EMBED_MODEL` | `qwen3-embedding:0.6b` |
| `PRAMAAN_NLI_MODEL` | `facebook/bart-large-mnli` |
| `PRAMAAN_SUPPORT_THRESHOLD` | `0.5` |
| `PRAMAAN_DENSE_WEIGHT` / `PRAMAAN_BM25_WEIGHT` | `8` / `1` |
| `PRAMAAN_OLLAMA_URL` | `http://localhost:11434` |

## Project layout

```
src/pramaan/
  ingest.py      India Code PDF → sections (TOC-guided, footnote-safe)
  index.py       section-aware chunking, embedding index
  bm25.py        dependency-free Okapi BM25
  retrieve.py    refs + IPC crosswalk + glossary + RRF fusion
  verify.py      sentence splitting, citation parsing, NLI verification
  pipeline.py    retrieve → generate → verify, streaming events
  api.py         FastAPI app + static web UI (web/)
  mcp_server.py  MCP tools
  evals.py       retrieval, ablation and end-to-end suites
data/            source PDF, parsed sections, index, IPC→BNS crosswalk
evals/           questions and saved results
```

## Limits

- **Not legal advice.** It answers from one statute. Procedure (bail, FIRs, chargesheets) lives in the BNSS, and evidence rules in the BSA. Neither is indexed yet, so those questions are refused.
- The verifier checks that the cited text *entails* a sentence. That is strict: it rejects sentences that apply the law to the asker's facts ("the shopkeeper is guilty…"), and it can still pass a true but irrelevant sentence.
- The IPC→BNS crosswalk covers the 60 most-searched sections, not all 511.
- Source: BNS text as on 6 October 2025, from [India Code](https://www.indiacode.nic.in). Indian Acts may be reproduced freely (Copyright Act, 1957, s. 52(1)(q)).

## License

MIT
