"""Evaluation suite.

retrieval: recall@k and MRR of gold sections (BM25-only mode needs no Ollama, so it runs in CI).
full: end-to-end answers, scored on facts, citations, verification and abstention.
"""

from __future__ import annotations

import json
import statistics
import time

from .config import ROOT, settings
from .index import Index

QUESTIONS = ROOT / "evals" / "questions.jsonl"


def load_questions(limit: int | None = None) -> list[dict]:
    qs = [json.loads(ln) for ln in QUESTIONS.read_text().splitlines() if ln.strip()]
    for q in qs:
        q.setdefault("answerable", True)
    return qs[:limit] if limit else qs


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


ABLATION = {  # name: (dense_weight, bm25_weight, rewrite)
    "bm25": (0.0, 1.0, False),
    "dense": (1.0, 0.0, False),
    "hybrid 1:1": (1.0, 1.0, False),
    "hybrid 8:1 (default)": (8.0, 1.0, False),
    "bm25 + rewrite": (0.0, 1.0, True),
    "dense + rewrite": (1.0, 0.0, True),
    "hybrid 8:1 + rewrite": (8.0, 1.0, True),
}


def run_retrieval(
    index: Index,
    qs: list[dict],
    k: int,
    use_dense: bool,
    weights: tuple[float, float, bool] | None = None,
    rewrites: dict | None = None,
) -> dict:
    from .retrieve import search

    dw, bw, rw = weights or (
        (settings.dense_weight, settings.bm25_weight, settings.rewrite) if use_dense else (0.0, 1.0, False)
    )
    rewrites = rewrites if rewrites is not None else {}
    hits_at_k, rr, rows = 0, 0.0, []
    answerable = [q for q in qs if q["answerable"]]
    for q in answerable:
        if rw and q["id"] not in rewrites:
            from .retrieve import rewrite_query

            rewrites[q["id"]] = rewrite_query(q["question"])
        hits = search(
            index,
            q["question"],
            k=k,
            use_dense=use_dense,
            dense_weight=dw,
            bm25_weight=bw,
            rewrite=rw,
            rewritten=rewrites.get(q["id"]),
        )
        nums = list(dict.fromkeys(h.chunk.number for h in hits))
        rank = next((i + 1 for i, n in enumerate(nums) if n in q["gold"]), None)
        hits_at_k += rank is not None
        rr += 1 / rank if rank else 0.0
        rows.append(
            {
                "id": q["id"],
                "style": q.get("style", "formal"),
                "gold": q["gold"],
                "retrieved": nums,
                "rank": rank,
                "rewritten": rewrites.get(q["id"]) if rw else None,
            }
        )
    n = len(answerable)
    colloq = [r for r in rows if r["style"] == "colloquial"]
    return {
        "suite": "retrieval",
        "mode": "hybrid" if use_dense else "bm25",
        "k": k,
        "n": n,
        f"recall@{k}": hits_at_k / n,
        "mrr": rr / n,
        "recall@1": sum(r["rank"] == 1 for r in rows) / n,
        "colloquial_recall": sum(r["rank"] is not None for r in colloq) / max(len(colloq), 1),
        "ipc_recall": sum(r["rank"] is not None for r in rows if r["style"] == "ipc")
        / max(sum(r["style"] == "ipc" for r in rows), 1),
        "misses": [r for r in rows if r["rank"] is None],
        "rows": rows,
    }


def _facts_ok(text: str, facts: list[list[str]]) -> bool:
    t = text.lower()
    return all(any(f.lower() in t for f in group) for group in facts)


def run_full(index: Index, qs: list[dict], model: str | None) -> dict:
    from .pipeline import ask

    rows = []
    for q in qs:
        t = time.perf_counter()
        a = ask(index, q["question"], model=model)
        secs = time.perf_counter() - t
        cited = {c for s in a.sentences if s.verdict == "supported" for c in s.citations}
        rows.append(
            {
                "id": q["id"],
                "answerable": q["answerable"],
                "abstained": a.abstained,
                "facts_ok": (not a.abstained) and _facts_ok(a.answer, q["facts"]),
                "cites_gold": bool(cited & set(q["gold"])),
                "sentences": len(a.sentences),
                "supported": sum(s.verdict == "supported" for s in a.sentences),
                "removed": sum(s.verdict in ("unsupported", "contradicted") for s in a.sentences),
                "seconds": round(secs, 2),
                "answer": a.answer,
                "raw": a.raw_answer,
            }
        )
        print(
            f"  {q['id']}: {'ABSTAIN' if a.abstained else 'ok'} facts={rows[-1]['facts_ok']} "
            f"{rows[-1]['supported']}/{rows[-1]['sentences']} verified {secs:.1f}s",
            flush=True,
        )

    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    drafted = sum(r["sentences"] for r in rows)
    lat = sorted(r["seconds"] for r in rows)
    return {
        "suite": "full",
        "model": model or settings.chat_model,
        "nli_model": settings.nli_model,
        "n_answerable": len(ans),
        "n_unanswerable": len(una),
        "answer_rate": sum(not r["abstained"] for r in ans) / max(len(ans), 1),
        "fact_accuracy": sum(r["facts_ok"] for r in ans) / max(len(ans), 1),
        "cites_gold_rate": sum(r["cites_gold"] for r in ans) / max(len(ans), 1),
        "abstention_accuracy": sum(r["abstained"] for r in una) / max(len(una), 1),
        "draft_sentences": drafted,
        "removed_by_verifier": sum(r["removed"] for r in rows) / max(drafted, 1),
        "latency_p50_s": statistics.median(lat) if lat else 0,
        "latency_p95_s": lat[int(0.95 * (len(lat) - 1))] if lat else 0,
        "rows": rows,
    }


def report_md(res: dict) -> str:
    if res["suite"] == "retrieval":
        k = res["k"]
        return (
            f"| mode | k | questions | recall@{k} | MRR |\n|---|---|---|---|---|\n"
            f"| {res['mode']} | {k} | {res['n']} | {_pct(res[f'recall@{k}'])} | {res['mrr']:.3f} |"
        )
    return (
        "| model | answer rate | fact accuracy | cites gold section | abstains when out of scope | "
        "draft sentences removed | p50 latency |\n|---|---|---|---|---|---|---|\n"
        f"| {res['model']} | {_pct(res['answer_rate'])} | {_pct(res['fact_accuracy'])} | "
        f"{_pct(res['cites_gold_rate'])} | {_pct(res['abstention_accuracy'])} | "
        f"{_pct(res['removed_by_verifier'])} | {res['latency_p50_s']:.1f}s |"
    )


def run_ablation(index: Index, qs: list[dict], k: int) -> tuple[str, dict]:
    lines = [
        f"| retriever | recall@1 | recall@{k} | colloquial recall@{k} | IPC-number recall@{k} | MRR |",
        "|---|---|---|---|---|---|",
    ]
    rewrites: dict = {}  # share one rewrite per question across configurations
    for name, w in ABLATION.items():
        r = run_retrieval(index, qs, k, use_dense=w[0] > 0, weights=w, rewrites=rewrites)
        lines.append(
            f"| {name} | {_pct(r['recall@1'])} | {_pct(r[f'recall@{k}'])} | "
            f"{_pct(r['colloquial_recall'])} | {_pct(r['ipc_recall'])} | {r['mrr']:.3f} |"
        )
    return "\n".join(lines), rewrites


def main(a) -> int:
    index = Index()
    qs = load_questions(a.limit)
    if a.suite == "ablation":
        table, rewrites = run_ablation(index, qs, settings.top_k)
        print(table)
        out = ROOT / "evals" / "results" / "retrieval-ablation.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(table + "\n")
        (out.parent / "rewrites.json").write_text(json.dumps(rewrites, indent=2, ensure_ascii=False))
        return 0
    if a.suite == "retrieval":
        res = run_retrieval(index, qs, k=settings.top_k, use_dense=not a.no_dense)
    else:
        res = run_full(index, qs, a.model)
    print(report_md(res))
    if res["suite"] == "retrieval" and res["misses"]:
        print("\nmisses:", ", ".join(f"{m['id']} (gold {m['gold']}, got {m['retrieved'][:4]})" for m in res["misses"]))
    out = (
        a.out
        or ROOT / "evals" / "results" / f"{res['suite']}-{res.get('mode', res.get('model', '')).replace(':', '_')}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"\nwrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    if res["suite"] == "retrieval" and res[f"recall@{res['k']}"] < a.min_recall:
        print(f"FAIL: recall@{res['k']} below {a.min_recall}")
        return 1
    return 0
