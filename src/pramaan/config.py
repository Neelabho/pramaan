"""Runtime settings, read from environment variables with sensible local defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    return os.environ.get(f"PRAMAAN_{name}", default)


@dataclass(frozen=True)
class Settings:
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434"))
    chat_model: str = field(default_factory=lambda: _env("CHAT_MODEL", "qwen3:8b"))
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "qwen3-embedding:0.6b"))
    nli_model: str = field(default_factory=lambda: _env("NLI_MODEL", "facebook/bart-large-mnli"))
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", str(ROOT / "data"))))
    # Weights for reciprocal-rank fusion; see the retrieval ablation in the README.
    dense_weight: float = field(default_factory=lambda: float(_env("DENSE_WEIGHT", "8.0")))
    bm25_weight: float = field(default_factory=lambda: float(_env("BM25_WEIGHT", "1.0")))
    # Rewrite colloquial questions into statutory terms with the chat model before retrieval.
    rewrite: bool = field(default_factory=lambda: _env("REWRITE", "0") == "1")
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "6")))
    # A sentence counts as supported when its best entailment probability reaches this.
    support_threshold: float = field(default_factory=lambda: float(_env("SUPPORT_THRESHOLD", "0.5")))

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def sections_path(self) -> Path:
        return self.data_dir / "sections.jsonl"


settings = Settings()
