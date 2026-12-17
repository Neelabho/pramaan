import os

# Tests run without Ollama or the NLI model: BM25 only, no rewrite, no warm-up.
os.environ.setdefault("PRAMAAN_DENSE_WEIGHT", "0")
os.environ.setdefault("PRAMAAN_REWRITE", "0")
os.environ.setdefault("PRAMAAN_WARM_NLI", "0")
