FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
COPY data ./data
COPY evals ./evals
RUN uv sync --locked --no-dev
# Pre-fetch the verifier so the first question isn't slow.
RUN uv run python -c "from transformers import pipeline; pipeline('zero-shot-classification', model='facebook/bart-large-mnli')"
EXPOSE 8000
CMD ["uv", "run", "--no-sync", "pramaan", "serve", "--host", "0.0.0.0", "--port", "8000"]
