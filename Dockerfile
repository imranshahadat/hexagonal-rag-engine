# Multi-stage build: install uv, sync locked dependencies, run the app.
FROM python:3.12-slim AS builder

# uv is used for fast, lockfile-exact installs.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Install dependencies first (cached layer), then the project itself.
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --all-extras

# ---- runtime image ------------------------------------------------------------
FROM python:3.12-slim

# tesseract enables OCR of scanned PDF pages (INGEST_ENABLE_OCR=true);
# remove this layer if you ingest only digital PDFs.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY frontend ./frontend

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

EXPOSE 8000

# Launch the FastAPI backend + static frontend (run `python -m project6_1` for CLI health checks).
CMD ["uvicorn", "project6_1.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
