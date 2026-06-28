FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

COPY pyproject.toml uv.lock ./
COPY shared/ shared/
COPY project_financial/ project_financial/
COPY project_construction/ project_construction/

RUN uv sync --all-packages --no-dev --frozen

RUN mkdir -p data/chroma data/filings

EXPOSE 8000
