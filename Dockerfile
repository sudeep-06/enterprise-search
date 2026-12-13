FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    QDRANT_LOCAL_PATH=/data/qdrant

WORKDIR /app

COPY pyproject.toml ./
COPY src ./src
RUN pip install --upgrade pip && pip install .

COPY scripts ./scripts

RUN useradd --create-home --uid 1000 app && mkdir -p /data && chown -R app:app /data /app
USER app

EXPOSE 8080
CMD ["uvicorn", "entsearch.api:app", "--host", "0.0.0.0", "--port", "8080"]
