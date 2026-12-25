FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    QDRANT_LOCAL_PATH=/data/qdrant \
    UPLOAD_DIR=/data/uploads \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

COPY pyproject.toml ./
COPY src ./src
RUN pip install --upgrade pip && pip install .

COPY streamlit_app.py ./
COPY .streamlit ./.streamlit
COPY config ./config
COPY data/sample_docs.jsonl ./data/sample_docs.jsonl
COPY scripts ./scripts

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /data/uploads \
    && chown -R app:app /data /app
USER app

EXPOSE 8501

# Streamlit UI (primary deployment). Cloud Run sets PORT; compose defaults to 8501.
# For the JSON API instead: uvicorn entsearch.api:app --host 0.0.0.0 --port 8080
CMD ["sh", "-c", "streamlit run streamlit_app.py --server.port ${PORT:-8501} --server.address 0.0.0.0"]
