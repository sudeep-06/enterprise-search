# Enterprise RAG Search System

A locally deployable, evaluation-driven Enterprise Retrieval-Augmented Generation (RAG) system built with Python, Qdrant, Ollama, and hybrid information retrieval.

The system combines vector-based semantic search, lexical retrieval, reranking, local LLM inference, and citation-aware answer generation to retrieve relevant enterprise knowledge and produce grounded responses.

It also includes a reproducible evaluation pipeline, checkpoint-based recovery, API deployment, and automated regression tests.

## Key Highlights

- Hybrid retrieval combining semantic and lexical relevance.
- Qdrant vector database for document storage and retrieval.
- Local embedding inference using `nomic-embed-text` (768 dimensions).
- Local answer generation using `qwen2.5:3b`.
- Lexical reranking to improve document relevance.
- Context-aware answer generation.
- Citation-aware response generation and validation.
- Refusal handling for unsupported questions.
- Checkpoint-based evaluation recovery.
- Docker-based API and database deployment.
- Automated testing and evaluation reporting.

## Architecture

```text
                 USER QUERY
                      |
                      v
             Enterprise Search API
                      |
                      v
              Query Processing
                      |
                      v
              Hybrid Retrieval
               /           \
              /             \
      Semantic Search    Lexical Search
              \             /
               \           /
                      |
                      v
                Rank Fusion
                      |
                      v
               Lexical Reranker
                      |
                      v
              Top-K Context
                      |
                      v
              Local Ollama LLM
                      |
                      v
             Citation Validation
                      |
                      v
              Grounded Response
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| API layer | FastAPI |
| Vector database | Qdrant |
| Embedding model | nomic-embed-text |
| Embedding dimensions | 768 |
| Generation model | Qwen 2.5 3B |
| Local inference | Ollama |
| Retrieval | Hybrid search |
| Reranking | Lexical reranking |
| Containerization | Docker |
| Testing | Pytest |
| Code quality | Ruff |

## Project Structure

The following is a conceptual overview. Consult the repository for the exact current directory structure.

```text
enterprise-rag/
│
├── src/
│   └── entsearch/
│       ├── answer.py
│       ├── cli.py
│       ├── config.py
│       ├── embeddings.py
│       ├── eval/
│       │   ├── generation.py
│       │   └── run.py
│       ├── ingest.py
│       ├── rerank.py
│       ├── service.py
│       └── store.py
│
├── data/
│   └── questions.jsonl
│
├── results/
│
├── scripts/
│   ├── build_portfolio_deck.py
│   └── compare_evals.py
│
├── tests/
│
├── docs/
│   ├── portfolio-presentation.md
│   └── portfolio-deck.pptx
│
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## System Requirements

Recommended development environment:

- Python 3.11
- Docker Desktop
- Ollama
- Qdrant
- Git
- macOS, Linux, or a compatible Windows environment

Local LLM inference requires sufficient available RAM. Performance depends on the model, context length, hardware, and concurrent workloads.

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd enterprise-rag
```

### 2. Create a virtual environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

If the project dependency configuration is available through `pyproject.toml`:

```bash
uv sync
```

Alternatively, use the repository's requirements file:

```bash
pip install -r requirements.txt
```

Use the dependency method supported by the current project configuration.

### 4. Configure environment variables

```bash
cp .env.example .env
```

Configure the local model endpoint, Qdrant connection, collection names, and other settings according to `src/entsearch/config.py`.

Do not commit `.env` or actual credentials.

### 5. Install local models

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:3b
```

Start Ollama if it is not already running:

```bash
ollama serve
```

### 6. Start the services

```bash
docker compose up -d
```

Verify:

```bash
docker ps
```

The recorded deployment uses:

| Service | Port |
|---|---:|
| Enterprise Search API | 8090 |
| Qdrant HTTP API | 6333 |
| Qdrant gRPC | 6334 |

### 7. Verify the deployment

API health:

```bash
curl http://localhost:8090/health
```

Qdrant collections:

```bash
curl http://localhost:6333/collections
```

API documentation, if Swagger is enabled:

```text
http://localhost:8090/docs
```

## Running the Search System

The system exposes an API and a command-line evaluation interface.

To inspect available CLI operations:

```bash
uv run entsearch --help
```

To inspect the available API endpoints, open:

```text
http://localhost:8090/docs
```

Use the documented ingestion and query endpoints to index documents and submit search requests.

## Evaluation Framework

The project includes an evaluation pipeline designed to measure retrieval quality, answer grounding, citation behavior, refusal rates, and latency.

### Running an evaluation

Example based on the recorded evaluation configuration:

```bash
uv run entsearch eval \
  --questions data/questions.jsonl \
  --modes hybrid \
  --top-k 8 \
  --out results/demo-evaluation.jsonl \
  --checkpoint-dir results/demo-checkpoints \
  --retries 2
```

Evaluation runs support checkpoint recovery, allowing completed question results to be preserved and long-running evaluations to resume.

### Evaluation metrics

| Metric | Purpose |
|---|---|
| Recall@8 | Measures whether relevant documents appear in the retrieved top eight |
| nDCG@8 | Evaluates ranking quality with position-sensitive relevance |
| MRR | Measures the rank position of the first relevant result |
| Context precision | Measures relevance of retrieved context |
| Context recall | Measures coverage of relevant context |
| Citation validity | Measures citation correctness under the evaluation rules |
| Citation coverage | Measures citation coverage in generated answers |
| Unverified rate | Measures responses flagged for unverifiable citations |
| Refusal rate | Measures how often the system declines to answer |
| p50/p95 latency | Measures median and tail response latency |

## Benchmark Results

The following results are from the recorded 500-question local evaluation runs.

| Metric | Baseline | Improved |
|---|---:|---:|
| Document Recall@8 | 0.735 | **0.803** |
| nDCG@8 | 0.624 | **0.752** |
| MRR | 0.622 | **0.770** |
| Context Precision | 0.314 | **0.404** |
| Context Recall | 0.694 | **0.803** |
| Citation Validity | 0.670 | **0.812** |
| Citation Coverage | 0.670 | **0.812** |
| Unverified Rate | 0.000 | 0.002 |
| Refusals | 223/500 | **162/500** |

### Key improvements

1. Improved lexical ranking by combining hybrid rank information and lexical word coverage.
2. Increased the prompt context limit from six to eight chunks.
3. Added a refusal recheck to reduce unnecessary refusals when relevant evidence is already available.
4. Improved citation coverage through a citation-aware answer rewrite.
5. Added checkpoint recovery and resumable evaluation execution.

### Refusal analysis

The initial evaluation recorded 223 refusals out of 500 questions.

Investigation identified several causes:

- Generation failures despite relevant evidence being retrieved.
- Retrieval failures where the relevant document was absent from the top results.
- Questions without sufficient supporting ground truth.
- Partial retrieval and generation failures.

After the improvements, refusals decreased to 162/500.

The remaining refusals are not all equivalent: retrieval failures and generation failures still require separate treatment.

### Known limitations

- Retrieval still misses relevant gold documents in some queries.
- Some generation refusals remain despite available context.
- One answer in the final evaluation was flagged for an unverified citation marker.
- The evaluation includes 30 questions without established ground truth.
- Factuality evaluation uses a lexical-overlap proxy rather than an independent LLM judge.
- The benchmark is based on a specific corpus and should not be interpreted as universal enterprise performance.
- The project has not yet been validated under real multi-user production workloads.

## Testing and Code Quality

The recorded final regression run reported:

- 84 automated tests passed.
- Ruff checks passed.
- Qdrant health verified.
- Both collections verified with 87,147 points each.
- API and Qdrant containers running.
- Docker deployment health checked.

Run the test suite:

```bash
uv run pytest
```

Run Ruff:

```bash
uv run ruff check src tests scripts
```

## Data and Security

- Local model inference avoids sending prompts to a paid hosted LLM provider in the recorded evaluation configuration.
- Environment-specific credentials must remain outside version control.
- `.env`, local datasets, evaluation outputs, model caches, and virtual environments should not be committed.
- Qdrant access should be restricted to trusted interfaces.
- Network access restrictions should be maintained for internal services.

Local execution does not automatically guarantee security or compliance. Production deployment requires authentication, authorization, network isolation, monitoring, backups, and appropriate data governance.

## Future Improvements

- Improve retrieval recall using stronger reranking strategies.
- Introduce independent semantic and factuality evaluation.
- Reduce unsupported refusals through better evidence assessment.
- Add an interactive frontend for enterprise knowledge search.
- Introduce user authentication and role-based access control.
- Add document-level access restrictions.
- Implement observability, tracing, and structured logging.
- Introduce load testing and concurrency benchmarks.
- Add automated backup and recovery procedures.
- Evaluate on additional enterprise datasets.

## Project Status

**Locally evaluated and regression-tested.**

The system demonstrates a complete local RAG workflow, from retrieval and generation to citation-aware responses and measurable evaluation.

It is a portfolio and engineering project, not a claim of independently certified enterprise production readiness.

## Author

Developed as an AI Engineering and Information Retrieval project.

**Focus areas:** Retrieval-Augmented Generation, Local LLMs, Vector Search, Hybrid Retrieval, Reranking, Citation Validation, Evaluation Engineering, and Docker-based Deployment.
