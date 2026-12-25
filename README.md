<div align="center">

# Trellis

### Cited answers over your company's documents — one OpenRouter key, a clean Streamlit workspace.

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![OpenRouter](https://img.shields.io/badge/Models-OpenRouter-6366F1)](https://openrouter.ai/)
[![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant-DC244C)](https://qdrant.tech/)

</div>

> **About the name:** Trellis is the product name shown in the UI and documentation.
> The Python package (`entsearch`), CLI command (`entsearch`), repository name
> (`enterprise-search`) and deployment service names keep their original identifiers so
> existing imports, scripts and bookmarks continue to work.

## Current phase

**Phase 2 — OpenRouter-only migration, Trellis branding, Streamlit workspace and landing page: complete and verified offline.
Live OpenRouter inference is the remaining step and needs an API key.**

| Area | Status | Notes |
|---|---|---|
| Model provider migration | **Complete** | OpenAI, Cohere and Ollama integrations, SDK dependencies and references removed. Chat, embeddings, reranking and the eval judge all go through OpenRouter. |
| OpenRouter client | **Complete** | One `httpx` client (`src/entsearch/openrouter.py`) for `/chat/completions`, `/embeddings` and `/rerank`, with retries, friendly errors and attribution headers. |
| Offline demo mode | **Complete** | Without a key the app falls back to hashing embeddings, a lexical reranker and extractive answers, so the UI, tests and CI run with no network. |
| Streamlit UI | **Complete** | Trellis landing page + Apple-style Ask / Search / Library workspace in `streamlit_app.py` + `src/entsearch/ui.py`, including **How it works** flow buttons on both. Desktop and mobile layouts verified in Chrome (Playwright screenshots, zero console errors). |
| Standalone landing page | **Complete** | `landing/index.html` — static Trellis landing page with the same design system, an interactive **How it works** flow toggle, answer preview and workspace CTA (`?app=` override for deployment URLs). |
| API and CLI | **Complete** | FastAPI service is JSON-only (`/health`, `/search`, `/answer`, `/documents/{doc_id}`, `/`); CLI gained `entsearch ui`; text/Markdown/JSONL uploads are supported. |
| Access control | **Complete** | Retrieval-time ACL filter + post-retrieval check, fail-closed by default, token gate in the UI/API. |
| Sample workspace | **Complete** | `data/sample_docs.jsonl`: 12 documents across GitHub, Confluence, Slack, Jira, Linear, Gmail, HubSpot and Fireflies. |
| Tests and lint | **Complete** | `uv run pytest` → **99 passed** offline; `uv run ruff check src tests scripts streamlit_app.py` → clean. |
| Live OpenRouter calls | **Pending API key** | No `OPENROUTER_API_KEY` was available in the build environment. Keyless requests were checked live (401 handling verified); request/response shapes are covered with `httpx.MockTransport`. |

### What changed in this phase

- **Removed:** `openai` and `cohere` Python dependencies, Ollama references, the old
  server-rendered HTML page (`web.py`) and its web tests.
- **Added:** `src/entsearch/openrouter.py` (the only model provider client),
  `src/entsearch/ui.py`, `streamlit_app.py`, `.streamlit/config.toml`,
  `landing/index.html`, `requirements.txt`, `data/sample_docs.jsonl`,
  `tests/test_openrouter.py` and `tests/test_ui.py`.
- **Rewritten:** configuration provider resolution (`auto | openrouter | offline`
  per stage), `OpenRouterEmbedder`, `OpenRouterReranker`, `OpenRouterAnswerGenerator`,
  the evaluation judge, `SearchService`, the FastAPI app, CLI `ui` command, loaders,
  Dockerfile, Compose file, CI workflow and `.env.example`.
- **UI:** Trellis branding; a landing page (eyebrow, hero, answer preview, **Open workspace**
  and **How it works** buttons) that flows into the workspace; a 5-step **How it works** flow
  card (Ask → Retrieve → Rerank → Answer → Verify) toggled from the landing page, the static
  `landing/index.html`, and the workspace header; one blue accent (`#0071e3`), warm canvas
  (`#f5f5f7`), white floating cards, system typography, segmented Ask / Search / Library
  tabs, segmented retrieval mode, pill buttons, custom citation/answer/source cards,
  expandable full documents, Markdown export, responsive sidebar, mobile support and
  friendly OpenRouter error notices.
- **Quality fixes:** Stopword-aware offline extractive answers, lexical reranker drops
  zero-relevance candidates while preserving fused scores when nothing matches, custom
  HTML is rendered with `st.html` so document text can never be interpreted as Markdown
  or HTML, and OpenRouter errors return HTTP 502 from the API.

## Overview

Trellis is a hybrid retrieval-augmented generation system for internal company knowledge
(GitHub, Confluence, Slack, Jira, Gmail, HubSpot, meeting notes). It combines semantic
vector search, BM25 lexical search, reciprocal-rank fusion and a rerank model, then asks a
chat model for an answer that **must cite the numbered documents it used**. Answers without
a valid citation are retried once with a stricter instruction and flagged if still
unsupported; unsupported questions are refused instead of answered.

**OpenRouter is the only model provider.** Embeddings, reranking, answer generation and the
evaluation judge all use the same `OPENROUTER_API_KEY`:

| Stage | OpenRouter endpoint | Default model |
|---|---|---|
| Embeddings | `POST /api/v1/embeddings` | `openai/text-embedding-3-large` (3072 dims) |
| Reranking | `POST /api/v1/rerank` | `cohere/rerank-4-pro` |
| Answer generation | `POST /api/v1/chat/completions` | `openai/gpt-5-mini` |
| Evaluation judge | `POST /api/v1/chat/completions` | `openai/gpt-5-mini` |

`openai/cohere/...` above are OpenRouter model IDs, not separate providers or SDKs. Only one
small `httpx` client is installed in `src/entsearch/openrouter.py`; it handles retries,
errors and app-attribution headers.

Without a key, Trellis runs in **offline demo mode**:

| Stage | Offline fallback |
|---|---|
| Embeddings | `HashingEmbedder` (1024-dim hashing vectors) |
| Reranking | `LexicalReranker` (term coverage + proximity) |
| Answers | `ExtractiveAnswerGenerator` (best supporting sentences with citations) |
| Eval judge | Lexical proxy, labelled `lexical-proxy` |

The offline pipeline has the same shape and citation contract as the live one, so CI, tests
and local demos work with no network. Setting a key switches every stage to OpenRouter.

## Retrieval-to-answer pipeline

```text
                        Question
                           │
                           ▼
              ┌────────────┴────────────┐
              ▼                         ▼
   Dense vector search          BM25 sparse search        (Qdrant, one round trip)
   OpenRouter embeddings        local sparse vectors
              └────────────┬────────────┘
                           ▼
                 Reciprocal rank fusion
                           ▼
             OpenRouter rerank (/rerank)
                           ▼
          Top context blocks + neighbour expansion
                           ▼
        OpenRouter chat with citation contract
                           ▼
          Citation validation ──► strict retry once
                           ▼
          Grounded answer + sources   |   Refusal
```

## Streamlit landing page and workspace

`streamlit_app.py` is the primary interface and deployment target. It opens on a **landing
page** with a Trellis nav bar, the heading *“Answers you can trace.”*, an answer preview card,
an **Open workspace** button and a **How it works** button that reveals the 5-step flow
card (Ask → Retrieve → Rerank → Answer → Verify). The same flow toggle is available in the
workspace header. `?view=workspace` opens the workspace directly.

`landing/index.html` is a standalone static version of the same landing page for hosting on
any static host; its workspace links default to `http://localhost:8501/?view=workspace` and
can be pointed at a deployment with `?app=https://your-app.example`. Open `streamlit_app.py`
for the full interactive product.

The workspace has three segmented tabs:

- **Ask** — suggested questions, a single large search field, an answer card with citation
  chips, verification pill, latency/token/cost metadata, cited source cards with expandable
  full documents, and a Markdown export button.
- **Search** — inspect the raw ranked chunks (title, source, score, text) that the answer
  engine reads, with expandable full chunks.
- **Library** — index summary, upload Markdown / text / JSONL files, and load or reset the
  bundled 12-document sample workspace.

The sidebar holds workspace status (provider mode, chunk count, active embedder, reranker,
answer model, collection), retrieval mode (Hybrid / Semantic / Keyword), reranking toggle,
result count, source filter and the access-token field when the workspace is private.

The interface uses system typography (SF Pro on macOS), one accent colour (`#0071e3`), a
warm grey canvas (`#f5f5f7`), white rounded cards and minimal chrome. On narrow screens
the sidebar collapses into a single expand control and the layout stacks into one column.

## Quick start

```bash
git clone https://github.com/sudeep-06/enterprise-search.git
cd enterprise-search
uv sync
cp .env.example .env          # add OPENROUTER_API_KEY, review access settings

# optional: create a local index from the bundled sample corpus
uv run entsearch ingest --path data/sample_docs.jsonl --recreate

uv run entsearch ui           # Trellis (Streamlit) at http://localhost:8501
```

You can also start with an empty index and click **Load sample workspace** on the page.

For live OpenRouter models, set `OPENROUTER_API_KEY` in `.env` and re-ingest with
`--recreate` if the embedding model/dimension changed. To use different models, pick IDs
from `https://openrouter.ai/api/v1/embeddings/models`,
`https://openrouter.ai/api/v1/rerank/models` or `https://openrouter.ai/models`.

For an offline demo with no key (recommended for local UI exploration):

```bash
ALLOW_ANONYMOUS=true uv run entsearch ui
```

### Deployment

**Streamlit Community Cloud** — push the repository, choose `streamlit_app.py` as the main
file, add `OPENROUTER_API_KEY` in Secrets (plus `EMBEDDING_MODEL`, `ANSWER_MODEL`, … if you
change defaults), and deploy. `requirements.txt` is provided for this path.

**Docker**

```bash
docker compose up --build app              # Trellis UI on http://localhost:8501 with Qdrant
docker compose --profile api up            # optional FastAPI JSON API on http://localhost:8090
docker compose --profile ingest run --rm ingest   # benchmark ingestion into Qdrant
```

**Any container platform** — the `Dockerfile` runs Streamlit on `$PORT` (default `8501`),
reads `OPENROUTER_API_KEY` from the environment and stores the embedded Qdrant index under
`/data/qdrant`.

## Configuration

All settings come from environment variables or `.env`; see `.env.example` for the full
list. The important ones:

| Variable | Default | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | empty | Enables OpenRouter models; empty = offline demo mode |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | API base URL |
| `OPENROUTER_SITE_URL`, `OPENROUTER_APP_NAME` | empty / `Trellis` | Optional attribution headers |
| `EMBEDDING_PROVIDER` | `auto` | `auto` \| `openrouter` \| `hashing` |
| `EMBEDDING_MODEL`, `EMBEDDING_DIM` | `openai/text-embedding-3-large`, `3072` | Embedding model and vector size |
| `RERANK_PROVIDER`, `RERANK_MODEL` | `auto`, `cohere/rerank-4-pro` | `auto` \| `openrouter` \| `lexical` |
| `GENERATION_PROVIDER`, `ANSWER_MODEL` | `auto`, `openai/gpt-5-mini` | `auto` \| `openrouter` \| `extractive` |
| `JUDGE_MODEL` | `openai/gpt-5-mini` | Eval judge model |
| `QDRANT_URL`, `QDRANT_LOCAL_PATH`, `QDRANT_COLLECTION` | empty, `data/qdrant`, `enterprise_search` | Vector store |
| `RETRIEVAL_MODE`, `TOP_K`, `CANDIDATE_K` | `hybrid`, `8`, `50` | Retrieval |
| `CHUNK_STRATEGY`, `CHUNK_SIZE`, `CHUNK_OVERLAP` | `record`, `1200`, `150` | Chunking |
| `UPLOAD_DIR`, `SAMPLE_CORPUS_PATH` | `data/uploads`, `data/sample_docs.jsonl` | UI uploads and sample workspace |
| `ACCESS_TOKENS`, `ALLOW_ANONYMOUS` | empty, `false` | Access control (fail closed) |

`auto` uses OpenRouter when a key is configured and the offline fallback otherwise. An
explicit `openrouter` provider with no key fails fast with a clear error. Changing the
embedding model or dimension requires re-ingesting with `--recreate`. `.env.example` sets
`ALLOW_ANONYMOUS=true` for local demos only; the code default remains `false`.

## Command line

```bash
uv run entsearch ui                                    # Trellis Streamlit workspace
uv run entsearch ingest --path data/sample_docs.jsonl --recreate
uv run entsearch search "rollback perf-canary" --mode hybrid
uv run entsearch ask "How do I roll back perf-canary?" --json
uv run entsearch health
uv run entsearch eval --questions data/questions.jsonl --modes hybrid,semantic,keyword
uv run entsearch serve --port 8000                     # FastAPI JSON API
```

`entsearch ask --json` now includes token/cost `usage` in its output.

## JSON API

The FastAPI service (`src/entsearch/api.py`) exposes:

- `GET /` — service name, version and endpoint list
- `GET /health` — index and provider status, including configured models
- `POST /search` — hybrid/semantic/keyword retrieval with timings
- `POST /answer` — cited answer, citations, contexts, verification flags, latency and usage
- `GET /documents/{doc_id}` — full document text for a source panel

Callers authenticate with `Authorization: Bearer <token>` or `X-API-Key`. OpenRouter failures
are returned as HTTP `502` with a concise message. The interactive docs are at `/docs`.

## Access control

Two layers, both required:

1. **Retrieval filter** — every chunk carries an `acl` group list in its Qdrant payload and
   the query filters on the caller's groups, so hidden documents never enter the candidate
   set.
2. **Post-retrieval check** — every retrieved chunk, including expanded neighbour chunks,
   is checked again against the caller's groups before it reaches the prompt or citations.

Documents get their ACL from `config/access_policy.json` (`source_type_groups`) or an
explicit `allowed_groups` field. `group:all` marks public documents and is also the admin
marker. Malformed `ACCESS_TOKENS` stops startup rather than failing open. The Streamlit UI
shows an access-token gate when tokens are configured or anonymous access is disabled.

## Evaluation

Evaluation separates retrieval quality from answer quality and records the full
configuration for reproducibility (latency percentiles, recall@k, precision, nDCG, MRR,
context precision/recall, citation validity/coverage, factuality and refusal rate). With an
OpenRouter key the judge model grades factuality and correctness through
`/chat/completions` with JSON output; offline the judge falls back to a lexical proxy and
labels itself `lexical-proxy`. `scripts/fetch_data.py` downloads the EnterpriseRAG-Bench
questions, gold documents and source slices.

## Tests

```bash
uv run ruff check src tests scripts streamlit_app.py
uv run pytest
```

The suite is fully offline:

- `tests/test_openrouter.py` — OpenRouter client request shapes, headers, retries, errors,
  embed/rerank ordering and provider resolution using `httpx.MockTransport`.
- `tests/test_llm_paths.py` — strict citation retry, refusal, usage accumulation and
  OpenRouter reranker ordering with fake clients.
- `tests/test_ui.py` — pure HTML/formatting/auth helpers plus headless Streamlit
  `AppTest` runs (landing page, **How it works** flow toggle on landing and workspace,
  Open workspace transition, sample workspace, question answering, private workspace gate,
  friendly OpenRouter error) and static landing assertions.
- `tests/test_api.py` — JSON API endpoints, document security, validation and headers.
- `tests/test_smoke.py`, `tests/test_access_control.py`, `tests/test_chunking.py`,
  `tests/test_store.py`, `tests/test_eval.py` — pipeline, ACL, chunking, store and eval.

Current result: **99 passed**, `ruff` clean.

## Project structure

```text
streamlit_app.py              Streamlit entry point (Trellis landing + workspace)
landing/index.html            Static Trellis landing page with flow toggle and CTA
src/entsearch/
  ui.py                       Streamlit interface, CSS and pure render helpers
  openrouter.py               Single httpx client for chat/embeddings/rerank
  config.py                   Settings + provider resolution (auto/openrouter/offline)
  embeddings.py               OpenRouterEmbedder, HashingEmbedder
  rerank.py                   OpenRouterReranker, LexicalReranker
  answer.py                   OpenRouterAnswerGenerator, ExtractiveAnswerGenerator
  service.py                  Shared search/ingest/answer service
  api.py                      FastAPI JSON service
  cli.py                      entsearch CLI (ui, ingest, ask, search, eval, serve)
  loaders.py                  JSONL, benchmark .txt directories, .txt/.md uploads
  eval/                       Metrics, runner and OpenRouter-backed judge
  retrieve.py, sparse.py, store.py, chunking.py, access.py, models.py
config/access_policy.json     Source type → group mapping
data/sample_docs.jsonl        Bundled 12-document sample workspace
.streamlit/config.toml        Light Apple-style theme and server defaults
tests/                        Offline pytest suite (99 tests)
Dockerfile, docker-compose.yml, requirements.txt, .github/workflows/ci.yml
```

## Known limitations and next steps

- **Live OpenRouter inference has not been executed in this environment** because no API
  key was available; only keyless 401 handling and mock-transport tests ran. Next step:
  set `OPENROUTER_API_KEY`, run `uv run entsearch ingest --path data/sample_docs.jsonl
  --recreate`, ask a suggestion in the UI, and optionally run `entsearch eval` with the
  judge model.
- Embedded Qdrant (`QDRANT_LOCAL_PATH`) is single-process. Use `QDRANT_URL` (Docker
  Compose, Qdrant Cloud or a managed Qdrant) for multiple replicas.
- Offline demo answers are extractive snippets, not generated prose. They exercise the
  citation/refusal path but are intentionally labelled as offline demo mode in the UI.
- Changing `EMBEDDING_MODEL`/`EMBEDDING_DIM` requires re-ingesting with `--recreate`.
