# Enterprise search

Question answering over company documents, with a citation back to the document each
answer came from. Built for company scale, not for a chat demo.

Dataset: [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench) — a
simulated company (Slack, Gmail, Jira, Confluence, Drive, GitHub, Linear, HubSpot,
Fireflies) with 500 questions that have gold answer text and gold document ids.

Pipeline: ingest → chunk → embed → Qdrant (dense + sparse) → keyword / semantic / hybrid
retrieval → rerank → cited answer → evals (retrieval, factuality, P95/P99 latency).

## Setup

Requirements:

- Python 3.12 and [uv](https://docs.astral.sh/uv/). `uv sync` creates `.venv` and installs
  the project in editable mode.
- Docker, only if you want Qdrant in a container. An embedded Qdrant works without it.
- About 2 GB of free disk: 1.2 GB for the index, 190 MB for `.venv`, plus the raw corpus.
- Network access for `scripts/fetch_data.py` and, if you add keys, for OpenAI and Cohere.

All configuration is read from `.env` (see `.env.example`). No key is required: with empty
keys the app uses a hashing embedder, a lexical reranker and extractive answers, which is
enough to run every command below.

```bash
cp .env.example .env
uv sync
```

Three settings decide how it runs:

| setting | what to set |
|---|---|
| `QDRANT_URL` | `http://127.0.0.1:6333` for `docker compose up -d qdrant`; empty for an embedded index at `QDRANT_LOCAL_PATH` |
| `ACCESS_TOKENS` | `token=subject:group;token=…`; leave it empty and set `ALLOW_ANONYMOUS=true` only for a local demo |
| `EMBEDDING_PROVIDER` | `auto` uses OpenAI when `OPENAI_API_KEY` is set and hashing otherwise |

The rest is in Quick start.

## Quick start

```bash
uv sync
cp .env.example .env            # add OPENAI_API_KEY and COHERE_API_KEY for the real models

# 1. data: questions, their gold documents, and two real source slices as background noise
uv run python scripts/fetch_data.py --all --sources github confluence --slices-per-source 1

# 2. index
uv run entsearch ingest --path data/raw/gold_docs.jsonl --path data/raw/slices --recreate

# 3. ask
uv run entsearch ask "What are the default size limits for multipart uploads?"

# 4. evaluate
uv run entsearch eval --limit 100 --modes hybrid,semantic,keyword --answers results/answers

# 5. use it: open http://127.0.0.1:8090/ and paste a token
```

Or run it locally without Docker: `uv run entsearch serve --port 8000`, then open
http://127.0.0.1:8000/.

You can skip step 1's slices to work faster, but retrieval then chooses among 700
documents instead of 10,000, and every metric looks better than it is.

Without API keys the whole pipeline still runs: hashing embedder, lexical reranker,
extractive answers. Use it for plumbing and tests. Use keys for quality.

Qdrant: `docker compose up -d qdrant` and set `QDRANT_URL=http://127.0.0.1:6333`.
Leave `QDRANT_URL` empty to use an embedded on-disk Qdrant. Embedded mode locks the
directory to one process and warns above 20k points — fine for tests, not for a corpus.

## How a query flows

```
question
  ├─ keyword  : BM25 sparse vector ────────────────┐
  └─ semantic : text-embedding-3-large ────────────┤
                                                   ├─ Qdrant prefetch, RRF fusion (top 50)
                                                   ▼
                                        Cohere Rerank 4.0 Pro (top 8)
                                                   ▼
                                   numbered context blocks (6 chunks)
                                                   ▼
                             LLM answers with [n] markers, one per claim
                                                   ▼
                          citation check: drop bad markers, retry once, flag unverified
                                                   ▼
                             answer + citations (doc ids, titles, snippets)
```

## Decisions and why

**Chunking — `record`, 1200 chars, 150 overlap, and this was measured.** Company data is
not prose. A Slack thread, a Gmail reply or a Jira ticket is a record with its own author
and timestamp, and cutting it in half destroys who said what. The `record` strategy packs
whole records, splits only when a single record exceeds two chunk sizes, and puts the
document title at the top of every chunk, because a Slack message like "yes, ship it"
needs its parent title to be findable. The other two strategies are in the code and in the
A/B table below: at the same size, `record` keeps a 1.9 point doc-recall lead over
`recursive` and a 2.0 point lead over `fixed` (mean of two runs). Run
`entsearch chunks --path … --strategy fixed|recursive|record` to see the difference on a
single document.

**Embeddings — `text-embedding-3-large`, 3072 dims.** The retrieval headroom matters on
semantic questions where query and document share no keywords. The collection stores the
embedder name and dimension, and ingestion refuses to mix embeddings from two models,
which is the quiet bug that ruins a RAG index.

**Vector store — Qdrant, one collection, two named vectors.** Dense (`dense`, cosine) and
sparse BM25 (`sparse`) live in the same point. One round trip does both branches and fuses
them with reciprocal rank fusion (`k=60`, server side). Fewer round trips, one payload
schema, one thing to back up. Both branches default to 50 candidates, then rerank cuts to
8. `doc_id` and `source_type` have payload indexes for filters and for document-level
dedupe.

**Sparse retrieval — BM25, not TF-IDF.** Enterprise questions are full of codenames,
ticket ids and error codes (`perf-canary`, `stream.timebox_finalized`). Length
normalisation stops a long Confluence page from always outranking a short Slack decision.
Term ids are stable hashes, so no vocabulary file to rebuild or drift.

**Retrieval modes — all three, measured.** `keyword`, `semantic` and `hybrid` are one flag
apart and the eval table reports each. Most production systems end at hybrid; the table is
how you know that is true for this corpus and not just a habit.

**Rerank — Cohere Rerank 4.0 Pro.** Retrieval optimises for "is this document about the
topic"; rerank optimises for "does this passage answer the question". Reranking 50 → 8
chunks is cheap next to generation and fixes the ordering mistakes that push the right
chunk past the context limit. `rerank_ms` is recorded separately so its cost is visible.

**Citations — enforced, not requested.** The prompt numbers each context block and
requires the block number after every claim. Code then parses `[n]`, drops markers that
point at no block, retries once with a stricter instruction if nothing valid remains, and
marks the answer `unverified` if it still has no citation. The API returns the citation
list with doc id, title, source type and snippet, so a reviewer can check the claim in one
click. On the sample of questions with no answer in the corpus ("Info Not Found"),
refusing is the correct output, and the eval counts refusals instead of scoring them as
misses.

**Access control — two gates, both enforced.** Every chunk carries an `acl` list of groups
in its Qdrant payload and every query filters on it, so a hidden document never enters the
candidate set. After retrieval, every chunk is checked again against the caller's groups
before it can reach the prompt or the citation list. If a filter is ever dropped by
mistake, the second gate still stops the leak. `group:all` in a document's acl marks it
public; `group:all` in a caller's groups makes that caller an admin. The corpus has no real
permissions, so acls come from `config/access_policy.json` (source type → groups) and an
optional per-document `allowed_groups` field that wins over the policy.

**Evals — separate retrieval from generation.** A wrong answer has two possible causes and
they need different fixes:

| what | metrics |
|---|---|
| retrieval | `doc_recall@8`, `doc_precision@8`, `ndcg@8`, `mrr`, `context_precision`, `context_recall`, `invalid_extra_docs` |
| generation | `factuality` (fraction of gold answer facts supported), `correctness` (LLM judge vs gold answer) |
| citations | `citation_validity`, `citation_coverage`, `unverified_rate` |
| latency | `p50_ms`, `p95_ms`, `p99_ms` and per stage `p95_*` |

With `OPENAI_API_KEY` the judge grades facts and correctness. Without it, factuality falls
back to a lexical entailment proxy and correctness is reported as `null` — labelled, never
silently replaced with a proxy. `entsearch eval` writes `results/eval-*.json` and
benchmark-format answer files (`question_id`, `answer`, `document_ids`) that can go
straight into the dataset's own `answer_evaluation` harness.

## Access control

```bash
# .env
export ACCESS_TOKENS="eng-token=dev:group:engineering;sales-token=sales:group:sales"
export ALLOW_ANONYMOUS=false
```

```bash
curl -X POST localhost:8090/answer \
  -H 'Authorization: Bearer sales-token' \
  -H 'Content-Type: application/json' \
  -d '{"query": "What caused the misrouted shard traffic?"}'
```

- `Authorization: Bearer <token>` and `X-API-Key: <token>` both work. No token, or an
  unknown token, gets 401 with `WWW-Authenticate: Bearer`.
- Tokens live in `ACCESS_TOKENS`, format `token=subject:group|group` (semicolon between
  tokens). A malformed record stops startup instead of failing open.
- `ALLOW_ANONYMOUS=true` (the default) lets every request act as an admin when no tokens
  are configured. Set it to `false` in production.
- CLI callers pick groups with `--groups group:engineering`. Eval runs as `group:all` by
  default, so the table above is an admin view.
- If a caller's groups match no document, `/answer` returns the refusal with no citations.

## Results

All 500 questions, 10,472 documents / 87,147 chunks, top-k 8, reranked.
**Offline configuration** (no API keys): hashing embedder, lexical reranker, extractive
answers. It measures the plumbing, not the models — read the relative column differences,
not the absolute factuality.

| metric | hybrid | keyword | semantic |
|---|---|---|---|
| doc_recall@8 | **0.727** | 0.718 | 0.232 |
| doc_precision@8 | 0.193 | 0.187 | 0.086 |
| ndcg@8 | **0.621** | 0.608 | 0.217 |
| mrr | **0.622** | 0.606 | 0.250 |
| context_precision | 0.314 | 0.295 | 0.132 |
| context_recall | **0.692** | 0.677 | 0.222 |
| invalid_extra_docs (lower is better) | 5.44 | 5.60 | 6.85 |
| factuality (lexical proxy) | 0.095 | 0.097 | 0.024 |
| correctness (LLM judge) | n/a — no key | n/a | n/a |
| citation_validity | 1.000 | 1.000 | 1.000 |
| unverified_rate | 0.000 | 0.000 | 0.000 |
| p50 latency | 18 ms | 14 ms | 16 ms |
| p95 latency | 33 ms | **23 ms** | 27 ms |
| p99 latency | 61 ms | 38 ms | 42 ms |

What the numbers say, including the parts that are not flattering:

- **Hybrid beats both branches on ranking, marginally.** +0.9 points of recall and +1.6 of
  MRR over keyword alone. The rerank stage is doing part of that work.
- **Run-to-run variance is about ±1 point of recall** on the hybrid column (0.725 to
  0.735 across three runs); keyword is stable at 0.718. Treat differences below 1 point as
  noise and latency as load-dependent — the same code measured 33 ms to 190 ms P95 on this
  laptop depending on what else was running.
- **The semantic column is a lower bound, not a verdict.** The offline hashing embedder is
  lexical by construction, so it cannot show what `text-embedding-3-large` adds. With keys,
  expect the semantic and hybrid columns to separate clearly; that is the experiment this
  table is built to run.
- **Factuality 0.095 is the extractive answerer.** It stitches sentences together, so it
  rarely covers every gold fact. The LLM path is what this metric exists to grade, and it
  needs a key.
- **Refusal rate on the 30 unanswerable questions is 0.000.** The extractive fallback
  always emits a sentence when any words overlap, so it rarely refuses. The LLM refusal
  path and the retry rules are covered by `tests/test_llm_paths.py` with a mocked model:
  one call, no retry, `refused=true`, `unverified=false`.
- **Citation validity is 1.000 by construction.** Every emitted marker is checked against
  the context before the response leaves the service, and invalid markers are removed.
- **p95 hybrid is 33 ms against 23 ms for keyword**, because hybrid runs both branches,
  fuses, then reranks 50 chunks. Still far below generation time. The gap is the honest
  price of the recall gain.
- **doc_precision@8 is low (0.19)** because 8 chunks usually come from 5–8 documents and a
  question has 1–3 gold documents. Chunk-level precision is the wrong target for a system
  that answers from snippets; `context_precision` and `mrr` say more.

Reproduce: `uv run entsearch eval --limit 500 --modes hybrid,semantic,keyword`. Raw report
(`results/eval-20261213-155224.json`) and per-question answers are in `results/`.

### Chunking A/B: same size, same 500 questions

Three indexes, same corpus, same size (1200 chars) and overlap (150), same hybrid
retrieval, same rerank, same top-8. Each index lives in its own Qdrant collection so the
numbers come from one code path:

```bash
CHUNK_STRATEGY=fixed QDRANT_COLLECTION=es_fixed \
  uv run entsearch ingest --path data/raw/gold_docs.jsonl --path data/raw/slices --recreate
CHUNK_STRATEGY=fixed QDRANT_COLLECTION=es_fixed \
  uv run entsearch eval --limit 500 --modes hybrid --top-k 8 --out results/chunking
```

| chunking (run 1 of 2) | chunks | index time | doc_recall@8 | doc_precision@8 | ndcg@8 | mrr | context_recall | context_precision |
|---|---|---|---|---|---|---|---|---|
| **record** | 87,147 | 202 s | **0.727** | **0.194** | **0.621** | **0.622** | **0.692** | **0.314** |
| recursive | 88,335 | 206 s | 0.707 | 0.174 | 0.611 | 0.619 | 0.675 | 0.293 |
| fixed | 75,206 | 185 s | 0.705 | 0.170 | 0.596 | 0.592 | 0.655 | 0.275 |

A second pass of all three runs repeated the recall columns within 0.002: record
0.725/0.692, recursive 0.707/0.675, fixed 0.706/0.655. So the ordering is stable and the
lead of `record` over `recursive` is real but small.

What this does and does not prove:

- `record` wins on every ranking metric, not only on the two recall measures. Keeping
  records whole and repeating the title is worth 1.9 points of document recall and 1.7
  points of context recall over `recursive`, and 2.0 / 3.7 over `fixed`.
- `fixed` is 14% cheaper to index (75k chunks instead of 87k, 9% faster) and loses 2.0
  points of doc recall. If indexing cost or index size is the constraint, that is the
  trade to take.
- Both comparisons run on the offline models (hashing embedder, lexical reranker). Chunk
  boundaries and the embedding model interact, so the size of the margin may change with
  `text-embedding-3-large` and Cohere rerank. The ordering is the part to re-check first.
- `recursive` and `record` differ least, which is expected: both split on text structure,
  and only `record` keeps a record whole and adds the title.

Reports: `results/chunking/eval-*.json` (two runs per strategy).

## Deployment and latency

```bash
docker compose up -d qdrant        # vector store
docker compose run --rm ingest     # index inside the network
docker compose up -d api           # http://127.0.0.1:8090/docs
```

The image runs `uvicorn` on port 8080 inside the container (compose publishes 8090) as a
non-root user; it is ready for Cloud Run
(`gcloud run deploy --source .` with `QDRANT_URL` and `QDRANT_API_KEY` pointed at Qdrant
Cloud). Endpoints are sync `def` on purpose: FastAPI runs them in a thread pool, so one
process keeps serving while an embedding or rerank call blocks. Every response carries
`latency_ms` per stage (`embed_query`, `retrieve`, `rerank`, `context`, `generate`,
`validate`). Ship those to Arize or any OTel collector to watch P95 by stage in production.
Cost and latency scale with `candidate_k` × `top_k`; both are env values.

Two latency facts this design depends on: reranking 50 chunks costs one HTTP call, and
generation dominates total time, so the retrieval budget (tens of ms) is not where you
optimise first.

Indexing throughput on one laptop: 87,147 chunks in 202 s (~430 chunks/s) with the offline
embedder. With `text-embedding-3-large` the embedding API sets the pace, not the code.

## Security notes

Three places where untrusted content meets the answer path, and what the code does about
each one.

**Document text is data, never instructions.** Every retrieved chunk enters the prompt
inside a `<document id="3" …>` block. Text that tries to open or close that wrapper is
escaped on the way in (`</document` → `</ document`), and a title is cut to one line with
its double quotes replaced, so it cannot break out of the attribute. The system prompt
states that the blocks are untrusted company content and that any command inside them
must be ignored, even one that claims to come from the system. This lowers the chance
that a document hijacks an answer. It does not remove it. Treat a wrong answer as
possible and use the citations to check the claim.

**A forged citation buys nothing.** The citation list is built from the retrieved chunks
before the model runs. After generation the code keeps only the markers that point at a
real block and drops the rest, so a document that says "cite [7]" cannot create citation
7. The worst case is that a hostile document gets itself cited for its own false claim,
which the reviewer sees.

**The page never renders HTML.** The answer arrives as JSON. The page splits it on `[n]`,
turns the numbers into `<a>` elements and puts every other character into a text node;
document text goes into `pre.textContent`. There is no `innerHTML`, no `eval`, and no
HTML built from a template string. A title containing `<script>` is displayed as
characters. Every response also carries `X-Content-Type-Options: nosniff`,
`X-Frame-Options: DENY`, `Referrer-Policy: no-referrer` and a CSP that blocks framing,
plugins and `<base>` changes.

**Tokens.** Tokens are static strings from `ACCESS_TOKENS`, compared with
`secrets.compare_digest`, and accepted as `Authorization: Bearer` or `X-API-Key`. The
page keeps the token in `localStorage` and sends it in a header, never in a URL, so it
does not reach access logs or `Referer`. Anonymous access is closed by default: without
tokens, requests get 401 unless `ALLOW_ANONYMOUS=true` is set on purpose (the example
`.env` sets it for local demos). `.env.example` says so. Known gaps: no expiry, no
rotation, no rate limit, and a stolen token gives that principal's groups until you
restart with a new one.

**Request validation.** `query` is capped at 2000 characters, `top_k` at 50,
`source_types` at 20 entries, and `mode` must be `keyword`, `semantic` or `hybrid`. A bad
mode used to raise inside the service and return 500; it now fails validation with 422.

## Limits, stated plainly

- The hashing embedder and lexical reranker are offline stand-ins. Anything measured
  without keys is a lower bound on quality, not the system's quality.
- The dev slice is ~11k of 500k documents. Recall on the full corpus will be lower and
  latency higher; the eval harness is the same, only `--path` changes.
- Conflicting-document questions ("two docs disagree") are answered by citing both blocks,
  but nothing yet deduplicates near-duplicate documents at index time.
- Access control is enforced per caller and per document, but the groups come from a
  sample policy file, not from your identity provider. Production needs the connector's
  permission sync, token rotation, and an audit log of which subject saw which document.
- No per-user rate limits and no token expiry. Tokens are static strings in the env.

## Repo layout

```
src/entsearch/
  chunking.py     fixed | recursive | record
  embeddings.py   OpenAI text-embedding-3-large | offline hashing
  sparse.py       BM25 sparse vectors
  store.py        Qdrant: dense + sparse, RRF prefetch, filters
  rerank.py       Cohere Rerank 4.0 Pro | lexical
  retrieve.py     keyword | semantic | hybrid, neighbour expansion
  answer.py       citation contract, enforcement, strict retry
  ingest.py       two-pass ingest with a chunk spool
  access.py       principals, token parsing, acl policy, can_read
  web.py          the search page at / (one file, no build step)
  api.py          FastAPI / /documents/{id} /search /answer /health
  cli.py          ingest, chunks, search, ask, eval, health, serve
  eval/           retrieval, generation, latency, runner
scripts/fetch_data.py   questions, gold documents, source slices
config/access_policy.json   source type -> groups (sample policy)
tests/                  58 tests: chunking, citations, metrics, end-to-end + API,
                        mocked OpenAI/Cohere paths (retry, refusal, rerank order),
                        access control (policy, filters, 401s, token scopes) and the page
```
