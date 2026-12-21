<div align="center">

# 🏢 Enterprise RAG Search System

### Local-first enterprise knowledge retrieval with hybrid search, reranking and citation-aware answers

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant-DC244C)](https://qdrant.tech/)
[![Ollama](https://img.shields.io/badge/Inference-Ollama-black?logo=ollama&logoColor=white)](https://ollama.com/)
[![Docker](https://img.shields.io/badge/Deploy-Docker-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

</div>

## Overview

Enterprise RAG Search is a locally deployable, evaluation-driven Retrieval-Augmented Generation system. It combines semantic vector retrieval with lexical search, rank fusion and reranking before passing selected context to a local language model.

The answer-generation stage is citation-aware: responses are checked for source support, and unsupported questions can be refused rather than answered with invented evidence. The repository also includes a reproducible evaluation workflow, checkpoint-based recovery, API deployment and regression tests.

## Retrieval-to-answer pipeline

```text
                  User question
                       │
                       ▼
                Enterprise Search API
                       │
                       ▼
                 Query processing
                       │
             ┌─────────┴─────────┐
             ▼                   ▼
       Semantic search      Lexical search
          (Qdrant)            (lexical)
             └─────────┬─────────┘
                       ▼
                    Rank fusion
                       │
                       ▼
                 Lexical reranker
                       │
                       ▼
                Top-K context chunks
                       │
                       ▼
             Local Ollama generation
                       │
                       ▼
              Citation validation
                       │
             ┌─────────┴─────────┐
             ▼                   ▼
       Grounded answer      Refusal / fallback
```

## Key capabilities

- Hybrid retrieval combining semantic and lexical relevance.
- Qdrant-backed vector storage.
- Local embeddings using `nomic-embed-text` (768 dimensions).
- Local answer generation using `qwen2.5:3b`.
- Lexical reranking of retrieved candidates.
- Citation-aware response generation and validation.
- Refusal handling for unsupported questions.
- Checkpoint-based recovery for evaluation runs.
- Docker-based API and database deployment.
- Automated tests and evaluation reporting.

## Technology stack

| Component | Technology |
|---|---|
| Language | Python |
| Vector database | Qdrant |
| Embeddings | Ollama `nomic-embed-text` |
| Generation | Ollama `qwen2.5:3b` |
| Retrieval | Semantic + lexical hybrid search |
| Ranking | Rank fusion and lexical reranking |
| Deployment | Docker |
| Quality | Automated regression and evaluation pipeline |

## Getting started

The repository includes its runnable configuration, API and deployment assets. Start by reviewing the project files and environment template:

```bash
git clone https://github.com/sudeep-06/enterprise-search.git
cd enterprise-search
```

Install the dependencies using the repository's documented Python setup, configure the local Qdrant and Ollama services, and pull the models used by the project:

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:3b
```

Use the repository's Docker configuration for the API and database services. Consult the current deployment and evaluation scripts for the exact start commands and environment variables; do not assume production credentials or endpoints.

## Evaluation approach

A useful experiment should separate retrieval quality from answer quality:

- **Recall@k / Precision@k:** whether relevant evidence appears in retrieved candidates.
- **MRR / nDCG:** how well relevant passages are ranked.
- **Citation validity:** whether cited passages exist and support the associated claims.
- **Answer faithfulness:** whether generated statements are supported by retrieved context.
- **Refusal behavior:** whether unsupported questions are handled safely.

Use fixed datasets and record model, corpus, chunking and retrieval configuration when comparing changes.

## Design considerations

Local inference reduces dependence on hosted generation APIs, but performance depends on available hardware and model size. Retrieval and reranking quality depend on corpus preparation and query distribution. Validate the system against representative enterprise documents before deployment.

## Repository documentation

See the source tree for API, Docker, evaluation, checkpoint and regression-test implementation details.
