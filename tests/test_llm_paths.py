"""Model-calling paths, tested with a fake OpenRouter client.

No API keys, no network. These tests cover the paths the offline fallback
cannot reach: the strict citation retry, the refusal, and rerank ordering.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from entsearch import cli
from entsearch.answer import REFUSAL, STRICT_RETRY, OpenRouterAnswerGenerator
from entsearch.config import Settings
from entsearch.models import AnswerResult, Citation, RetrievedChunk
from entsearch.openrouter import ChatResult, RerankHit
from entsearch.rerank import OpenRouterReranker
from entsearch.service import SearchService


# --- fakes -----------------------------------------------------------------
class FakeOpenRouterClient:
    """Replays scripted replies and records every request."""

    def __init__(self, replies: list[str], usage: dict | None = None) -> None:
        self.replies = list(replies)
        self.usage = usage or {}
        self.calls: list[dict] = []

    def chat(self, **kwargs) -> ChatResult:
        self.calls.append(kwargs)
        return ChatResult(
            text=self.replies.pop(0),
            model=kwargs["model"],
            usage=dict(self.usage),
        )


class FakeRerankClient:
    def __init__(self, order: list[int], scores: dict[int, float] | None = None) -> None:
        self.order = order
        self.scores = scores or {i: 1.0 - i / 10 for i in order}
        self.calls: list[dict] = []

    def rerank(self, *, model, query, documents, top_n):
        self.calls.append(
            {
                "model": model,
                "query": query,
                "documents": list(documents),
                "top_n": top_n,
            }
        )
        picked = self.order[:top_n]
        return [RerankHit(index=i, relevance_score=self.scores[i]) for i in picked]


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks
        self.calls: list[dict] = []

    def search(self, question: str, **kwargs):
        self.calls.append({"question": question, **kwargs})
        return self.chunks, {"retrieve_ms": 1.0, "rerank_ms": 0.5, "embed_query_ms": 0.1}

    def expand_to_documents(self, chunks: list[RetrievedChunk], **kwargs) -> list[RetrievedChunk]:
        return chunks


@dataclass
class RecordingGenerator:
    replies: list[str]
    calls: list[tuple] = field(default_factory=list)

    name = "recording"

    def generate(self, question: str, context: str) -> str:
        self.calls.append(("generate", question))
        return self.replies.pop(0) if self.replies else REFUSAL

    def regenerate_strict(self, question: str, context: str, previous: str, markers: int) -> str:
        self.calls.append(("regenerate_strict", previous, markers))
        return self.replies.pop(0) if self.replies else REFUSAL


def chunk(chunk_id: str, doc_id: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        text=text,
        title=f"title {doc_id}",
        source_type="github",
        score=1.0,
    )


def two_chunks() -> list[RetrievedChunk]:
    return [
        chunk("d1:0", "d1", "The default per-file upload limit is 10 MiB."),
        chunk("d2:0", "d2", "The request limit is 50 MiB in total."),
    ]


def make_service(generator, chunks: list[RetrievedChunk] | None = None) -> SearchService:
    """A service with no Qdrant and no network: only the answer pipeline is real."""
    service = object.__new__(SearchService)
    service.settings = Settings(_env_file=None, context_max_chunks=5, qdrant_url="")
    service.generator = generator
    service.retriever = FakeRetriever(chunks if chunks is not None else two_chunks())
    return service


def openrouter_generator(completions: FakeOpenRouterClient) -> OpenRouterAnswerGenerator:
    return OpenRouterAnswerGenerator(client=completions, model="openai/gpt-mini", max_tokens=256)


# --- citation retry --------------------------------------------------------
def test_retry_recovers_when_second_answer_cites() -> None:
    completions = FakeOpenRouterClient(
        [
            "The per-file limit is 10 MiB.",  # no marker
            "The per-file limit is 10 MiB [1].",
        ],
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    )
    service = make_service(openrouter_generator(completions))

    result = service.answer("What is the per-file limit?")

    assert len(completions.calls) == 2
    assert completions.calls[0]["model"] == "openai/gpt-mini"
    assert completions.calls[0]["max_tokens"] == 256
    retry_messages = completions.calls[1]["messages"]
    assert [m["role"] for m in retry_messages] == ["system", "user", "assistant", "user"]
    assert retry_messages[2]["content"] == "The per-file limit is 10 MiB."
    assert STRICT_RETRY.format(markers="[1], [2]").strip() in retry_messages[3]["content"]
    assert result.unverified is False
    assert result.refused is False
    assert [c.doc_id for c in result.citations] == ["d1"]
    assert "[1]" in result.answer
    assert result.usage["total_tokens"] == 30  # accumulated across both calls


def test_retry_that_stays_uncited_is_flagged_unverified() -> None:
    completions = FakeOpenRouterClient(["No citation here.", "Still no citation."])
    service = make_service(openrouter_generator(completions))

    result = service.answer("What is the per-file limit?")

    assert len(completions.calls) == 2
    assert result.unverified is True
    assert result.citations == []
    # The retry is accepted only when it fixes the citation. Otherwise the first
    # answer stays, so a worse rewrite cannot replace a usable one.
    assert result.answer == "No citation here."


def test_invalid_marker_is_dropped_and_triggers_retry() -> None:
    completions = FakeOpenRouterClient(
        [
            "The limit is 10 MiB [7].",  # [7] points at no block
            "The limit is 10 MiB [1].",
        ]
    )
    service = make_service(openrouter_generator(completions))

    result = service.answer("What is the per-file limit?")

    assert len(completions.calls) == 2
    assert "[7]" not in result.answer
    assert result.unverified is False
    assert [c.marker for c in result.citations] == [1]


def test_only_one_retry_is_made() -> None:
    generator = RecordingGenerator(["uncited", "still uncited"])
    service = make_service(generator)

    result = service.answer("What is the per-file limit?")

    assert [call[0] for call in generator.calls] == ["generate", "regenerate_strict"]
    assert result.unverified is True


# --- refusal ---------------------------------------------------------------
def test_refusal_is_not_retried_and_not_unverified() -> None:
    completions = FakeOpenRouterClient([REFUSAL])
    service = make_service(openrouter_generator(completions))

    result = service.answer("What is the CEO's private phone number?")

    assert len(completions.calls) == 1, "a refusal must not trigger the strict retry"
    assert result.refused is True
    assert result.unverified is False
    assert result.citations == []
    assert result.answer == REFUSAL


def test_refusal_after_retry_is_accepted() -> None:
    completions = FakeOpenRouterClient(["The limit is probably 10 MiB.", REFUSAL])
    service = make_service(openrouter_generator(completions))

    result = service.answer("What is the per-file limit?")

    assert len(completions.calls) == 2
    assert result.refused is True
    assert result.unverified is False
    assert result.citations == []


def test_no_context_chunks_refuses_without_calling_the_model() -> None:
    completions = FakeOpenRouterClient(["should never be used"])
    service = make_service(openrouter_generator(completions), chunks=[])

    result = service.answer("What is the per-file limit?")

    assert completions.calls == []
    assert result.refused is True
    assert result.answer == REFUSAL
    assert result.unverified is False


# --- OpenRouter rerank -----------------------------------------------------
def test_rerank_reorders_candidates_by_model_score() -> None:
    chunks = [chunk("c0", "d0", "alpha"), chunk("c1", "d1", "beta"), chunk("c2", "d2", "gamma")]
    client = FakeRerankClient(order=[2, 0, 1], scores={0: 0.2, 1: 0.5, 2: 0.9})
    reranker = OpenRouterReranker(client=client, model="cohere/rerank-test")

    ranked = reranker.rerank("gamma alpha beta", chunks, top_n=3)

    assert [c.chunk_id for c in ranked] == ["c2", "c0", "c1"]
    assert [c.rerank_score for c in ranked] == [0.9, 0.2, 0.5]
    assert [c.score for c in ranked] == [0.9, 0.2, 0.5]
    assert reranker.name == "openrouter:cohere/rerank-test"


def test_rerank_sends_query_documents_and_top_n() -> None:
    chunks = [chunk("c0", "d0", "alpha"), chunk("c1", "d1", "beta")]
    client = FakeRerankClient(order=[1, 0])
    reranker = OpenRouterReranker(client=client, model="cohere/rerank-4-pro")

    ranked = reranker.rerank("which one", chunks, top_n=1)

    call = client.calls[0]
    assert call["model"] == "cohere/rerank-4-pro"
    assert call["query"] == "which one"
    assert call["documents"] == ["alpha", "beta"]
    assert call["top_n"] == 1
    assert len(ranked) == 1


def test_rerank_skips_call_with_no_candidates() -> None:
    client = FakeRerankClient(order=[])
    reranker = OpenRouterReranker(client=client, model="cohere/rerank-4-pro")

    assert reranker.rerank("anything", [], top_n=5) == []
    assert client.calls == []


def test_rerank_ignores_out_of_range_indexes() -> None:
    class OutOfRangeClient:
        def rerank(self, **kwargs):
            return [RerankHit(index=99, relevance_score=0.9), RerankHit(index=0, relevance_score=0.5)]

    chunks = [chunk("c0", "d0", "alpha")]
    ranked = OpenRouterReranker(OutOfRangeClient(), model="m").rerank("q", chunks, top_n=2)
    assert [c.chunk_id for c in ranked] == ["c0"]


def test_cli_ask_json_serialises_slot_dataclasses(monkeypatch, capsys) -> None:
    result = AnswerResult(
        question="What is the limit?",
        answer="The limit is 10 MiB [1].",
        citations=[
            Citation(marker=1, doc_id="d1", title="t", source_type="github", snippet="s")
        ],
        latency_ms={"total_ms": 12.0},
        model="openrouter:openai/gpt-5-mini",
        usage={"total_tokens": 42, "cost": 0.001},
    )

    class StubService:
        def answer(self, *args, **kwargs):
            return result

    monkeypatch.setattr("entsearch.cli.SearchService", lambda settings: StubService())
    assert cli.main(["ask", "What is the limit?", "--json"]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["answer"] == "The limit is 10 MiB [1]."
    assert payload["citations"][0]["doc_id"] == "d1"
    assert payload["usage"]["total_tokens"] == 42
