"""Model-calling paths, tested with fake OpenAI and Cohere clients.

No API keys, no network. These tests cover the three paths that the offline fallback
cannot reach: the strict citation retry, the refusal, and Cohere rerank ordering.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from types import SimpleNamespace

from entsearch import cli
from entsearch.answer import REFUSAL, STRICT_RETRY, OpenAIAnswerGenerator
from entsearch.config import Settings
from entsearch.models import AnswerResult, Citation, RetrievedChunk
from entsearch.rerank import CohereReranker
from entsearch.service import SearchService


# --- fakes -----------------------------------------------------------------
@dataclass
class _Message:
    content: str


@dataclass
class _Choice:
    message: _Message


@dataclass
class _Completion:
    choices: list[_Choice]


class FakeCompletions:
    """Replays scripted replies and records every request."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return _Completion(choices=[_Choice(message=_Message(content=self.replies.pop(0)))])


class FakeOpenAI:
    def __init__(self, completions: FakeCompletions) -> None:
        self.chat = SimpleNamespace(completions=completions)


class FakeCohereClient:
    def __init__(self, order: list[int], scores: dict[int, float] | None = None) -> None:
        self.order = order
        self.scores = scores or {i: 1.0 - i / 10 for i in order}
        self.calls: list[dict] = []

    def rerank(self, *, model, query, documents, top_n, max_tokens_per_doc, **kwargs):
        self.calls.append(
            {
                "model": model,
                "query": query,
                "documents": list(documents),
                "top_n": top_n,
                "max_tokens_per_doc": max_tokens_per_doc,
            }
        )
        picked = self.order[:top_n]
        return SimpleNamespace(
            results=[SimpleNamespace(index=i, relevance_score=self.scores[i]) for i in picked]
        )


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
    service.settings = Settings(context_max_chunks=5, qdrant_url="")
    service.generator = generator
    service.retriever = FakeRetriever(chunks if chunks is not None else two_chunks())
    return service


def openai_generator(completions: FakeCompletions) -> OpenAIAnswerGenerator:
    return OpenAIAnswerGenerator(
        api_key="",
        model="gpt-test",
        max_tokens=256,
        client=FakeOpenAI(completions),
    )


# --- citation retry --------------------------------------------------------
def test_retry_recovers_when_second_answer_cites() -> None:
    completions = FakeCompletions(
        [
            "The per-file limit is 10 MiB.",  # no marker
            "The per-file limit is 10 MiB [1].",
        ]
    )
    service = make_service(openai_generator(completions))

    result = service.answer("What is the per-file limit?")

    assert len(completions.calls) == 2
    retry_messages = completions.calls[1]["messages"]
    assert [m["role"] for m in retry_messages] == ["system", "user", "assistant", "user"]
    assert retry_messages[2]["content"] == "The per-file limit is 10 MiB."
    assert STRICT_RETRY.format(markers="[1], [2]").strip() in retry_messages[3]["content"]
    assert result.unverified is False
    assert result.refused is False
    assert [c.doc_id for c in result.citations] == ["d1"]
    assert "[1]" in result.answer


def test_retry_that_stays_uncited_is_flagged_unverified() -> None:
    completions = FakeCompletions(["No citation here.", "Still no citation."])
    service = make_service(openai_generator(completions))

    result = service.answer("What is the per-file limit?")

    assert len(completions.calls) == 2
    assert result.unverified is True
    assert result.citations == []
    # The retry is accepted only when it fixes the citation. Otherwise the first
    # answer stays, so a worse rewrite cannot replace a usable one.
    assert result.answer == "No citation here."


def test_invalid_marker_is_dropped_and_triggers_retry() -> None:
    completions = FakeCompletions(
        [
            "The limit is 10 MiB [7].",  # [7] points at no block
            "The limit is 10 MiB [1].",
        ]
    )
    service = make_service(openai_generator(completions))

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
    completions = FakeCompletions([REFUSAL])
    service = make_service(openai_generator(completions))

    result = service.answer("What is the CEO's private phone number?")

    assert len(completions.calls) == 1, "a refusal must not trigger the strict retry"
    assert result.refused is True
    assert result.unverified is False
    assert result.citations == []
    assert result.answer == REFUSAL


def test_refusal_after_retry_is_accepted() -> None:
    completions = FakeCompletions(["The limit is probably 10 MiB.", REFUSAL])
    service = make_service(openai_generator(completions))

    result = service.answer("What is the per-file limit?")

    assert len(completions.calls) == 2
    assert result.refused is True
    assert result.unverified is False
    assert result.citations == []


def test_no_context_chunks_refuses_without_calling_the_model() -> None:
    completions = FakeCompletions(["should never be used"])
    service = make_service(openai_generator(completions), chunks=[])

    result = service.answer("What is the per-file limit?")

    assert completions.calls == []
    assert result.refused is True
    assert result.answer == REFUSAL
    assert result.unverified is False


# --- Cohere rerank ---------------------------------------------------------
def test_cohere_rerank_reorders_candidates_by_model_score() -> None:
    chunks = [chunk("c0", "d0", "alpha"), chunk("c1", "d1", "beta"), chunk("c2", "d2", "gamma")]
    client = FakeCohereClient(order=[2, 0, 1], scores={0: 0.2, 1: 0.5, 2: 0.9})
    reranker = CohereReranker(api_key="", model="rerank-test", client=client)

    ranked = reranker.rerank("gamma alpha beta", chunks, top_n=3)

    assert [c.chunk_id for c in ranked] == ["c2", "c0", "c1"]
    assert [c.rerank_score for c in ranked] == [0.9, 0.2, 0.5]
    assert [c.score for c in ranked] == [0.9, 0.2, 0.5]
    assert "cohere" in reranker.name


def test_cohere_rerank_sends_query_documents_and_top_n() -> None:
    chunks = [chunk("c0", "d0", "alpha"), chunk("c1", "d1", "beta")]
    client = FakeCohereClient(order=[1, 0])
    reranker = CohereReranker(api_key="", model="rerank-v4.0-pro", client=client)

    ranked = reranker.rerank("which one", chunks, top_n=1)

    call = client.calls[0]
    assert call["model"] == "rerank-v4.0-pro"
    assert call["query"] == "which one"
    assert call["documents"] == ["alpha", "beta"]
    assert call["top_n"] == 1
    assert call["max_tokens_per_doc"] == 1024
    assert len(ranked) == 1


def test_cli_ask_json_serialises_slot_dataclasses(monkeypatch, capsys) -> None:
    result = AnswerResult(
        question="What is the limit?",
        answer="The limit is 10 MiB [1].",
        citations=[
            Citation(marker=1, doc_id="d1", title="t", source_type="github", snippet="s")
        ],
        latency_ms={"total_ms": 12.0},
        model="extractive",
    )

    class StubService:
        def answer(self, *args, **kwargs):
            return result

    monkeypatch.setattr("entsearch.cli.SearchService", lambda settings: StubService())
    assert cli.main(["ask", "What is the limit?", "--json"]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["answer"] == "The limit is 10 MiB [1]."
    assert payload["citations"][0]["doc_id"] == "d1"


def test_cohere_rerank_skips_call_with_no_candidates() -> None:
    client = FakeCohereClient(order=[])
    reranker = CohereReranker(api_key="", model="rerank-v4.0-pro", client=client)

    assert reranker.rerank("anything", [], top_n=5) == []
    assert client.calls == []
