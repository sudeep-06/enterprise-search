"""OpenRouter client and provider resolution, tested against an in-memory HTTP transport."""

from __future__ import annotations

import json

import httpx
import pytest

from entsearch.answer import (
    ExtractiveAnswerGenerator,
    OpenRouterAnswerGenerator,
    get_answer_generator,
)
from entsearch.config import Settings
from entsearch.embeddings import HashingEmbedder, OpenRouterEmbedder, get_embedder
from entsearch.openrouter import (
    OpenRouterClient,
    OpenRouterError,
    client_from_settings,
)
from entsearch.rerank import LexicalReranker, OpenRouterReranker, get_reranker


def make_client(handler, **kwargs) -> OpenRouterClient:
    return OpenRouterClient(
        api_key="or-test-key",
        base_url="https://openrouter.test/api/v1",
        transport=httpx.MockTransport(handler),
        max_retries=kwargs.pop("max_retries", 2),
        **kwargs,
    )


def test_chat_sends_headers_payload_and_parses_content() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-5-mini",
                "choices": [{"message": {"content": "  The limit is 10 MiB [1].  "}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
            },
        )

    client = make_client(
        handler,
        site_url="https://search.example.com",
        app_name="Enterprise Search",
    )
    result = client.chat(
        model="openai/gpt-5-mini",
        messages=[{"role": "user", "content": "What is the limit?"}],
        max_tokens=256,
    )

    assert result.text == "The limit is 10 MiB [1]."
    assert result.model == "openai/gpt-5-mini"
    assert result.usage["total_tokens"] == 20
    request = seen[0]
    assert str(request.url) == "https://openrouter.test/api/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer or-test-key"
    assert request.headers["x-title"] == "Enterprise Search"
    assert request.headers["http-referer"] == "https://search.example.com"
    payload = json.loads(request.content)
    assert payload["model"] == "openai/gpt-5-mini"
    assert payload["max_tokens"] == 256
    assert payload["messages"][0]["content"] == "What is the limit?"


def test_chat_passes_response_format_for_json_judge() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "{}"}}], "usage": {}}
        )

    client = make_client(handler)
    client.chat(
        model="openai/gpt-5-mini",
        messages=[{"role": "user", "content": "grade"}],
        response_format={"type": "json_object"},
    )
    payload = json.loads(seen[0].content)
    assert payload["response_format"] == {"type": "json_object"}


def test_embed_orders_by_index_and_sends_batch() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.3, 0.4]},
                    {"index": 0, "embedding": [0.1, 0.2]},
                ]
            },
        )

    client = make_client(handler)
    vectors = client.embed(
        model="openai/text-embedding-3-large",
        inputs=["first", "second"],
        dimensions=2,
    )
    assert vectors == [[0.1, 0.2], [0.3, 4e-1]]
    payload = json.loads(seen[0].content)
    assert str(seen[0].url).endswith("/embeddings")
    assert payload["model"] == "openai/text-embedding-3-large"
    assert payload["input"] == ["first", "second"]
    assert payload["dimensions"] == 2
    assert payload["encoding_format"] == "float"


def test_embed_empty_input_makes_no_request() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("no request expected")

    assert make_client(handler).embed(model="m", inputs=[]) == []


def test_embed_returns_error_when_count_mismatches() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})

    with pytest.raises(OpenRouterError, match="1 embeddings for 2 inputs"):
        make_client(handler).embed(model="m", inputs=["a", "b"])


def test_rerank_sends_documents_and_sorts_results() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 0, "relevance_score": 0.2, "document": {"text": "alpha"}},
                    {"index": 2, "relevance_score": 0.9, "document": {"text": "gamma"}},
                ]
            },
        )

    client = make_client(handler)
    hits = client.rerank(
        model="cohere/rerank-4-pro",
        query="gamma",
        documents=["alpha", "beta", "gamma"],
        top_n=2,
    )
    assert [(hit.index, hit.relevance_score) for hit in hits] == [(2, 0.9), (0, 0.2)]
    payload = json.loads(seen[0].content)
    assert str(seen[0].url).endswith("/rerank")
    assert payload == {
        "model": "cohere/rerank-4-pro",
        "query": "gamma",
        "documents": ["alpha", "beta", "gamma"],
        "top_n": 2,
    }


def test_rerank_empty_documents_makes_no_request() -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("no request expected")

    assert make_client(handler).rerank(model="m", query="q", documents=[], top_n=3) == []


def test_retries_on_rate_limit_then_succeeds() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={"error": {"message": "slow down"}})
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "ok"}}], "usage": {}}
        )

    client = make_client(handler, max_retries=3)
    result = client.chat(model="m", messages=[{"role": "user", "content": "hi"}])
    assert result.text == "ok"
    assert calls["n"] == 2


def test_client_error_is_not_retried_and_explains_key() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(401, json={"error": {"message": "No auth credentials found"}})

    client = make_client(handler, max_retries=4)
    with pytest.raises(OpenRouterError) as info:
        client.chat(model="m", messages=[{"role": "user", "content": "hi"}])
    assert calls["n"] == 1
    assert info.value.status == 401
    assert "OPENROUTER_API_KEY" in str(info.value)
    assert "No auth credentials found" in str(info.value)


def test_network_error_is_retried_and_wrapped() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        raise httpx.ConnectError("connection refused", request=request)

    client = make_client(handler, max_retries=2)
    with pytest.raises(OpenRouterError, match="Could not reach OpenRouter"):
        client.chat(model="m", messages=[{"role": "user", "content": "hi"}])
    assert calls["n"] == 2


def test_client_requires_an_api_key() -> None:
    with pytest.raises(OpenRouterError, match="API key"):
        OpenRouterClient(api_key="")


def test_client_from_settings_uses_openrouter_configuration() -> None:
    settings = Settings(
        _env_file=None,
        openrouter_api_key="k",
        openrouter_base_url="https://example.test/api/v1/",
        openrouter_site_url="https://app.example.com",
        openrouter_app_name="Docs",
        openrouter_timeout_s=12,
        openrouter_max_retries=7,
    )
    client = client_from_settings(settings)
    assert client.base_url == "https://example.test/api/v1"
    assert client.max_retries == 7
    client.close()


# --- provider resolution ----------------------------------------------------
def test_auto_providers_use_openrouter_when_key_is_present() -> None:
    with_key = Settings(
        _env_file=None,
        llm_provider="auto",
        openrouter_api_key="k",
        openai_api_key="",
        google_api_key="",
        anthropic_api_key="",
        custom_api_key="",
        embedding_provider="auto",
        rerank_provider="auto",
        generation_provider="auto",
    )
    assert with_key.resolve_provider("embedding") == "openrouter"
    assert with_key.resolve_provider("rerank") == "openrouter"
    assert with_key.resolve_provider("generation") == "openrouter"


def test_auto_providers_fall_back_to_offline_without_key() -> None:
    no_key = Settings(
        _env_file=None,
        llm_provider="auto",
        openrouter_api_key="",
        openai_api_key="",
        google_api_key="",
        anthropic_api_key="",
        custom_api_key="",
        embedding_provider="auto",
        rerank_provider="auto",
        generation_provider="auto",
    )
    assert no_key.resolve_provider("embedding") == "hashing"
    assert no_key.resolve_provider("rerank") == "lexical"
    assert no_key.resolve_provider("generation") == "extractive"

    assert isinstance(get_embedder(no_key), HashingEmbedder)
    assert isinstance(get_reranker(no_key), LexicalReranker)
    assert isinstance(get_answer_generator(no_key), ExtractiveAnswerGenerator)


def test_explicit_offline_provider_wins_over_key() -> None:
    settings = Settings(
        _env_file=None,
        openrouter_api_key="k",
        embedding_provider="hashing",
        rerank_provider="lexical",
        generation_provider="extractive",
    )
    assert isinstance(get_embedder(settings), HashingEmbedder)
    assert isinstance(get_reranker(settings), LexicalReranker)
    assert isinstance(get_answer_generator(settings), ExtractiveAnswerGenerator)


def test_unknown_provider_is_rejected() -> None:
    with pytest.raises(ValueError, match="embedding_provider must be one of"):
        Settings(_env_file=None, embedding_provider="openai").resolve_provider("embedding")


def test_openrouter_components_are_built_with_key() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="auto",
        openrouter_api_key="k",
        openai_api_key="",
        google_api_key="",
        anthropic_api_key="",
        custom_api_key="",
        embedding_provider="auto",
        rerank_provider="auto",
        generation_provider="auto",
        embedding_dim=8,
        openrouter_max_retries=1,
    )
    embedder = get_embedder(settings)
    reranker = get_reranker(settings)
    generator = get_answer_generator(settings)
    assert isinstance(embedder, OpenRouterEmbedder)
    assert isinstance(reranker, OpenRouterReranker)
    assert isinstance(generator, OpenRouterAnswerGenerator)
    assert embedder.name == f"openrouter:{settings.embedding_model}:8"
    assert reranker.name.startswith("openrouter:")
    assert generator.name.startswith("openrouter:")


def test_embedder_rejects_dimension_mismatch() -> None:
    class WrongDimClient(OpenRouterClient):
        def __init__(self) -> None:  # skip real HTTP client
            pass

        def embed(self, *, model: str, inputs: list[str], dimensions: int | None = None):
            return [[0.1, 0.2]]

    embedder = OpenRouterEmbedder(WrongDimClient(), model="test/model", dim=3)
    with pytest.raises(OpenRouterError, match="returned 2 dimensions, expected 3"):
        embedder.embed_documents(["hello"])

