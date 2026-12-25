"""The one model-provider client: OpenRouter.

Chat, embeddings and reranking all go through OpenRouter's API:
  POST {base}/chat/completions
  POST {base}/embeddings
  POST {base}/rerank

Requests are plain JSON over httpx and are retried with exponential backoff on
rate limits, transient 5xx responses and network errors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import httpx
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
_RETRYABLE_STATUS = frozenset({408, 409, 429})


class OpenRouterError(RuntimeError):
    """OpenRouter returned an error, or could not be reached."""

    def __init__(self, message: str, *, status: int | None = None, body: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.body = body


class _Retryable(Exception):
    """Internal carrier so tenacity can retry without retrying 4xx client errors."""

    def __init__(self, error: OpenRouterError) -> None:
        self.error = error
        super().__init__(str(error))


@dataclass(slots=True)
class ChatResult:
    text: str
    model: str = ""
    usage: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RerankHit:
    index: int
    relevance_score: float


def _hint_for(status: int) -> str:
    if status == 401:
        return " Check OPENROUTER_API_KEY."
    if status == 402:
        return " OpenRouter credits are exhausted."
    if status == 403:
        return " The key or model is not permitted for this request."
    if status == 404:
        return " The model or endpoint was not found on OpenRouter."
    if status == 429:
        return " Rate limited by OpenRouter."
    return ""


class OpenRouterClient:
    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        *,
        provider: str = "openrouter",
        site_url: str = "",
        app_name: str = "Trellis",
        timeout: float = 90.0,
        max_retries: int = 4,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise OpenRouterError("API key is not configured")
        self.api_key = api_key.strip()
        self.provider = (provider or "openrouter").strip().lower()
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.max_retries = max(1, int(max_retries))
        if self.provider == "anthropic":
            headers = {
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
                "Accept": "application/json",
            }
        else:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "X-Title": app_name or "Trellis",
            }
            if site_url and self.provider == "openrouter":
                headers["HTTP-Referer"] = site_url
        self._client = httpx.Client(timeout=timeout, transport=transport, headers=headers)

    # --- plumbing ----------------------------------------------------------
    def _error_from_response(self, response: httpx.Response) -> OpenRouterError:
        message = ""
        try:
            data = response.json()
            error = data.get("error") if isinstance(data, dict) else None
            if isinstance(error, dict):
                message = str(error.get("message") or "")
            elif error:
                message = str(error)
            elif isinstance(data, dict):
                message = str(data.get("message") or data.get("detail") or "")
        except ValueError:
            message = response.text
        message = (message or "").strip() or f"HTTP {response.status_code}"
        detail = f"OpenRouter {response.status_code}: {message}{_hint_for(response.status_code)}"
        return OpenRouterError(
            detail, status=response.status_code, body=response.text[:2000]
        )

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/{path.lstrip('/')}"

        def attempt() -> dict[str, Any]:
            try:
                response = self._client.post(url, json=payload)
            except httpx.HTTPError as exc:
                raise _Retryable(OpenRouterError(f"Could not reach OpenRouter: {exc}")) from exc
            if response.status_code in _RETRYABLE_STATUS or response.status_code >= 500:
                error = self._error_from_response(response)
                raise _Retryable(error)
            if response.status_code >= 400:
                raise self._error_from_response(response)
            try:
                data = response.json()
            except ValueError as exc:
                raise OpenRouterError(
                    "OpenRouter returned a non-JSON response", status=response.status_code
                ) from exc
            if not isinstance(data, dict):
                raise OpenRouterError("OpenRouter returned an unexpected response shape")
            return data

        retrying = Retrying(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(multiplier=0.5, min=0.5, max=8),
            retry=retry_if_exception_type(_Retryable),
            reraise=True,
        )
        try:
            return retrying(attempt)
        except _Retryable as exc:
            raise exc.error from None

    # --- endpoints ---------------------------------------------------------
    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int | None = None,
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ChatResult:
        if self.provider == "anthropic":
            system_parts = [m["content"] for m in messages if m.get("role") == "system"]
            non_system = [
                {"role": m["role"], "content": m["content"]}
                for m in messages
                if m.get("role") != "system"
            ]
            payload: dict[str, Any] = {
                "model": model,
                "messages": non_system,
                "max_tokens": int(max_tokens or 1024),
            }
            if system_parts:
                payload["system"] = "\n\n".join(system_parts)
            if temperature is not None:
                payload["temperature"] = temperature
            data = self._post("messages", payload)
            blocks = data.get("content") or []
            text = "".join(
                str(block.get("text", ""))
                for block in blocks
                if isinstance(block, dict) and block.get("type") == "text"
            )
            return ChatResult(
                text=text.strip(),
                model=str(data.get("model") or model),
                usage=dict(data.get("usage") or {}),
            )

        payload = {"model": model, "messages": messages}
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if temperature is not None:
            payload["temperature"] = temperature
        if response_format is not None:
            payload["response_format"] = response_format
        data = self._post("chat/completions", payload)
        choices = data.get("choices") or []
        message = (choices[0].get("message") or {}) if choices else {}
        content = message.get("content") or ""
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", "")) for part in content if isinstance(part, dict)
            )
        return ChatResult(
            text=str(content).strip(),
            model=str(data.get("model") or model),
            usage=dict(data.get("usage") or {}),
        )

    def embed(
        self,
        *,
        model: str,
        inputs: list[str],
        dimensions: int | None = None,
    ) -> list[list[float]]:
        if not inputs:
            return []
        payload: dict[str, Any] = {
            "model": model,
            "input": inputs,
            "encoding_format": "float",
        }
        if dimensions:
            payload["dimensions"] = int(dimensions)
        data = self._post("embeddings", payload)
        rows = data.get("data") or []
        ordered = sorted(rows, key=lambda row: int(row.get("index", 0)))
        vectors: list[list[float]] = []
        for row in ordered:
            embedding = row.get("embedding")
            if not isinstance(embedding, list):
                raise OpenRouterError("OpenRouter returned an embedding that is not a float list")
            vectors.append([float(value) for value in embedding])
        if len(vectors) != len(inputs):
            raise OpenRouterError(
                f"OpenRouter returned {len(vectors)} embeddings for {len(inputs)} inputs"
            )
        return vectors

    def rerank(
        self,
        *,
        model: str,
        query: str,
        documents: list[str],
        top_n: int,
    ) -> list[RerankHit]:
        if not documents:
            return []
        top_n = max(1, min(int(top_n), len(documents)))
        data = self._post(
            "rerank",
            {"model": model, "query": query, "documents": documents, "top_n": top_n},
        )
        hits: list[RerankHit] = []
        for row in data.get("results") or []:
            try:
                hits.append(
                    RerankHit(
                        index=int(row["index"]),
                        relevance_score=float(row.get("relevance_score", 0.0)),
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        hits.sort(key=lambda hit: hit.relevance_score, reverse=True)
        return hits[:top_n]

    def close(self) -> None:
        self._client.close()


def client_from_settings(settings: Any) -> OpenRouterClient:
    """Build the model-provider client from app settings."""
    provider = getattr(settings, "active_llm_provider", "openrouter")
    api_key = getattr(settings, "active_api_key", "") or getattr(settings, "openrouter_api_key", "")
    base_url = getattr(settings, "active_base_url", "") or getattr(
        settings, "openrouter_base_url", DEFAULT_BASE_URL
    )
    return OpenRouterClient(
        api_key=api_key,
        base_url=base_url,
        provider=provider if provider != "offline" else "openrouter",
        site_url=getattr(settings, "openrouter_site_url", ""),
        app_name=getattr(settings, "openrouter_app_name", "Trellis"),
        timeout=float(getattr(settings, "openrouter_timeout_s", 90.0)),
        max_retries=int(getattr(settings, "openrouter_max_retries", 4)),
    )
