"""Answer quality metrics.

factuality / completeness  fraction of the benchmark's answer_facts supported by the
                           answer. With an OpenRouter key an LLM judge decides
                           "supported"; offline we use a lexical entailment proxy and
                           label it.
correctness                LLM judge against the gold answer (0-1).
                           Not available offline; reported as None.
citation_validity          fraction of cited markers that point at a real context block.
citation_coverage          fraction of answers that carry at least one citation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from ..config import Settings
from ..openrouter import OpenRouterClient, OpenRouterError, client_from_settings
from ..text import tokenize


def _content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if len(t) > 2}


def fact_supported_proxy(answer: str, fact: str, threshold: float = 0.7) -> bool:
    """Lexical proxy: the answer covers most content tokens of the fact.

    This is a lower bound on factuality, not a judge. It cannot detect a contradiction
    that reuses the same words. Use the LLM judge when a key is available.
    """
    fact_tokens = _content_tokens(fact)
    if not fact_tokens:
        return False
    answer_tokens = _content_tokens(answer)
    return len(fact_tokens & answer_tokens) / len(fact_tokens) >= threshold


JUDGE_PROMPT = """You are grading a RAG system for a company search evaluation.

Question: {question}
Reference answer: {gold}
Facts that a complete answer must state: {facts}
System answer: {answer}

Reply with JSON only:
{{"facts_supported": <0-1 fraction of the facts the system answer states correctly>,
  "correctness": <0-1 how well the answer matches the reference answer>,
  "reason": "<one short sentence>"}}"""


@dataclass
class Judge:
    client: OpenRouterClient | None = None
    model: str = "openai/gpt-5-mini"

    @classmethod
    def from_settings(cls, settings: Settings) -> Judge:
        if not settings.has_openrouter_key:
            return cls(None, settings.judge_model)
        return cls(client_from_settings(settings), settings.judge_model)

    def score(self, question: str, gold: str, facts: list[str], answer: str) -> dict:
        if self.client is None:
            supported = [fact_supported_proxy(answer, f) for f in facts] or [False]
            return {
                "facts_supported": sum(supported) / len(supported),
                "correctness": None,
                "judge": "lexical-proxy",
            }
        prompt = JUDGE_PROMPT.format(
            question=question, gold=gold, facts=json.dumps(facts), answer=answer
        )
        try:
            result = self.client.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
            )
            data = json.loads(result.text or "{}")
        except (OpenRouterError, json.JSONDecodeError):
            data = {}
        return {
            "facts_supported": float(data.get("facts_supported") or 0.0),
            "correctness": float(data.get("correctness") or 0.0),
            "judge": self.model,
        }


def citation_metrics(results: list) -> dict[str, float]:
    if not results:
        return {"citation_validity": 0.0, "citation_coverage": 0.0, "unverified_rate": 0.0}
    valid = sum(1 for r in results if r.citations and not r.unverified)
    cited = sum(1 for r in results if r.citations)
    return {
        "citation_validity": valid / len(results),
        "citation_coverage": cited / len(results),
        "unverified_rate": sum(1 for r in results if r.unverified) / len(results),
    }
