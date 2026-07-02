"""LLM integration: LangChain + NVIDIA's OpenAI-compatible API.

LangChain (the ``langchain-openai`` package) facilitates the interaction
between the code and the LLM, targeting NVIDIA's hosted endpoint
(``integrate.api.nvidia.com``) which serves open-weights models such as
``openai/gpt-oss-120b``. The API key is read from the ``NVIDIA_API_KEY``
environment variable — never hardcode it.

Guarantees:
- structured outputs enforced by the endpoint's native JSON-schema mode
  (``with_structured_output(..., method="json_schema", strict=True)``), so
  every response is valid, machine-readable JSON conforming to our schemas,
- truncation and refusal finish reasons surfaced as explicit errors,
- automatic retries on rate limits / transient server errors (built into the
  underlying client).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

from .config import Settings

log = logging.getLogger(__name__)


class ExtractionError(RuntimeError):
    """Raised when a request cannot produce usable structured output."""


@dataclass
class UsageTotals:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    requests: int = 0

    def add_counts(self, input_tokens: int, output_tokens: int,
                   cache_read: int, cache_write: int) -> None:
        self.requests += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cache_read_tokens += cache_read
        self.cache_write_tokens += cache_write

    def as_dict(self) -> dict:
        return {
            "requests": self.requests,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_input_tokens": self.cache_read_tokens,
            "cache_creation_input_tokens": self.cache_write_tokens,
        }


@dataclass
class KnowledgeExtractor:
    """LangChain-facilitated extraction against the NVIDIA endpoint."""

    settings: Settings
    usage: UsageTotals = field(default_factory=UsageTotals)

    def __post_init__(self) -> None:
        from langchain_openai import ChatOpenAI

        api_key = os.environ.get("NVIDIA_API_KEY")
        if not api_key:
            raise ExtractionError(
                "NVIDIA_API_KEY environment variable is not set. "
                "Get a key at https://build.nvidia.com and export it."
            )
        self._llm = ChatOpenAI(
            model=self.settings.model,
            base_url=self.settings.nvidia_base_url,
            api_key=api_key,
            max_tokens=self.settings.max_output_tokens,
        )
        log.info("LLM backend: nvidia (%s)", self.settings.model)

    def extract(self, system_prompt: str, user_text: str, schema: dict) -> dict:
        """Run one extraction request and return the parsed JSON object."""
        from langchain_core.messages import HumanMessage, SystemMessage

        structured = self._llm.with_structured_output(
            schema, method="json_schema", include_raw=True, strict=True
        )
        try:
            result = structured.invoke(
                [SystemMessage(content=system_prompt),
                 HumanMessage(content=user_text)]
            )
        except Exception as e:  # provider/LangChain failures
            raise ExtractionError(f"LLM invocation failed: {e}") from e

        raw = result.get("raw")
        self._record_usage(raw)
        self._check_finish_reason(raw)

        if result.get("parsing_error") is not None:
            raise ExtractionError(
                f"Structured output parsing failed: {result['parsing_error']}"
            )
        parsed = result.get("parsed")
        if parsed is None:
            raise ExtractionError("Response contained no structured output.")
        return parsed

    def _record_usage(self, raw) -> None:
        meta = getattr(raw, "usage_metadata", None) or {}
        details = meta.get("input_token_details") or {}
        self.usage.add_counts(
            meta.get("input_tokens", 0) or 0,
            meta.get("output_tokens", 0) or 0,
            details.get("cache_read", 0) or 0,
            details.get("cache_creation", 0) or 0,
        )

    @staticmethod
    def _check_finish_reason(raw) -> None:
        meta = getattr(raw, "response_metadata", None) or {}
        finish = meta.get("finish_reason") or meta.get("stop_reason")
        if finish == "content_filter":
            raise ExtractionError("The model refused this request.")
        if finish == "length":
            raise ExtractionError(
                "Output truncated at max_tokens; reduce the batch size "
                "(--batch-tokens) and retry."
            )
