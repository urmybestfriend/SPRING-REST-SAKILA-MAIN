"""Batching: pack files into token-bounded groups for the LLM."""

from __future__ import annotations

from .config import Settings
from .reader import SourceFile

TRUNCATION_MARKER = "\n... [TRUNCATED: file exceeds the per-request token budget] ...\n"


def build_batches(files: list[SourceFile], settings: Settings) -> list[list[SourceFile]]:
    """Greedily pack files into batches under ``batch_token_budget``.

    A single file larger than the whole budget is truncated (with an explicit
    marker so the model knows the content is incomplete) rather than dropped.
    """
    batches: list[list[SourceFile]] = []
    current: list[SourceFile] = []
    current_tokens = 0
    budget = settings.batch_token_budget

    for f in files:
        if f.est_tokens > budget:
            max_chars = int(budget * settings.chars_per_token) - len(TRUNCATION_MARKER)
            f = SourceFile(
                path=f.path,
                content=f.content[:max_chars] + TRUNCATION_MARKER,
                est_tokens=budget,
            )
        if current and current_tokens + f.est_tokens > budget:
            batches.append(current)
            current, current_tokens = [], 0
        current.append(f)
        current_tokens += f.est_tokens

    if current:
        batches.append(current)
    return batches


def render_batch(batch: list[SourceFile]) -> str:
    """Render a batch as clearly delimited file blocks for the prompt."""
    parts = []
    for f in batch:
        parts.append(f'<file path="{f.path}">\n{f.content}\n</file>')
    return "\n\n".join(parts)
