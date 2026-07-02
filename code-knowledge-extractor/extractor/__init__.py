"""Codebase knowledge extractor.

Reads a codebase, feeds it to Claude in token-bounded batches, and produces a
structured JSON knowledge base (project overview, per-file summaries, method
signatures, complexity notes).
"""

__version__ = "1.0.0"
