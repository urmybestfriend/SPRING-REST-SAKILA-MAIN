"""Two-phase extraction pipeline.

Phase 1 (map): analyze each token-bounded batch of files, extracting per-file
knowledge under BATCH_SCHEMA. Failed batches are split in half and retried
recursively, so one bad request never loses more than a single file. After
the first pass, files the model skipped are re-requested once.

Phase 2 (reduce): feed the compact per-file digests back to the model to
produce the project-level overview under OVERVIEW_SCHEMA. An overview failure
retries once with a compact digest, then degrades gracefully - per-file
results are still written.
"""

from __future__ import annotations

import datetime
import json
import logging
from pathlib import Path

from . import __version__
from .chunker import build_batches, render_batch
from .config import Settings
from .llm import ExtractionError, KnowledgeExtractor
from .reader import SourceFile, read_codebase
from .schemas import BATCH_SCHEMA, OVERVIEW_SCHEMA

log = logging.getLogger(__name__)

BATCH_SYSTEM_PROMPT = """\
You are a senior software engineer producing a structured knowledge base for a codebase.

You will receive a set of source files, each wrapped in <file path="..."> tags.
For every file, extract:
- a concise summary of its purpose,
- its architectural role,
- its significant public methods with full signatures (skip trivial getters/setters,
  generated boilerplate, and Lombok-generated members),
- notable internal and external dependencies,
- a complexity rating (low/medium/high) with the reason,
- anything a maintainer should know (patterns, risks, TODOs, unusual idioms).

Ground every statement in the code you were given. Use the file paths exactly as
provided. If a file is truncated, analyze what is present and note the truncation
under "noteworthy". Analyze every file you receive - do not skip any.
"""

OVERVIEW_SYSTEM_PROMPT = """\
You are a senior software architect. You will receive per-file analysis digests
covering an entire codebase. Synthesize them into a project-level overview:
purpose, architecture, technologies, key components, overall complexity, and
cross-cutting observations. Base every statement on the digests provided.

Be selective and brief - this is a synthesis, not an enumeration:
- key_components: at most 12 entries (the major modules/layers, never
  individual files),
- observations: at most 10 entries,
- every text field: a few sentences at most.
Reason efficiently and keep the total response short.
"""


def _digest_for_overview(file_entries: list[dict], settings: Settings) -> str:
    """Compact per-file digest for the reduce phase (path, role, summary,
    complexity - enough for synthesis without resending source code)."""
    lines = []
    for f in file_entries:
        lines.append(
            f"- {f['path']} [{f['role']}, complexity: {f['complexity']['rating']}]: "
            f"{f['summary']}"
        )
    digest = "\n".join(lines)
    # Safety valve for enormous repositories: keep the reduce request within
    # the same budget as the map requests.
    max_chars = int(settings.batch_token_budget * settings.chars_per_token)
    if len(digest) > max_chars:
        digest = digest[:max_chars] + "\n... [digest truncated to fit budget]"
    return digest


def synthesize_overview(
    extractor: KnowledgeExtractor,
    file_entries: list[dict],
    settings: Settings,
) -> tuple[dict | None, str | None]:
    """Produce the project overview; returns (overview, error).

    On failure (typically output truncation from an over-long response),
    retries once with a compact digest (paths and roles only) to reduce the
    material the model elaborates on.
    """
    try:
        return extractor.extract(
            OVERVIEW_SYSTEM_PROMPT,
            _digest_for_overview(file_entries, settings),
            OVERVIEW_SCHEMA,
        ), None
    except ExtractionError as e:
        log.warning("Overview synthesis failed (%s); retrying with a "
                    "compact digest", e)
    compact = "\n".join(
        f"- {f['path']} [{f['role']}, {f['complexity']['rating']}]"
        for f in file_entries
    )
    try:
        return extractor.extract(
            OVERVIEW_SYSTEM_PROMPT, compact, OVERVIEW_SCHEMA
        ), None
    except ExtractionError as e:
        log.error("Overview synthesis failed on retry: %s", e)
        return None, str(e)


def _analyze_batch(
    extractor: KnowledgeExtractor,
    batch: list[SourceFile],
    failures: list[dict],
) -> list[dict]:
    """Analyze one batch; on failure, split in half and retry recursively.

    Only a single file whose request still fails is abandoned (recorded in
    ``failures``).
    """
    try:
        result = extractor.extract(
            BATCH_SYSTEM_PROMPT, render_batch(batch), BATCH_SCHEMA
        )
        return result["files"]
    except ExtractionError as e:
        if len(batch) > 1:
            mid = len(batch) // 2
            log.warning(
                "Batch of %d files failed (%s); splitting and retrying",
                len(batch), e,
            )
            return (
                _analyze_batch(extractor, batch[:mid], failures)
                + _analyze_batch(extractor, batch[mid:], failures)
            )
        log.error("File %s failed: %s", batch[0].path, e)
        failures.append({"files": [batch[0].path], "error": str(e)})
        return []


def _ingest(
    batch: list[SourceFile],
    raw_entries: list[dict],
    entries_by_path: dict[str, dict],
) -> None:
    """Reconcile model output against what was actually sent.

    Drops entries for paths that were never in the batch (hallucinated) and
    duplicate entries for the same path (first one wins).
    """
    sent = {f.path for f in batch}
    for entry in raw_entries:
        path = entry.get("path")
        if path not in sent:
            log.warning("Dropping analysis for path not in batch: %r", path)
        elif path in entries_by_path:
            log.warning("Duplicate analysis for %s; keeping the first", path)
        else:
            entries_by_path[path] = entry


def run(root: Path, settings: Settings) -> dict:
    """Execute the full pipeline and return the knowledge document."""
    files = read_codebase(root, settings)
    if not files:
        raise ExtractionError(f"No analyzable source files found under {root}")
    log.info("Collected %d source files", len(files))

    batches = build_batches(files, settings)
    log.info("Packed into %d batch(es) of <= ~%d tokens",
             len(batches), settings.batch_token_budget)

    extractor = KnowledgeExtractor(settings)
    entries_by_path: dict[str, dict] = {}
    failures: list[dict] = []

    for i, batch in enumerate(batches, start=1):
        log.info("Batch %d/%d: %d files", i, len(batches), len(batch))
        _ingest(batch, _analyze_batch(extractor, batch, failures),
                entries_by_path)

    # Retry pass: files the model silently skipped (not hard failures).
    hard_failed = {p for f in failures for p in f["files"]}
    missing = [
        f for f in files
        if f.path not in entries_by_path and f.path not in hard_failed
    ]
    if missing:
        log.warning("%d file(s) missing from analyses; retrying once",
                    len(missing))
        for batch in build_batches(missing, settings):
            _ingest(batch, _analyze_batch(extractor, batch, failures),
                    entries_by_path)

    if not entries_by_path:
        raise ExtractionError("Every batch failed; no knowledge extracted.")

    file_entries = sorted(entries_by_path.values(), key=lambda f: f["path"])

    log.info("Synthesizing project overview from %d file analyses",
             len(file_entries))
    overview, overview_error = synthesize_overview(
        extractor, file_entries, settings
    )

    unanalyzed = sorted(
        f.path for f in files if f.path not in entries_by_path
    )

    return {
        "metadata": {
            "generator": f"code-knowledge-extractor {__version__}",
            "model": settings.model,
            "backend": settings.backend,
            "generated_at": datetime.datetime.now(datetime.timezone.utc)
            .isoformat(timespec="seconds"),
            "root": str(root.resolve()),
            "files_scanned": len(files),
            "files_analyzed": len(file_entries),
            "batches": len(batches),
            "failed_batches": failures,
            "unanalyzed_files": unanalyzed,
            "overview_error": overview_error,
            "token_usage": extractor.usage.as_dict(),
        },
        "project_overview": overview,
        "files": file_entries,
    }


def repair_overview(output: Path, settings: Settings) -> dict:
    """Fill in / regenerate the project overview of an existing knowledge
    file without re-running the per-file extraction batches."""
    document = json.loads(output.read_text(encoding="utf-8"))
    file_entries = document.get("files") or []
    if not file_entries:
        raise ExtractionError(f"{output} contains no file analyses to "
                              "synthesize an overview from.")
    extractor = KnowledgeExtractor(settings)
    overview, overview_error = synthesize_overview(
        extractor, file_entries, settings
    )
    if overview is None:
        raise ExtractionError(f"Overview synthesis failed: {overview_error}")
    document["project_overview"] = overview
    document["metadata"]["overview_error"] = None
    usage = document["metadata"].get("token_usage", {})
    for key, value in extractor.usage.as_dict().items():
        usage[key] = usage.get(key, 0) + value
    document["metadata"]["token_usage"] = usage
    return document


def write_output(document: dict, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8"
    )
