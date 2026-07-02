# Code Knowledge Extractor

A Python program that reads a codebase, feeds it to an LLM within token
limits, and produces a structured, machine-readable JSON knowledge base
containing:

- a high-level **project overview** (purpose, architecture, technologies, key
  components, overall complexity, cross-cutting observations), and
- **per-file knowledge**: summary, architectural role, key methods with full
  signatures and descriptions, dependencies, a complexity rating with
  justification, and noteworthy aspects (patterns, risks, TODOs).

The LLM is **`openai/gpt-oss-120b`** served by **NVIDIA's API**
(`integrate.api.nvidia.com`), and **LangChain** (`langchain-openai`)
facilitates the interaction between the code and the LLM.

## Quick start

```bash
cd code-knowledge-extractor
pip install -r requirements.txt

# Credentials: an NVIDIA API key from https://build.nvidia.com
export NVIDIA_API_KEY=nvapi-...        # PowerShell: $env:NVIDIA_API_KEY = "nvapi-..."

# Analyze the parent project and write knowledge.json
python -m extractor --root .. --output knowledge.json
```

CLI options:

| Flag | Default | Meaning |
|---|---|---|
| `--root` | `.` | Codebase directory to analyze |
| `--output` | `knowledge.json` | Output JSON path |
| `--model` | `openai/gpt-oss-120b` | Model ID on NVIDIA's endpoint |
| `--batch-tokens` | `16000` | Approximate input-token budget per request |
| `--include-ext .EXT` | — | Extra file extension to analyze (repeatable) |
| `--exclude-dir NAME` | — | Extra directory name to skip (repeatable) |
| `--overview-only` | off | Regenerate just the project overview in an existing output file |
| `--verbose` | off | Debug logging |

Run the unit tests (no API key needed — they cover the deterministic parts):

```bash
python -m unittest discover -s tests -v
```

## Approach

The pipeline is a **map-reduce over the codebase**:

```
read_codebase ──► build_batches ──► LLM (per batch, BATCH_SCHEMA) ────┐   map
                                                                      │
        project overview  ◄── LLM (OVERVIEW_SCHEMA) ◄── digests ◄─────┘   reduce
```

1. **Reading** (`reader.py`) — walks the tree, keeping source/config
   extensions plus docs (`.md`) and well-known extensionless files
   (`Dockerfile`, `Makefile`, ...), skipping build/VCS/IDE directories,
   oversized files (>200 KB, almost always generated), and binary content.
   CI workflows under `.github/` are included as architectural signal.
   Files are sorted so runs are deterministic.
2. **Token-limit handling** (`chunker.py`) — files are greedily packed into
   batches under a configurable token budget (default 16K estimated input
   tokens per request, well inside the model's 128K context window, and small
   enough that each batch's response JSON plus the model's reasoning tokens
   stay under the 32K output cap). Token counts are estimated conservatively
   at 3.5 characters/token for code. A single file larger than the whole
   budget is truncated with an explicit marker so the model knows the content
   is incomplete.
3. **LLM integration** (`llm.py`) — **LangChain** (`langchain-openai`)
   pointed at NVIDIA's OpenAI-compatible endpoint:
   - **Model**: `openai/gpt-oss-120b`, an open-weights Mixture-of-Experts
     reasoning model well suited to code comprehension.
   - **Structured outputs**: every request uses
     `with_structured_output(schema, method="json_schema", strict=True)`,
     which drives the endpoint's native JSON-schema mode — the API
     *guarantees* the response conforms to our schema, no brittle
     parse-and-retry logic.
   - **Typed failure handling**: truncation (`length`) and refusal
     (`content_filter`) finish reasons are surfaced as explicit errors that
     the pipeline's retry logic acts on; rate limits and transient server
     errors are retried automatically by the underlying client.
4. **Knowledge extraction** (`pipeline.py`, `schemas.py`) — phase 1 extracts
   per-file knowledge per batch; phase 2 sends compact per-file digests (not
   the source again) to synthesize the project overview. Results are merged
   with run metadata (model, timestamps, token usage, any failures) into one
   JSON document.

## Output format

```jsonc
{
  "metadata": {
    "generator": "code-knowledge-extractor 1.0.0",
    "model": "openai/gpt-oss-120b",
    "backend": "nvidia",
    "generated_at": "...",
    "files_scanned": 216,
    "files_analyzed": 216,
    "batches": 11,
    "failed_batches": [],
    "unanalyzed_files": [],
    "overview_error": null,
    "token_usage": { "requests": 12, "input_tokens": ..., "output_tokens": ... }
  },
  "project_overview": {
    "name": "...", "purpose": "...", "architecture": "...",
    "technologies": ["..."],
    "key_components": [{ "name": "...", "description": "..." }],
    "overall_complexity": { "rating": "medium", "notes": "..." },
    "observations": ["..."]
  },
  "files": [
    {
      "path": "src/main/java/...",
      "summary": "...", "role": "REST controller",
      "key_methods": [
        { "name": "...", "signature": "...", "description": "...", "visibility": "public" }
      ],
      "dependencies": ["..."],
      "complexity": { "rating": "low", "notes": "..." },
      "noteworthy": ["..."]
    }
  ]
}
```

## Best practices applied

- **Guaranteed machine-readable output** — schema-enforced structured outputs
  instead of "please respond in JSON" prompting.
- **Token-limit safety** — conservative estimation plus a hard per-request
  budget sized to the model's context and output caps; explicit truncation
  markers instead of silent data loss.
- **Efficiency** — the reduce phase reuses compact digests rather than
  resending source code; batch sizes tuned so reasoning-heavy responses fit
  the output cap without retries.
- **Resilience** —
  - rate limits and transient server errors are retried automatically by the
    underlying client;
  - a failed batch is **split in half and retried recursively**, so one bad
    request loses at most a single file (recorded in
    `metadata.failed_batches`);
  - **coverage reconciliation**: model output is checked against the exact
    file paths sent — hallucinated paths are dropped, duplicates deduplicated,
    and any files the model silently skipped are **re-requested once**
    (remaining gaps surface in `metadata.unanalyzed_files`);
  - truncation and refusal finish reasons are handled explicitly;
  - an overview-synthesis failure retries once with a compact digest, then
    degrades gracefully — per-file results are still written, with the error
    in `metadata.overview_error`; `--overview-only` repairs the overview in
    an existing output file without re-running per-file extraction.
- **Determinism** — sorted traversal gives stable batch composition across
  runs.
- **Credential hygiene** — the API key is read only from the
  `NVIDIA_API_KEY` environment variable; it is never written to disk or into
  the output.
- **Tested** — the deterministic layers (reader, chunker, reconciliation,
  split-retry, schema rules, extractor construction) are covered by a unit
  test suite that runs offline.

## Why LangChain + NVIDIA's API?

The task calls for a framework such as LangChain to facilitate the
code-to-LLM interaction; this tool uses LangChain's `langchain-openai`
package, whose `with_structured_output(..., method="json_schema")` runnable
drives the endpoint's native structured-output guarantee. NVIDIA's hosted
endpoint is OpenAI-compatible and serves `gpt-oss-120b`, an open-weights
Mixture-of-Experts reasoning model — a strong, cost-effective choice for
code comprehension. Because the integration is OpenAI-compatible and
isolated behind the `KnowledgeExtractor` facade, pointing the tool at a
different provider or model is a small, localized change.

## Assumptions & limitations

- Analyzes text source files only; binaries, generated artifacts, and files
  over 200 KB are skipped by design (extensions/limits configurable in
  `config.py`).
- Token counts are *estimated* (chars/3.5); the conservative estimate plus
  headroom to the 128K context window keeps requests safe without an extra
  counting round-trip.
- Batches group files by directory order, so a batch usually contains related
  files, but cross-batch relationships are only reconciled in the overview
  (reduce) phase.
- `gpt-oss-120b` is a reasoning model: its hidden reasoning tokens count
  toward the 32K output cap, which is why the batch budget defaults to 16K —
  raising `--batch-tokens` increases the chance of truncation-and-split
  retries.
- The quality of extracted knowledge is bounded by the model; statements are
  grounded in the provided code by prompt instruction, but as with any LLM
  output, spot-check critical claims.
- Requires network access and an NVIDIA API key (`NVIDIA_API_KEY`). NVIDIA's
  free endpoints are rate-limited; large codebases simply take longer.
