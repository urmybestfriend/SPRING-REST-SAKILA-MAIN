"""CLI entry point: ``python -m extractor --root <codebase> --output knowledge.json``"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import Settings
from .llm import ExtractionError
from .pipeline import repair_overview, run, write_output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="extractor",
        description="Extract structured knowledge from a codebase using Claude.",
    )
    parser.add_argument(
        "--root", type=Path, default=Path("."),
        help="Root directory of the codebase to analyze (default: current directory).",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("knowledge.json"),
        help="Path of the JSON knowledge file to write (default: knowledge.json).",
    )
    parser.add_argument(
        "--model", default=None,
        help="Model ID on NVIDIA's endpoint (default: openai/gpt-oss-120b).",
    )
    parser.add_argument(
        "--batch-tokens", type=int, default=None,
        help="Approximate token budget per request batch (default: 16000).",
    )
    parser.add_argument(
        "--include-ext", action="append", default=[], metavar=".EXT",
        help="Additional file extension to analyze (repeatable), e.g. --include-ext .txt",
    )
    parser.add_argument(
        "--exclude-dir", action="append", default=[], metavar="NAME",
        help="Additional directory name to skip (repeatable), e.g. --exclude-dir docs",
    )
    parser.add_argument(
        "--overview-only", action="store_true",
        help="Only (re)generate the project overview inside an existing "
             "output file, without re-running per-file extraction.",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Enable debug logging.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )

    settings = Settings()
    if args.model:
        settings.model = args.model
    if args.batch_tokens:
        settings.batch_token_budget = args.batch_tokens
    for ext in args.include_ext:
        settings.extensions.add(ext.lower() if ext.startswith(".") else f".{ext.lower()}")
    settings.excluded_dirs.update(args.exclude_dir)

    if args.overview_only:
        if not args.output.is_file():
            print(f"error: {args.output} does not exist", file=sys.stderr)
            return 2
        try:
            document = repair_overview(args.output, settings)
        except ExtractionError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        write_output(document, args.output)
        print(f"Regenerated project overview in {args.output}")
        return 0

    if not args.root.is_dir():
        print(f"error: {args.root} is not a directory", file=sys.stderr)
        return 2

    try:
        document = run(args.root, settings)
    except ExtractionError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    write_output(document, args.output)

    meta = document["metadata"]
    usage = meta["token_usage"]
    print(
        f"\nWrote {args.output}\n"
        f"  files analyzed : {meta['files_analyzed']}/{meta['files_scanned']}\n"
        f"  requests       : {usage['requests']}\n"
        f"  input tokens   : {usage['input_tokens']}"
        f" (+{usage['cache_read_input_tokens']} cached reads)\n"
        f"  output tokens  : {usage['output_tokens']}"
    )
    if meta["failed_batches"]:
        print(f"  WARNING: {len(meta['failed_batches'])} request(s) failed — "
              f"see metadata.failed_batches in the output.")
    if meta["unanalyzed_files"]:
        print(f"  WARNING: {len(meta['unanalyzed_files'])} file(s) have no "
              f"analysis — see metadata.unanalyzed_files.")
    if meta["overview_error"]:
        print("  WARNING: project overview synthesis failed — "
              "see metadata.overview_error.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
