"""Codebase reading: walk the tree, filter, and load source files."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .config import Settings


@dataclass
class SourceFile:
    path: str          # path relative to the scanned root, forward slashes
    content: str
    est_tokens: int


def _is_binary(sample: bytes) -> bool:
    return b"\x00" in sample


def read_codebase(root: Path, settings: Settings) -> list[SourceFile]:
    """Collect analyzable source files under ``root``, sorted by path.

    Skips excluded directories, non-source extensions, oversized files, and
    binary content. Sorting keeps batch composition deterministic across runs
    (which also keeps any prompt-cache prefixes stable).
    """
    files: list[SourceFile] = []
    root = root.resolve()

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in settings.excluded_dirs
        )
        for name in sorted(filenames):
            full = Path(dirpath) / name
            if (
                full.suffix.lower() not in settings.extensions
                and name.lower() not in settings.special_filenames
            ):
                continue
            try:
                if full.stat().st_size > settings.max_file_bytes:
                    continue
                raw = full.read_bytes()
            except OSError:
                continue
            if _is_binary(raw[:8192]):
                continue
            text = raw.decode("utf-8", errors="replace")
            rel = full.relative_to(root).as_posix()
            files.append(
                SourceFile(
                    path=rel,
                    content=text,
                    est_tokens=settings.estimate_tokens(text),
                )
            )
    return files
