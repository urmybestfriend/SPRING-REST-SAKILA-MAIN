"""Unit tests for the deterministic parts of the pipeline (no API calls).

Run from the code-knowledge-extractor directory:
    python -m unittest discover -s tests -v
"""

import tempfile
import unittest
from pathlib import Path

from extractor.chunker import TRUNCATION_MARKER, build_batches, render_batch
from extractor.config import Settings
from extractor.pipeline import _analyze_batch, _digest_for_overview, _ingest
from extractor.reader import SourceFile, read_codebase
from extractor.schemas import BATCH_SCHEMA, OVERVIEW_SCHEMA


def make_file(path: str, tokens: int) -> SourceFile:
    return SourceFile(path=path, content="x" * tokens, est_tokens=tokens)


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.settings = Settings()

    def test_collects_filters_and_sorts(self):
        (self.root / "src").mkdir()
        (self.root / "src" / "B.java").write_text("class B {}", encoding="utf-8")
        (self.root / "A.java").write_text("class A {}", encoding="utf-8")
        (self.root / "Dockerfile").write_text("FROM eclipse-temurin:17", encoding="utf-8")
        (self.root / "notes.xyz").write_text("not source", encoding="utf-8")
        (self.root / "build").mkdir()
        (self.root / "build" / "Gen.java").write_text("class Gen {}", encoding="utf-8")
        (self.root / "img.java").write_bytes(b"\x00\x01\x02binary")
        (self.root / "huge.java").write_text(
            "x" * (self.settings.max_file_bytes + 1), encoding="utf-8"
        )

        files = read_codebase(self.root, self.settings)
        paths = [f.path for f in files]

        self.assertEqual(paths, ["A.java", "Dockerfile", "src/B.java"])
        self.assertNotIn("build/Gen.java", paths)   # excluded dir
        self.assertNotIn("img.java", paths)         # binary
        self.assertNotIn("huge.java", paths)        # oversized
        self.assertNotIn("notes.xyz", paths)        # unknown extension
        self.assertEqual(paths, sorted(paths))      # deterministic order

    def test_relative_posix_paths(self):
        (self.root / "a" / "b").mkdir(parents=True)
        (self.root / "a" / "b" / "C.java").write_text("class C {}", encoding="utf-8")
        files = read_codebase(self.root, self.settings)
        self.assertEqual(files[0].path, "a/b/C.java")


class ChunkerTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings()
        self.settings.batch_token_budget = 100

    def test_packs_under_budget(self):
        files = [make_file(f"f{i}.java", 40) for i in range(5)]  # 200 tokens
        batches = build_batches(files, self.settings)
        self.assertEqual([len(b) for b in batches], [2, 2, 1])
        for batch in batches:
            self.assertLessEqual(sum(f.est_tokens for f in batch),
                                 self.settings.batch_token_budget)

    def test_truncates_oversized_file(self):
        files = [make_file("big.java", 10_000)]
        batches = build_batches(files, self.settings)
        self.assertEqual(len(batches), 1)
        content = batches[0][0].content
        self.assertTrue(content.endswith(TRUNCATION_MARKER))
        self.assertLessEqual(
            len(content),
            int(self.settings.batch_token_budget * self.settings.chars_per_token),
        )

    def test_render_batch_delimits_files(self):
        rendered = render_batch([make_file("a/B.java", 5)])
        self.assertIn('<file path="a/B.java">', rendered)
        self.assertTrue(rendered.endswith("</file>"))


class IngestTests(unittest.TestCase):
    def _entry(self, path):
        return {"path": path, "summary": "s", "role": "r",
                "key_methods": [], "dependencies": [],
                "complexity": {"rating": "low", "notes": ""}, "noteworthy": []}

    def test_drops_hallucinated_and_duplicate_paths(self):
        batch = [make_file("real.java", 5)]
        entries = {}
        _ingest(batch,
                [self._entry("real.java"),
                 self._entry("real.java"),        # duplicate
                 self._entry("ghost.java")],      # never sent
                entries)
        self.assertEqual(list(entries), ["real.java"])


class SplitRetryTests(unittest.TestCase):
    def test_failed_batch_splits_down_to_single_files(self):
        from extractor.llm import ExtractionError

        class FakeExtractor:
            """Fails any request with more than one <file> block; fails
            'poison.java' always."""
            def extract(self, system, user_text, schema):
                if user_text.count("<file path=") > 1:
                    raise ExtractionError("too big")
                if "poison.java" in user_text:
                    raise ExtractionError("bad file")
                path = user_text.split('<file path="')[1].split('"')[0]
                return {"files": [{"path": path}]}

        batch = [make_file("a.java", 5), make_file("poison.java", 5),
                 make_file("c.java", 5)]
        failures = []
        entries = _analyze_batch(FakeExtractor(), batch, failures)

        self.assertEqual([e["path"] for e in entries], ["a.java", "c.java"])
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0]["files"], ["poison.java"])


class DigestTests(unittest.TestCase):
    def test_digest_lines_and_budget_guard(self):
        settings = Settings()
        entry = {"path": "a.java", "role": "entity",
                 "complexity": {"rating": "low", "notes": ""},
                 "summary": "Does things."}
        digest = _digest_for_overview([entry], settings)
        self.assertEqual(
            digest, "- a.java [entity, complexity: low]: Does things.")

        settings.batch_token_budget = 10  # force the safety valve
        big = [dict(entry, path=f"f{i}.java") for i in range(100)]
        truncated = _digest_for_overview(big, settings)
        self.assertIn("[digest truncated to fit budget]", truncated)


class BackendTests(unittest.TestCase):
    def test_extractor_constructs_with_key(self):
        import os
        from extractor.llm import KnowledgeExtractor

        os.environ["NVIDIA_API_KEY"] = "nvapi-dummy-for-offline-test"
        try:
            settings = Settings()
            self.assertEqual(settings.backend, "nvidia")
            self.assertEqual(settings.model, "openai/gpt-oss-120b")
            extractor = KnowledgeExtractor(settings)  # no API call here
            self.assertIsNotNone(extractor._llm)
        finally:
            del os.environ["NVIDIA_API_KEY"]

    def test_extractor_requires_key(self):
        import os
        from extractor.llm import ExtractionError, KnowledgeExtractor

        os.environ.pop("NVIDIA_API_KEY", None)
        with self.assertRaises(ExtractionError):
            KnowledgeExtractor(Settings())

    def test_structured_output_binds_schemas(self):
        """Both schemas must bind to LangChain's native json_schema mode."""
        import os
        from extractor.llm import KnowledgeExtractor

        os.environ["NVIDIA_API_KEY"] = "nvapi-dummy-for-offline-test"
        try:
            extractor = KnowledgeExtractor(Settings())
            for schema in (BATCH_SCHEMA, OVERVIEW_SCHEMA):
                runnable = extractor._llm.with_structured_output(
                    schema, method="json_schema", include_raw=True, strict=True
                )
                self.assertIsNotNone(runnable)
        finally:
            del os.environ["NVIDIA_API_KEY"]


class SchemaTests(unittest.TestCase):
    """Structured-outputs rules: every object closes additionalProperties
    and requires all of its declared properties."""

    def _check(self, node, where="root"):
        if isinstance(node, dict):
            if node.get("type") == "object":
                self.assertIs(node.get("additionalProperties"), False,
                              f"{where}: additionalProperties must be false")
                props = set(node.get("properties", {}))
                self.assertEqual(set(node.get("required", [])), props,
                                 f"{where}: required must list all properties")
            for key, value in node.items():
                self._check(value, f"{where}.{key}")
        elif isinstance(node, list):
            for i, value in enumerate(node):
                self._check(value, f"{where}[{i}]")

    def test_batch_schema_valid(self):
        self._check(BATCH_SCHEMA)

    def test_overview_schema_valid(self):
        self._check(OVERVIEW_SCHEMA)


if __name__ == "__main__":
    unittest.main()
