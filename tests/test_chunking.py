"""Tests for AST-aware Python chunking, edge cases, and line-range metadata accuracy."""

from __future__ import annotations

from src.chunking import chunk_file
from src.ingestion import IndexedFile


def _make_file(path: str, content: str, language: str) -> IndexedFile:
    return IndexedFile(
        path=path,
        content=content,
        size=len(content.encode("utf-8")),
        lines=len(content.splitlines()),
        sha256="deadbeef",
        language=language,
    )


def test_python_ast_chunking_preserves_exact_line_numbers():
    lines = [
        "import os",
        "",
        "def alpha():",
        "    # comment",
        "    return 1",
        "",
        "class Worker:",
        "    def run(self):",
        "        val = 42",
        "        return val",
    ]
    filler = [f"def helper_{i}():\n    return {i}" for i in range(15)]
    full_src = "\n".join(lines + [""] + filler)
    f = _make_file("pkg/mod.py", full_src, "python")

    docs = chunk_file(f, chunk_size=220, chunk_overlap=20)
    assert len(docs) >= 2
    for doc in docs:
        s = doc.metadata["start_line"]
        e = doc.metadata["end_line"]
        assert 1 <= s <= e <= f.lines
        first_body_line = doc.page_content.splitlines()[1]
        assert first_body_line == full_src.splitlines()[s - 1]


def test_non_python_chunking_tracks_line_offsets_even_with_repeated_blocks():
    repeated = "function ping() {\n  return 'pong';\n}\n"
    full_src = repeated * 12
    f = _make_file("web/app.js", full_src, "javascript")

    docs = chunk_file(f, chunk_size=140, chunk_overlap=20)
    assert len(docs) >= 2
    starts = [d.metadata["start_line"] for d in docs]
    assert starts == sorted(starts)
    assert starts[-1] > starts[0]


def test_empty_and_syntax_error_python_file_handled_gracefully():
    empty_f = _make_file("empty.py", "   \n\n  ", "python")
    assert chunk_file(empty_f) == []

    broken_py = _make_file("broken.py", "def bad(:\n    x = 1\n    y = 2\n", "python")
    docs = chunk_file(broken_py, chunk_size=200)
    assert len(docs) == 1
    assert docs[0].metadata["start_line"] == 1
    assert docs[0].metadata["end_line"] == 3


def test_oversized_single_python_function_splits_with_exact_lines():
    body = "\n".join([f"    step_{i} = {i} * 2" for i in range(40)])
    full_src = f"def giant_pipeline():\n{body}\n    return step_39\n"
    f = _make_file("huge.py", full_src, "python")

    docs = chunk_file(f, chunk_size=250)
    assert len(docs) >= 3
    assert docs[0].metadata["start_line"] == 1
    assert docs[-1].metadata["end_line"] == f.lines
