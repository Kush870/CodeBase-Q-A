"""Code-aware AST and language-specific chunking with exact line-range metadata."""

from __future__ import annotations

import ast
import bisect
from typing import Optional

from langchain_core.documents import Document as LCDocument
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from src.config import DEFAULT_CONFIG
from src.ingestion import IndexedFile


_LANG_TO_SPLITTER: dict[str, Language] = {
    "python": Language.PYTHON,
    "javascript": Language.JS,
    "typescript": Language.TS,
    "java": Language.JAVA,
    "cpp": Language.CPP,
    "c": Language.C,
    "csharp": Language.CSHARP,
    "go": Language.GO,
    "rust": Language.RUST,
    "html": Language.HTML,
    "markdown": Language.MARKDOWN,
    "ruby": Language.RUBY,
    "php": Language.PHP,
    "swift": Language.SWIFT,
    "kotlin": Language.KOTLIN,
}


def _line_start_offsets(text: str) -> list[int]:
    """Return 0-based character offsets for the start of each 1-based line."""
    offsets = [0]
    for idx, ch in enumerate(text):
        if ch == "\n":
            offsets.append(idx + 1)
    return offsets


def _char_span_to_lines(offsets: list[int], start_idx: int, length: int) -> tuple[int, int]:
    """Convert a character span [start_idx, start_idx + length) to 1-based inclusive line numbers."""
    if start_idx < 0:
        return 1, max(1, len(offsets))
    start_line = bisect.bisect_right(offsets, start_idx)
    end_char = max(start_idx, start_idx + max(length, 1) - 1)
    end_line = bisect.bisect_right(offsets, end_char)
    return max(1, start_line), max(start_line, end_line)


def _split_line_slice(
    lines: list[str],
    start_line: int,
    end_line: int,
    chunk_size: int,
    overlap_lines: int = 3,
) -> list[tuple[int, int, str]]:
    """Split a contiguous line range [start_line, end_line] (1-based) to fit chunk_size."""
    results: list[tuple[int, int, str]] = []
    cur = start_line
    while cur <= end_line:
        buf: list[str] = []
        char_count = 0
        pos = cur
        while pos <= end_line:
            line_text = lines[pos - 1]
            added = len(line_text) + 1
            if buf and char_count + added > chunk_size:
                break
            buf.append(line_text)
            char_count += added
            pos += 1
        seg_end = pos - 1
        results.append((cur, seg_end, "\n".join(buf)))
        if seg_end >= end_line:
            break
        cur = max(cur + 1, seg_end - overlap_lines + 1)
    return results


def _chunk_python_ast(
    file: IndexedFile,
    chunk_size: int,
) -> Optional[list[LCDocument]]:
    """Split a Python file along AST top-level boundaries while preserving exact line ranges."""
    try:
        tree = ast.parse(file.content)
    except SyntaxError:
        return None

    lines = file.content.splitlines()
    if not lines:
        return []

    spans: list[tuple[int, int, str]] = []
    cursor = 1

    top_nodes = [
        node
        for node in tree.body
        if hasattr(node, "lineno") and hasattr(node, "end_lineno") and node.end_lineno is not None
    ]

    for node in top_nodes:
        n_start = node.lineno
        n_end = node.end_lineno or n_start
        if hasattr(node, "decorator_list") and node.decorator_list:
            n_start = min(n_start, *(d.lineno for d in node.decorator_list))

        if n_start > cursor:
            gap_text = "\n".join(lines[cursor - 1 : n_start - 1]).strip()
            if gap_text:
                spans.append((cursor, n_start - 1, ""))

        sym_label = ""
        if isinstance(node, ast.ClassDef):
            sym_label = f"class {node.name}"
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sym_label = f"def {node.name}"
        spans.append((n_start, n_end, sym_label))
        cursor = max(cursor, n_end + 1)

    if cursor <= len(lines):
        tail_text = "\n".join(lines[cursor - 1 :]).strip()
        if tail_text:
            spans.append((cursor, len(lines), ""))

    if not spans:
        spans = [(1, len(lines), "")]

    # Merge tiny adjacent non-oversized spans (e.g., imports/constants) while respecting chunk_size
    merged: list[tuple[int, int, list[str]]] = []
    for s_start, s_end, sym in spans:
        seg_text = "\n".join(lines[s_start - 1 : s_end])
        if not seg_text.strip():
            continue
        if (
            merged
            and (len("\n".join(lines[merged[-1][0] - 1 : s_end])) <= chunk_size)
            and (len(seg_text) < chunk_size * 0.45 or not sym)
        ):
            prev_start, _, prev_syms = merged[-1]
            if sym:
                prev_syms.append(sym)
            merged[-1] = (prev_start, s_end, prev_syms)
        else:
            merged.append((s_start, s_end, [sym] if sym else []))

    docs: list[LCDocument] = []
    for m_start, m_end, syms in merged:
        raw_slice = "\n".join(lines[m_start - 1 : m_end])
        symbol_str = ", ".join(syms)
        if len(raw_slice) <= chunk_size:
            sub_chunks = [(m_start, m_end, raw_slice)]
        else:
            sub_chunks = _split_line_slice(lines, m_start, m_end, chunk_size=chunk_size)

        for c_start, c_end, c_text in sub_chunks:
            if not c_text.strip():
                continue
            header = f"# File: {file.path} | Lines: {c_start}-{c_end}"
            if symbol_str:
                header += f" | Symbols: {symbol_str}"
            docs.append(
                LCDocument(
                    page_content=f"{header}\n{c_text}",
                    metadata={
                        "source": file.path,
                        "start_line": c_start,
                        "end_line": c_end,
                        "language": file.language,
                        "symbol": symbol_str,
                        "file_sha256": file.sha256,
                    },
                )
            )
    return docs


def chunk_file(
    file: IndexedFile,
    chunk_size: int = DEFAULT_CONFIG.chunk_size,
    chunk_overlap: int = DEFAULT_CONFIG.chunk_overlap,
) -> list[LCDocument]:
    """Split a single IndexedFile into line-annotated LangChain Documents."""
    if not file.content.strip():
        return []

    if file.language == "python":
        ast_docs = _chunk_python_ast(file, chunk_size=chunk_size)
        if ast_docs is not None:
            return ast_docs

    splitter_lang = _LANG_TO_SPLITTER.get(file.language)
    if splitter_lang is not None:
        splitter = RecursiveCharacterTextSplitter.from_language(
            language=splitter_lang,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
        )
    else:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
        )

    base_doc = LCDocument(
        page_content=file.content,
        metadata={"source": file.path, "language": file.language, "file_sha256": file.sha256},
    )
    split_docs = splitter.split_documents([base_doc])
    offsets = _line_start_offsets(file.content)

    annotated: list[LCDocument] = []
    for doc in split_docs:
        start_idx = int(doc.metadata.get("start_index", -1))
        start_line, end_line = _char_span_to_lines(offsets, start_idx, len(doc.page_content))
        header = f"// File: {file.path} | Lines: {start_line}-{end_line}"
        annotated.append(
            LCDocument(
                page_content=f"{header}\n{doc.page_content}",
                metadata={
                    "source": file.path,
                    "start_line": start_line,
                    "end_line": end_line,
                    "language": file.language,
                    "symbol": "",
                    "file_sha256": file.sha256,
                },
            )
        )
    return annotated


def chunk_files(
    files: list[IndexedFile],
    chunk_size: int = DEFAULT_CONFIG.chunk_size,
    chunk_overlap: int = DEFAULT_CONFIG.chunk_overlap,
) -> list[LCDocument]:
    """Chunk all indexed files into line-annotated Documents."""
    all_docs: list[LCDocument] = []
    for f in files:
        all_docs.extend(chunk_file(f, chunk_size=chunk_size, chunk_overlap=chunk_overlap))
    return all_docs
