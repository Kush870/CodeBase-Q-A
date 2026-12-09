"""Tests for query contextualization, citations, multi-provider cascade, 429 failover, and response caching."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain_core.documents import Document as LCDocument

from src.ingestion import IndexedFile
from src.llm import (
    ProviderCandidate,
    ResponseCache,
    build_provider_cascade,
    build_qa_prompt,
    contextualize_query,
    extract_validated_citations,
    generate_readme_section,
    stream_cascade_answer,
    stream_llm_with_retry,
)
from src.retrieval import RetrievalResult


def test_contextualize_query_expands_followup_only_when_needed():
    history = [{"role": "user", "content": "Where is FAISS indexing implemented?"}]
    expanded = contextualize_query("How does it handle errors?", history)
    assert "FAISS indexing" in expanded
    assert "How does it handle errors?" in expanded

    standalone = "List all configuration constants in src/config.py and their defaults"
    assert contextualize_query(standalone, history) == standalone


def test_extract_validated_citations_filters_hallucinated_paths():
    docs = [
        LCDocument(
            page_content="code",
            metadata={"source": "src/retrieval.py", "start_line": 40, "end_line": 85},
        )
    ]
    valid_paths = {"src/retrieval.py", "app.py"}
    response = (
        "Indexing happens in `src/retrieval.py:L45-L60` and UI in `app.py:L100-L120`, "
        "not in `fake/nonexistent.py:L1-L10`."
    )
    refs = extract_validated_citations(response, docs, valid_paths)
    labels = [r.label for r in refs]
    assert "src/retrieval.py:L45-L60" in labels
    assert "app.py:L100-L120" in labels
    assert all("fake/nonexistent.py" not in lbl for lbl in labels)


def test_build_qa_prompt_includes_line_numbers_and_history():
    files = [
        IndexedFile(
            path="app.py",
            content="def main():\n    pass\n",
            size=20,
            lines=2,
            sha256="abc",
            language="python",
        )
    ]
    docs = [
        LCDocument(
            page_content="# File: app.py | Lines: 1-2\ndef main():\n    pass",
            metadata={"source": "app.py", "start_line": 1, "end_line": 2},
        )
    ]
    history = [
        {"role": "user", "content": "What is the entry file?"},
        {"role": "assistant", "content": "It is app.py."},
    ]
    prompt = build_qa_prompt("How does main work?", docs, files, history)
    assert "Lines 1-2" in prompt
    assert "What is the entry file?" in prompt
    assert "Lstart-Lend" in prompt


def test_build_provider_cascade_respects_preference():
    keys = {"gemini": "g1", "groq": "q1", "openrouter": "o1"}
    auto_cands = build_provider_cascade(keys, preferred_provider="auto")
    assert [(c.provider, c.model) for c in auto_cands] == [
        ("gemini", "gemini-2.5-flash"),
        ("gemini", "gemini-2.5-flash-lite"),
        ("groq", "llama-3.3-70b-versatile"),
        ("openrouter", "meta-llama/llama-3.3-70b-instruct:free"),
    ]

    groq_first = build_provider_cascade(keys, preferred_provider="groq")
    assert groq_first[0].provider == "groq"
    assert groq_first[1].provider == "gemini"


def test_stream_cascade_fails_over_on_429_to_groq_and_extractive_fallback():
    sample_ret = RetrievalResult(
        documents=[
            LCDocument(
                page_content="# File: app.py | Lines: 1-2\ndef run():\n    return 1",
                metadata={"source": "app.py", "start_line": 1, "end_line": 2, "language": "python", "symbol": "def run"},
            )
        ],
        latency_ms=1.2,
        mode="lexical_only",
        dense_hits=0,
        lexical_hits=1,
    )
    candidates = build_provider_cascade({"gemini": "g", "groq": "q"})

    class QuotaExhaustedGemini:
        def stream(self, _prompt):
            raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")

    def groq_ok(cand: ProviderCandidate, _prompt: str):
        assert cand.provider == "groq"
        yield "Answered by "
        yield "Groq!"

    gen, meta = stream_cascade_answer(
        prompt="test",
        candidates=candidates,
        retrieval_result=sample_ret,
        user_query="where is run?",
        gemini_factory=lambda _c: QuotaExhaustedGemini(),
        openai_streamer=groq_ok,
    )
    text = "".join(gen)
    assert text == "Answered by Groq!"
    assert meta["provider"] == "groq:llama-3.3-70b-versatile"

    # Now exhaust Groq too -> should gracefully emit extractive code fallback
    def groq_429(_cand, _prompt):
        raise RuntimeError("rate_limit_exceeded: Too many requests")
        yield ""  # pragma: no cover

    gen2, meta2 = stream_cascade_answer(
        prompt="test",
        candidates=candidates,
        retrieval_result=sample_ret,
        user_query="where is run?",
        gemini_factory=lambda _c: QuotaExhaustedGemini(),
        openai_streamer=groq_429,
    )
    fallback_text = "".join(gen2)
    assert meta2["provider"] == "extractive-fallback"
    assert "Extractive Search Fallback" in fallback_text
    assert "app.py:L1-L2" in fallback_text


def test_stream_llm_with_retry_handles_prestream_vs_midstream_errors():
    import src.llm as llm_mod

    orig_sleep = llm_mod.time.sleep
    llm_mod.time.sleep = lambda _s: None
    try:
        class PreStreamFlaky:
            def __init__(self):
                self.calls = 0

            def stream(self, _prompt):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("429 RESOURCE_EXHAUSTED: retry in 0.1s")
                yield SimpleNamespace(content="ok!")

        flaky = PreStreamFlaky()
        assert "".join(stream_llm_with_retry(flaky, "hi", max_retries=2)) == "ok!"
        assert flaky.calls == 2

        class MidStreamBreak:
            def stream(self, _prompt):
                yield SimpleNamespace(content="partial")
                raise RuntimeError("429 mid-stream drop")

        with pytest.raises(RuntimeError, match="mid-stream"):
            list(stream_llm_with_retry(MidStreamBreak(), "hi", max_retries=3))
    finally:
        llm_mod.time.sleep = orig_sleep


def test_response_cache_lru_and_readme_cache_hit():
    cache = ResponseCache(max_entries=2)
    cache.put("k1", "v1", "p1")
    cache.put("k2", "v2", "p2")
    assert cache.get("k1") == ("v1", "p1")
    cache.put("k3", "v3", "p3")  # Evicts k2 (least recently used)
    assert cache.get("k2") is None
    assert cache.get("k1") == ("v1", "p1")

    files = [
        IndexedFile(
            path="requirements.txt",
            content="streamlit>=1.35.0\n",
            size=18,
            lines=1,
            sha256="req1",
            language="text",
        )
    ]

    class CountingLLM:
        def __init__(self):
            self.calls = 0

        def invoke(self, _prompt):
            self.calls += 1
            return SimpleNamespace(content="# Setup\nRun `pip install -r requirements.txt`")

    counting = CountingLLM()
    rc = ResponseCache()
    d1, lbl1 = generate_readme_section(
        llm=counting,
        section="Installation & Setup",
        instructions="",
        files=files,
        retriever=None,
        cache=rc,
        repo_fingerprint="fp123",
    )
    d2, lbl2 = generate_readme_section(
        llm=counting,
        section="Installation & Setup",
        instructions="",
        files=files,
        retriever=None,
        cache=rc,
        repo_fingerprint="fp123",
    )
    assert d1 == d2
    assert counting.calls == 1
    assert "cache-hit" in lbl2
