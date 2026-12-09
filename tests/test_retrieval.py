"""Tests for BM25F, char n-grams, import-graph expansion, disk caching, and 429 retry/fallback."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.documents import Document as LCDocument

from src.config import AppConfig
from src.ingestion import IndexedFile
from src.retrieval import (
    LexicalIndex,
    build_hybrid_index,
    code_tokenize,
    embed_documents_adaptive,
)


class DeterministicFakeEmbeddings:
    """In-memory deterministic 8-dim embedding provider that simulates retries/429s."""

    def __init__(self, fail_with_429: bool = False, succeed_after: int = 0, non_429_error: bool = False) -> None:
        self.calls: list[list[str]] = []
        self.attempts = 0
        self.fail_with_429 = fail_with_429
        self.succeed_after = succeed_after
        self.non_429_error = non_429_error

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * 8
        for i, ch in enumerate(text.encode("utf-8")):
            vec[i % 8] += (ch % 31) / 31.0
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.attempts += 1
        if self.non_429_error:
            raise ValueError("Invalid API key format")
        if self.fail_with_429 or self.attempts <= self.succeed_after:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: retry in 0.01s")
        self.calls.append(list(texts))
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def _sample_files() -> list[IndexedFile]:
    f1 = IndexedFile(
        path="auth/jwt_handler.py",
        content="def verifyJwtToken(token):\n    return token.startswith('Bearer ')\n",
        size=64,
        lines=2,
        sha256="hash_auth_v1",
        language="python",
    )
    f2 = IndexedFile(
        path="db/connection.py",
        content="def connectDatabase(uri):\n    return {'uri': uri}\n",
        size=52,
        lines=2,
        sha256="hash_db_v1",
        language="python",
    )
    return [f1, f2]


def test_code_tokenize_splits_camel_and_snake_case():
    toks = code_tokenize("verifyJwtToken scan_directory")
    assert "verifyjwttoken" in toks
    assert "verify" in toks
    assert "jwt" in toks
    assert "token" in toks
    assert "scan" in toks
    assert "directory" in toks


def test_bm25f_ranks_filename_and_symbol_above_incidental_body_mentions():
    docs = [
        LCDocument(
            page_content="# unrelated\n# payment payment payment note in comments",
            metadata={"source": "docs/notes.md", "symbol": "", "start_line": 1, "end_line": 2},
        ),
        LCDocument(
            page_content="def process(x):\n    return x",
            metadata={"source": "billing/payment_gateway.py", "symbol": "def chargePayment", "start_line": 1, "end_line": 2},
        ),
    ]
    idx = LexicalIndex(docs)
    hits = idx.search("payment", k=2)
    assert hits[0][0] == 1


def test_char_ngram_matches_partial_or_abbreviated_identifiers():
    docs = [
        LCDocument(
            page_content="def authenticateUserSession(req):\n    return True",
            metadata={"source": "auth/session.py", "symbol": "def authenticateUserSession", "start_line": 1, "end_line": 2},
        ),
        LCDocument(
            page_content="def renderHtmlTemplate(ctx):\n    return ''",
            metadata={"source": "ui/render.py", "symbol": "def renderHtmlTemplate", "start_line": 1, "end_line": 2},
        ),
    ]
    idx = LexicalIndex(docs)
    hits = idx.search("authent", k=2)
    assert len(hits) >= 1
    assert hits[0][0] == 0


def test_empty_docs_and_empty_query_edge_cases(tmp_path: Path):
    idx = LexicalIndex([])
    assert idx.search("anything") == []

    report = build_hybrid_index([], repo_key="local:empty", embedding_mode="lexical_only", use_cache=False)
    assert report.total_chunks == 0
    res = report.retriever.search("   ")
    assert res.documents == []


def test_import_graph_boost_surfaces_imported_module():
    f_entry = IndexedFile(
        path="app.py",
        content="from core.secret_vault import unlockVault\n\ndef startEntry():\n    return unlockVault()\n",
        size=85,
        lines=4,
        sha256="h1",
        language="python",
    )
    f_vault = IndexedFile(
        path="core/secret_vault.py",
        content="def unlockVault():\n    return 'unlocked'\n",
        size=42,
        lines=2,
        sha256="h2",
        language="python",
    )
    f_noise = IndexedFile(
        path="utils/misc.py",
        content="def helper():\n    return 0\n",
        size=28,
        lines=2,
        sha256="h3",
        language="python",
    )
    report = build_hybrid_index([f_entry, f_vault, f_noise], repo_key="local:graph", embedding_mode="lexical_only", use_cache=False)
    res = report.retriever.search("startEntry", final_k=3)
    sources = [d.metadata["source"] for d in res.documents]
    assert "app.py" in sources
    assert "core/secret_vault.py" in sources


def test_incremental_disk_cache_and_corrupted_cache_recovery(tmp_path: Path):
    cfg = AppConfig(cache_dir=str(tmp_path / "cache"), embed_inter_batch_delay_s=0.0)
    files = _sample_files()

    provider1 = DeterministicFakeEmbeddings()
    rep1 = build_hybrid_index(
        files=files,
        repo_key="local:demo",
        embedding_mode="auto",
        use_cache=True,
        config=cfg,
        embedding_provider_override=provider1,
    )
    assert rep1.cache_status == "fresh"
    assert rep1.chunks_embedded == 2
    assert len(provider1.calls) == 1

    # Cache hit
    provider2 = DeterministicFakeEmbeddings()
    rep2 = build_hybrid_index(
        files=files,
        repo_key="local:demo",
        embedding_mode="auto",
        use_cache=True,
        config=cfg,
        embedding_provider_override=provider2,
    )
    assert rep2.cache_status == "cache_hit"
    assert rep2.chunks_reused == 2
    assert rep2.chunks_embedded == 0
    assert len(provider2.calls) == 0

    # Incremental update (1 changed file)
    modified_files = [
        IndexedFile(
            path="auth/jwt_handler.py",
            content="def verifyJwtToken(token):\n    return bool(token)\n",
            size=50,
            lines=2,
            sha256="hash_auth_v2",
            language="python",
        ),
        files[1],
    ]
    provider3 = DeterministicFakeEmbeddings()
    rep3 = build_hybrid_index(
        files=modified_files,
        repo_key="local:demo",
        embedding_mode="auto",
        use_cache=True,
        config=cfg,
        embedding_provider_override=provider3,
    )
    assert rep3.cache_status == "incremental"
    assert rep3.chunks_reused == 1
    assert rep3.chunks_embedded == 1

    # Corrupt cache files -> recovers cleanly via fresh embed
    for manifest in Path(cfg.cache_dir).rglob("manifest.json"):
        manifest.write_text("{CORRUPT JSON", encoding="utf-8")
    provider4 = DeterministicFakeEmbeddings()
    rep4 = build_hybrid_index(
        files=modified_files,
        repo_key="local:demo",
        embedding_mode="auto",
        use_cache=True,
        config=cfg,
        embedding_provider_override=provider4,
    )
    assert rep4.cache_status == "fresh"
    assert rep4.chunks_embedded == 2


def test_embed_documents_adaptive_retries_429_then_succeeds_and_fails_fast_on_non_429():
    import src.retrieval as ret_mod

    orig_sleep = ret_mod.time.sleep
    ret_mod.time.sleep = lambda _s: None
    try:
        flaky = DeterministicFakeEmbeddings(succeed_after=2)
        vecs = embed_documents_adaptive(["chunk1", "chunk2"], provider=flaky, max_retries=4, inter_batch_delay_s=0.0)
        assert len(vecs) == 2
        assert flaky.attempts == 3

        # Token-aware char cap splits 3 chunks of 100 chars into 2 batches when max_batch_chars=220
        batched = DeterministicFakeEmbeddings()
        vecs_b = embed_documents_adaptive(
            ["a" * 100, "b" * 100, "c" * 100],
            provider=batched,
            batch_size=10,
            max_batch_chars=220,
            inter_batch_delay_s=0.0,
        )
        assert len(vecs_b) == 3
        assert len(batched.calls) == 2

        bad_key = DeterministicFakeEmbeddings(non_429_error=True)
        with pytest.raises(ValueError, match="Invalid API key"):
            embed_documents_adaptive(["chunk1"], provider=bad_key, max_retries=4, inter_batch_delay_s=0.0)
        assert bad_key.attempts == 1
    finally:
        ret_mod.time.sleep = orig_sleep


def test_embed_documents_adaptive_fails_fast_on_daily_quota_and_retry_budget():
    import src.retrieval as ret_mod

    orig_sleep = ret_mod.time.sleep
    ret_mod.time.sleep = lambda _s: None
    try:
        class DailyZeroQuota:
            def __init__(self):
                self.calls = 0

            def embed_documents(self, _texts):
                self.calls += 1
                raise RuntimeError("429 RESOURCE_EXHAUSTED: EmbedContentRequestsPerDay limit: 0")

        dq = DailyZeroQuota()
        with pytest.raises(RuntimeError, match="PerDay"):
            embed_documents_adaptive(["c1"], provider=dq, max_retries=5, inter_batch_delay_s=0.0)
        assert dq.calls == 1
    finally:
        ret_mod.time.sleep = orig_sleep


def test_hybrid_search_and_429_fallback(tmp_path: Path):
    cfg = AppConfig(
        cache_dir=str(tmp_path / "cache"),
        embed_inter_batch_delay_s=0.0,
        embed_max_retries=2,
    )
    files = _sample_files()

    failing_provider = DeterministicFakeEmbeddings(fail_with_429=True)
    import src.retrieval as ret_mod

    orig_sleep = ret_mod.time.sleep
    ret_mod.time.sleep = lambda _s: None
    try:
        report = build_hybrid_index(
            files=files,
            repo_key="local:demo",
            embedding_mode="auto",
            use_cache=False,
            config=cfg,
            embedding_provider_override=failing_provider,
        )
    finally:
        ret_mod.time.sleep = orig_sleep

    assert report.retriever_mode == "lexical_only"
    assert report.cache_status == "lexical_fallback"
    assert report.warning is not None

    res = report.retriever.search("how is JWT token verified?")
    assert len(res.documents) >= 1
    assert res.documents[0].metadata["source"] == "auth/jwt_handler.py"
