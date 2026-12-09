"""Cached incremental indexing, native FAISS/NumPy dense search, BM25F+Char-Ngram lexical search, and RRF fusion."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Optional, Protocol

import numpy as np
from langchain_core.documents import Document as LCDocument
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.chunking import chunk_file
from src.config import AppConfig, DEFAULT_CONFIG
from src.ingestion import IndexedFile, build_import_graph


class EmbeddingProvider(Protocol):
    """Minimal protocol satisfied by Gemini or local embedding providers."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class LocalSentenceTransformerProvider:
    """Optional offline dense embedding provider using sentence-transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        vector = self._model.encode([text], convert_to_numpy=True, show_progress_bar=False)[0]
        return vector.tolist()


def is_local_dense_available() -> bool:
    """Return True if sentence-transformers is importable in the current environment."""
    try:
        import importlib.util

        return importlib.util.find_spec("sentence_transformers") is not None
    except Exception:
        return False


def is_rate_limit_error(err: Exception) -> bool:
    """Return True if an exception indicates API rate limiting or quota exhaustion."""
    msg = str(err).lower()
    return any(
        marker in msg
        for marker in (
            "429",
            "resource_exhausted",
            "rate limit",
            "rate_limit",
            "too many requests",
            "quota",
            "tokens per minute",
            "requests per minute",
        )
    )


_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{2,}")


def code_tokenize(text: str) -> list[str]:
    """Tokenize source code into lowercase full identifiers and camel/snake sub-tokens."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text or ""):
        lower = raw.lower()
        tokens.append(lower)
        for snake_part in raw.split("_"):
            if not snake_part:
                continue
            camel_parts = _CAMEL_SPLIT_RE.sub(" ", snake_part).split()
            if len(camel_parts) > 1 or "_" in raw:
                for cp in camel_parts:
                    cp_l = cp.lower()
                    if len(cp_l) >= 2 and cp_l != lower:
                        tokens.append(cp_l)
    return tokens


class LexicalIndex:
    """Field-weighted BM25F (path + symbol + body) blended with word and char n-gram TF-IDF."""

    _FIELD_WEIGHTS = {"path": 3.0, "symbol": 2.5, "body": 1.0}
    _FIELD_B = {"path": 0.4, "symbol": 0.4, "body": 0.75}

    def __init__(self, docs: list[LCDocument], k1: float = 1.5) -> None:
        self.docs = docs
        self.k1 = k1
        n_docs = len(docs)

        self._field_tfs: dict[str, list[Counter[str]]] = {"path": [], "symbol": [], "body": []}
        self._field_lens: dict[str, np.ndarray] = {}
        self._field_avg_dl: dict[str, float] = {}
        self._df: Counter[str] = Counter()

        word_corpus: list[str] = []
        raw_corpus: list[str] = []

        for doc in docs:
            path_str = str(doc.metadata.get("source", ""))
            sym_str = str(doc.metadata.get("symbol", ""))
            body_str = doc.page_content or ""

            p_toks = code_tokenize(path_str)
            s_toks = code_tokenize(sym_str)
            b_toks = code_tokenize(body_str)

            self._field_tfs["path"].append(Counter(p_toks))
            self._field_tfs["symbol"].append(Counter(s_toks))
            self._field_tfs["body"].append(Counter(b_toks))

            combined_unique = set(p_toks) | set(s_toks) | set(b_toks)
            for term in combined_unique:
                self._df[term] += 1

            word_corpus.append(" ".join((p_toks * 3) + (s_toks * 2) + b_toks))
            raw_corpus.append(f"{(path_str + ' ') * 3}{(sym_str + ' ') * 2}{body_str}".lower())

        for field in ("path", "symbol", "body"):
            lens = np.array([sum(tf.values()) for tf in self._field_tfs[field]], dtype=np.float32)
            self._field_lens[field] = lens
            nonzero = lens[lens > 0]
            self._field_avg_dl[field] = float(nonzero.mean()) if len(nonzero) else 1.0

        self._word_vectorizer: Optional[TfidfVectorizer] = None
        self._word_matrix = None
        self._char_vectorizer: Optional[TfidfVectorizer] = None
        self._char_matrix = None

        if n_docs > 0 and any(word_corpus):
            try:
                self._word_vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
                self._word_matrix = self._word_vectorizer.fit_transform(word_corpus)
            except ValueError:
                self._word_vectorizer = None
                self._word_matrix = None

            try:
                self._char_vectorizer = TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=1,
                    sublinear_tf=True,
                )
                self._char_matrix = self._char_vectorizer.fit_transform(raw_corpus)
            except ValueError:
                self._char_vectorizer = None
                self._char_matrix = None

    def search(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        """Return [(doc_idx, score)] sorted descending by BM25F + word/char TF-IDF score."""
        if not self.docs or not query or not query.strip():
            return []

        n_docs = len(self.docs)
        q_tokens = code_tokenize(query)

        bm25f_scores = np.zeros(n_docs, dtype=np.float64)
        for term in set(q_tokens):
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            # Pseudo-frequency weighted across path, symbol, and body fields
            pseudo_tf = np.zeros(n_docs, dtype=np.float64)
            for field, weight in self._FIELD_WEIGHTS.items():
                b_f = self._FIELD_B[field]
                avg_dl = max(self._field_avg_dl[field], 1.0)
                lens = self._field_lens[field]
                tf_list = self._field_tfs[field]
                for idx, tf_map in enumerate(tf_list):
                    tf_val = tf_map.get(term, 0)
                    if tf_val > 0:
                        norm_factor = 1.0 - b_f + b_f * (float(lens[idx]) / avg_dl)
                        pseudo_tf[idx] += weight * (tf_val / max(norm_factor, 0.25))

            mask = pseudo_tf > 0
            bm25f_scores[mask] += idf * (
                (pseudo_tf[mask] * (self.k1 + 1.0)) / (pseudo_tf[mask] + self.k1)
            )

        word_scores = np.zeros(n_docs, dtype=np.float64)
        if self._word_vectorizer is not None and self._word_matrix is not None and q_tokens:
            q_vec = self._word_vectorizer.transform([" ".join(q_tokens)])
            word_scores = cosine_similarity(q_vec, self._word_matrix).ravel()

        char_scores = np.zeros(n_docs, dtype=np.float64)
        if self._char_vectorizer is not None and self._char_matrix is not None:
            q_char = self._char_vectorizer.transform([query.lower()])
            char_scores = cosine_similarity(q_char, self._char_matrix).ravel()

        max_bm25f = float(bm25f_scores.max())
        norm_bm25f = bm25f_scores / max_bm25f if max_bm25f > 0 else bm25f_scores

        combined = 0.65 * norm_bm25f + 0.20 * word_scores + 0.15 * char_scores
        top_indices = np.argsort(combined)[::-1][:k]
        return [(int(idx), float(combined[idx])) for idx in top_indices if combined[idx] > 0]


class DenseVectorIndex:
    """Exact NumPy / FAISS IndexFlatIP cosine-similarity index."""

    def __init__(self, docs: list[LCDocument], vectors: np.ndarray, provider: EmbeddingProvider) -> None:
        self.docs = docs
        self.provider = provider
        if vectors.ndim != 2 or vectors.shape[0] != len(docs):
            raise ValueError("Vectors shape does not match document count.")
        mat = np.ascontiguousarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._norm_mat = mat / norms
        self._faiss_index = None

        if len(docs) >= 2000:
            try:
                import faiss

                self._faiss_index = faiss.IndexFlatIP(self._norm_mat.shape[1])
                self._faiss_index.add(self._norm_mat)
            except Exception:
                self._faiss_index = None

    def search(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        if not self.docs:
            return []
        q_vec = np.asarray(self.provider.embed_query(query), dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0:
            q_vec = q_vec / q_norm
        top_k = min(k, len(self.docs))

        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q_vec.reshape(1, -1), top_k)
            return [
                (int(idx), float(score))
                for idx, score in zip(indices[0], scores[0])
                if idx >= 0
            ]

        sims = self._norm_mat @ q_vec
        top_indices = np.argsort(sims)[::-1][:top_k]
        return [(int(idx), float(sims[idx])) for idx in top_indices]


@dataclass
class IndexBuildReport:
    """Telemetry and status summary emitted after indexing a codebase."""

    retriever: "HybridRetriever"
    retriever_mode: str  # "hybrid_gemini", "hybrid_local_dense", "lexical_only"
    total_chunks: int
    chunks_reused: int
    chunks_embedded: int
    cache_status: str  # "cache_hit", "incremental", "fresh", "bypassed", "lexical_fallback", "lexical_only"
    build_ms: float
    warning: Optional[str] = None


@dataclass
class RetrievalResult:
    """Structured output returned by HybridRetriever.search."""

    documents: list[LCDocument]
    latency_ms: float
    mode: str
    dense_hits: int
    lexical_hits: int


def _doc_to_dict(doc: LCDocument) -> dict:
    return {"page_content": doc.page_content, "metadata": dict(doc.metadata)}


def _dict_to_doc(item: dict) -> LCDocument:
    return LCDocument(page_content=item["page_content"], metadata=dict(item.get("metadata", {})))


def _repo_cache_path(cache_root: str, repo_key: str, provider_tag: str) -> str:
    safe_key = hashlib.sha256(f"{repo_key}::{provider_tag}".encode("utf-8")).hexdigest()[:20]
    return os.path.join(cache_root, safe_key)


def clear_all_caches(cache_root: str = DEFAULT_CONFIG.cache_dir) -> None:
    """Delete persisted embedding caches from disk."""
    if os.path.isdir(cache_root):
        shutil.rmtree(cache_root, ignore_errors=True)


def _load_cached_file_entries(
    cache_dir: str,
) -> tuple[dict[str, dict], Optional[np.ndarray]]:
    """Load cached per-file chunk records and embedding matrix if valid."""
    manifest_path = os.path.join(cache_dir, "manifest.json")
    vectors_path = os.path.join(cache_dir, "vectors.npy")
    if not os.path.isfile(manifest_path) or not os.path.isfile(vectors_path):
        return {}, None
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        vectors = np.load(vectors_path)
        if not isinstance(manifest, dict) or vectors.ndim != 2:
            return {}, None
        return manifest, vectors
    except Exception:
        return {}, None


def _save_cached_file_entries(
    cache_dir: str,
    file_entries: dict[str, dict],
    vectors: np.ndarray,
) -> None:
    os.makedirs(cache_dir, exist_ok=True)
    manifest_path = os.path.join(cache_dir, "manifest.json")
    vectors_path = os.path.join(cache_dir, "vectors.npy")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(file_entries, f)
    np.save(vectors_path, vectors.astype(np.float32))


def _build_token_aware_batches(
    texts: list[str],
    max_items: int,
    max_chars: int,
) -> list[list[str]]:
    """Group texts into batches bounded by both item count and character/token budget."""
    batches: list[list[str]] = []
    cur: list[str] = []
    cur_chars = 0
    for txt in texts:
        txt_len = len(txt)
        if cur and (len(cur) >= max_items or cur_chars + txt_len > max_chars):
            batches.append(cur)
            cur = []
            cur_chars = 0
        cur.append(txt)
        cur_chars += txt_len
    if cur:
        batches.append(cur)
    return batches


def _is_daily_or_zero_quota(err: Exception) -> bool:
    msg = str(err).lower()
    return "perday" in msg or "limit: 0" in msg or "'quotavalue': '0'" in msg


def _format_concise_embed_warning(err: Exception) -> str:
    msg = str(err)
    if is_rate_limit_error(err):
        if "embed_content_free_tier_tokens" in msg or "tokensperminute" in msg.lower():
            return "Gemini embedding free-tier token/min limit (30k TPM) reached; using instant BM25F + char n-gram search."
        return "Gemini embedding quota/rate limit reached (429); using instant BM25F + char n-gram search."
    short = msg.splitlines()[0][:140]
    return f"Dense embedding unavailable ({short}); using BM25F + char n-gram search."


def embed_documents_adaptive(
    texts: list[str],
    provider: EmbeddingProvider,
    batch_size: int = DEFAULT_CONFIG.embed_batch_size,
    max_batch_chars: int = DEFAULT_CONFIG.embed_batch_chars,
    inter_batch_delay_s: float = DEFAULT_CONFIG.embed_inter_batch_delay_s,
    max_retries: int = DEFAULT_CONFIG.embed_max_retries,
    max_total_wait_s: float = DEFAULT_CONFIG.embed_max_total_wait_s,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> list[list[float]]:
    """Embed texts in token-bounded batches with fast, bounded backoff on 429 errors."""
    if not texts:
        return []

    batches = _build_token_aware_batches(texts, max_items=batch_size, max_chars=max_batch_chars)
    all_vectors: list[list[float]] = []
    total = len(texts)
    done_count = 0
    total_waited = 0.0

    for b_idx, batch in enumerate(batches):
        for attempt in range(max_retries):
            try:
                vecs = provider.embed_documents(batch)
                all_vectors.extend(vecs)
                break
            except Exception as err:
                if not is_rate_limit_error(err) or _is_daily_or_zero_quota(err) or attempt >= max_retries - 1:
                    raise
                wait_time = min(15.0, float((2**attempt) * 5))
                delay_match = re.search(r"retry in (\d+\.?\d*)s", str(err), re.IGNORECASE)
                if delay_match:
                    wait_time = min(20.0, max(wait_time, float(delay_match.group(1)) + 1.0))
                if total_waited + wait_time > max_total_wait_s:
                    raise
                total_waited += wait_time
                if progress_cb:
                    progress_cb(
                        min(0.99, done_count / max(total, 1)),
                        f"Rate limited — waiting {wait_time:.0f}s (retry {attempt + 1}/{max_retries})...",
                    )
                time.sleep(wait_time)

        done_count += len(batch)
        if progress_cb:
            progress_cb(min(1.0, done_count / total), f"Embedded {done_count}/{total} chunks...")
        if b_idx < len(batches) - 1 and inter_batch_delay_s > 0:
            time.sleep(inter_batch_delay_s)

    return all_vectors


class HybridRetriever:
    """Two-stage hybrid retriever fusing dense FAISS + BM25F/Char-Ngram via RRF + 1-hop import expansion."""

    def __init__(
        self,
        docs: list[LCDocument],
        lexical_index: LexicalIndex,
        dense_index: Optional[DenseVectorIndex] = None,
        mode: str = "lexical_only",
        rrf_k: int = DEFAULT_CONFIG.rrf_k,
        import_graph: Optional[dict[str, set[str]]] = None,
    ) -> None:
        self.docs = docs
        self.lexical_index = lexical_index
        self.dense_index = dense_index
        self.mode = mode
        self.rrf_k = rrf_k
        self.import_graph = import_graph or {}
        self._docs_by_source: dict[str, list[int]] = defaultdict(list)
        for idx, doc in enumerate(docs):
            src = str(doc.metadata.get("source", ""))
            self._docs_by_source[src].append(idx)

    @staticmethod
    def _overlaps(a: LCDocument, b: LCDocument) -> bool:
        if a.metadata.get("source") != b.metadata.get("source"):
            return False
        s1, e1 = int(a.metadata.get("start_line", 0)), int(a.metadata.get("end_line", 0))
        s2, e2 = int(b.metadata.get("start_line", 0)), int(b.metadata.get("end_line", 0))
        if s1 <= 0 or s2 <= 0:
            return False
        inter = min(e1, e2) - max(s1, s2) + 1
        if inter <= 0:
            return False
        min_len = min(e1 - s1 + 1, e2 - s2 + 1)
        return (inter / max(min_len, 1)) > 0.5

    def search(
        self,
        query: str,
        candidate_k: int = DEFAULT_CONFIG.candidate_k,
        final_k: int = DEFAULT_CONFIG.final_k,
        max_per_file: int = 3,
    ) -> RetrievalResult:
        """Retrieve and rank top code chunks using RRF, import-graph expansion, and deduplication."""
        t0 = time.perf_counter()
        if not self.docs:
            return RetrievalResult(documents=[], latency_ms=0.0, mode=self.mode, dense_hits=0, lexical_hits=0)

        lexical_hits = self.lexical_index.search(query, k=candidate_k)
        dense_hits: list[tuple[int, float]] = []
        dense_warning = False

        if self.dense_index is not None:
            try:
                dense_hits = self.dense_index.search(query, k=candidate_k)
            except Exception:
                dense_warning = True
                dense_hits = []

        rrf_scores: dict[int, float] = defaultdict(float)
        for rank, (doc_idx, _) in enumerate(dense_hits, start=1):
            rrf_scores[doc_idx] += 1.2 / (self.rrf_k + rank)
        for rank, (doc_idx, _) in enumerate(lexical_hits, start=1):
            rrf_scores[doc_idx] += 1.0 / (self.rrf_k + rank)

        q_terms = set(code_tokenize(query))
        for doc_idx in list(rrf_scores.keys()):
            meta = self.docs[doc_idx].metadata
            source_tokens = set(code_tokenize(str(meta.get("source", ""))))
            symbol_tokens = set(code_tokenize(str(meta.get("symbol", ""))))
            if q_terms & symbol_tokens:
                rrf_scores[doc_idx] += 0.008
            if q_terms & source_tokens:
                rrf_scores[doc_idx] += 0.005

        # 1-hop import graph expansion: surface modules imported by top-2 ranked files
        if self.import_graph and rrf_scores:
            prelim_ranked = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)
            top_sources: list[str] = []
            for idx in prelim_ranked:
                src = str(self.docs[idx].metadata.get("source", ""))
                if src not in top_sources:
                    top_sources.append(src)
                if len(top_sources) >= 2:
                    break
            neighbor_sources: set[str] = set()
            for src in top_sources:
                neighbor_sources.update(self.import_graph.get(src, set()))
            for neighbor in neighbor_sources:
                neighbor_indices = self._docs_by_source.get(neighbor, [])
                if neighbor_indices:
                    # Boost existing hit or seed primary chunk of imported module
                    first_idx = neighbor_indices[0]
                    rrf_scores[first_idx] += 0.004

        ranked_indices = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)

        selected: list[LCDocument] = []
        per_file_counts: Counter[str] = Counter()
        for doc_idx in ranked_indices:
            candidate = self.docs[doc_idx]
            src = str(candidate.metadata.get("source", ""))
            if per_file_counts[src] >= max_per_file:
                continue
            if any(self._overlaps(candidate, existing) for existing in selected):
                continue
            selected.append(candidate)
            per_file_counts[src] += 1
            if len(selected) >= final_k:
                break

        if len(selected) < final_k:
            selected_ids = {id(d) for d in selected}
            for doc_idx in ranked_indices:
                candidate = self.docs[doc_idx]
                if id(candidate) in selected_ids:
                    continue
                if any(self._overlaps(candidate, existing) for existing in selected):
                    continue
                selected.append(candidate)
                if len(selected) >= final_k:
                    break

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        effective_mode = "lexical_degraded" if dense_warning else self.mode
        return RetrievalResult(
            documents=selected,
            latency_ms=elapsed_ms,
            mode=effective_mode,
            dense_hits=len(dense_hits),
            lexical_hits=len(lexical_hits),
        )


def build_hybrid_index(
    files: list[IndexedFile],
    repo_key: str,
    embedding_mode: str = "auto",  # "auto" | "local_dense" | "lexical_only"
    api_key: Optional[str] = None,
    use_cache: bool = True,
    config: AppConfig = DEFAULT_CONFIG,
    embedding_provider_override: Optional[EmbeddingProvider] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> IndexBuildReport:
    """Build a HybridRetriever using incremental disk caching and adaptive fallback."""
    t0 = time.perf_counter()
    import_graph = build_import_graph(files)

    provider: Optional[EmbeddingProvider] = embedding_provider_override
    provider_tag = "lexical"

    if embedding_mode == "local_dense":
        if provider is None:
            provider = LocalSentenceTransformerProvider()
        provider_tag = "local_dense:all-MiniLM-L6-v2"
    elif embedding_mode == "auto" and (provider is not None or (api_key and api_key.strip())):
        if provider is None:
            provider = GoogleGenerativeAIEmbeddings(
                model=config.embed_model,
                google_api_key=api_key,
            )
        provider_tag = f"gemini:{config.embed_model}"

    if provider is None or embedding_mode == "lexical_only":
        if progress_cb:
            progress_cb(0.3, "Chunking source files for BM25F + char n-gram index...")
        docs: list[LCDocument] = []
        for f in files:
            docs.extend(chunk_file(f, chunk_size=config.chunk_size, chunk_overlap=config.chunk_overlap))
        lexical = LexicalIndex(docs)
        if progress_cb:
            progress_cb(1.0, "BM25F + char n-gram index ready.")
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return IndexBuildReport(
            retriever=HybridRetriever(
                docs=docs,
                lexical_index=lexical,
                dense_index=None,
                mode="lexical_only",
                rrf_k=config.rrf_k,
                import_graph=import_graph,
            ),
            retriever_mode="lexical_only",
            total_chunks=len(docs),
            chunks_reused=0,
            chunks_embedded=0,
            cache_status="lexical_only",
            build_ms=elapsed_ms,
        )

    cache_dir = _repo_cache_path(config.cache_dir, repo_key, provider_tag)
    cached_manifest: dict[str, dict] = {}
    cached_vectors: Optional[np.ndarray] = None
    if use_cache:
        cached_manifest, cached_vectors = _load_cached_file_entries(cache_dir)

    reused_docs: list[LCDocument] = []
    reused_vecs: list[np.ndarray] = []
    to_embed_files: list[tuple[IndexedFile, list[LCDocument]]] = []
    new_manifest: dict[str, dict] = {}

    for f in files:
        entry = cached_manifest.get(f.path)
        if (
            entry is not None
            and cached_vectors is not None
            and entry.get("sha256") == f.sha256
            and entry.get("chunk_size") == config.chunk_size
        ):
            start_row = int(entry["row_start"])
            end_row = int(entry["row_end"])
            if 0 <= start_row <= end_row <= len(cached_vectors):
                file_docs = [_dict_to_doc(d) for d in entry["docs"]]
                reused_docs.extend(file_docs)
                if end_row > start_row:
                    reused_vecs.append(cached_vectors[start_row:end_row])
                continue

        f_docs = chunk_file(f, chunk_size=config.chunk_size, chunk_overlap=config.chunk_overlap)
        to_embed_files.append((f, f_docs))

    new_docs = [doc for _, f_docs in to_embed_files for doc in f_docs]
    chunks_reused = len(reused_docs)
    chunks_embedded = 0

    try:
        new_vecs_list: list[list[float]] = []
        if new_docs:
            new_vecs_list = embed_documents_adaptive(
                [d.page_content for d in new_docs],
                provider=provider,
                batch_size=config.embed_batch_size,
                max_batch_chars=config.embed_batch_chars,
                inter_batch_delay_s=config.embed_inter_batch_delay_s,
                max_retries=config.embed_max_retries,
                max_total_wait_s=config.embed_max_total_wait_s,
                progress_cb=progress_cb,
            )
            chunks_embedded = len(new_docs)

        all_docs: list[LCDocument] = []
        vector_blocks: list[np.ndarray] = []
        row_cursor = 0

        reused_by_file: dict[str, tuple[list[LCDocument], np.ndarray]] = {}
        reused_flat_vecs = np.vstack(reused_vecs) if reused_vecs else np.empty((0, 0), dtype=np.float32)
        reused_cursor = 0
        for f in files:
            entry = cached_manifest.get(f.path)
            if (
                entry is not None
                and cached_vectors is not None
                and entry.get("sha256") == f.sha256
                and entry.get("chunk_size") == config.chunk_size
            ):
                count = len(entry["docs"])
                f_docs = reused_docs[reused_cursor : reused_cursor + count]
                f_vecs = reused_flat_vecs[reused_cursor : reused_cursor + count] if count else np.empty((0, 0), dtype=np.float32)
                reused_by_file[f.path] = (f_docs, f_vecs)
                reused_cursor += count

        new_vecs_arr = np.asarray(new_vecs_list, dtype=np.float32) if new_vecs_list else np.empty((0, 0), dtype=np.float32)
        new_by_file: dict[str, tuple[list[LCDocument], np.ndarray]] = {}
        new_cursor = 0
        for f, f_docs in to_embed_files:
            count = len(f_docs)
            f_vecs = new_vecs_arr[new_cursor : new_cursor + count] if count else np.empty((0, 0), dtype=np.float32)
            new_by_file[f.path] = (f_docs, f_vecs)
            new_cursor += count

        for f in files:
            f_docs, f_vecs = reused_by_file.get(f.path) or new_by_file[f.path]
            count = len(f_docs)
            all_docs.extend(f_docs)
            if count > 0:
                vector_blocks.append(f_vecs)
            new_manifest[f.path] = {
                "sha256": f.sha256,
                "chunk_size": config.chunk_size,
                "row_start": row_cursor,
                "row_end": row_cursor + count,
                "docs": [_doc_to_dict(d) for d in f_docs],
            }
            row_cursor += count

        combined_vectors = np.vstack(vector_blocks) if vector_blocks else np.empty((0, 0), dtype=np.float32)
        if use_cache and len(all_docs) > 0 and combined_vectors.size > 0:
            _save_cached_file_entries(cache_dir, new_manifest, combined_vectors)

        lexical = LexicalIndex(all_docs)
        dense = DenseVectorIndex(all_docs, combined_vectors, provider) if len(all_docs) > 0 and combined_vectors.size > 0 else None
        mode = "hybrid_local_dense" if embedding_mode == "local_dense" else "hybrid_gemini"

        if not use_cache:
            cache_status = "bypassed"
        elif chunks_embedded == 0 and chunks_reused > 0:
            cache_status = "cache_hit"
        elif chunks_reused > 0 and chunks_embedded > 0:
            cache_status = "incremental"
        else:
            cache_status = "fresh"

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return IndexBuildReport(
            retriever=HybridRetriever(
                docs=all_docs,
                lexical_index=lexical,
                dense_index=dense,
                mode=mode,
                rrf_k=config.rrf_k,
                import_graph=import_graph,
            ),
            retriever_mode=mode,
            total_chunks=len(all_docs),
            chunks_reused=chunks_reused,
            chunks_embedded=chunks_embedded,
            cache_status=cache_status,
            build_ms=elapsed_ms,
        )
    except Exception as embed_err:
        all_docs = []
        for f in files:
            all_docs.extend(chunk_file(f, chunk_size=config.chunk_size, chunk_overlap=config.chunk_overlap))
        lexical = LexicalIndex(all_docs)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return IndexBuildReport(
            retriever=HybridRetriever(
                docs=all_docs,
                lexical_index=lexical,
                dense_index=None,
                mode="lexical_only",
                rrf_k=config.rrf_k,
                import_graph=import_graph,
            ),
            retriever_mode="lexical_only",
            total_chunks=len(all_docs),
            chunks_reused=0,
            chunks_embedded=0,
            cache_status="lexical_fallback",
            build_ms=elapsed_ms,
            warning=_format_concise_embed_warning(embed_err),
        )
