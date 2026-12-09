"""Streaming multi-turn LLM layer, multi-provider cascade, response cache, and extractive fallback."""

from __future__ import annotations

import hashlib
import os
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Iterator, Optional

from langchain_core.documents import Document as LCDocument
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import AppConfig, DEFAULT_CONFIG
from src.ingestion import IndexedFile, build_repo_map
from src.retrieval import HybridRetriever, RetrievalResult, is_rate_limit_error


@dataclass(frozen=True)
class CitationRef:
    """Validated file and optional line-range reference extracted from RAG/LLM output."""

    path: str
    start_line: int = 1
    end_line: int = 1

    @property
    def label(self) -> str:
        if self.end_line > self.start_line:
            return f"{self.path}:L{self.start_line}-L{self.end_line}"
        if self.start_line > 1:
            return f"{self.path}:L{self.start_line}"
        return self.path


@dataclass(frozen=True)
class ProviderCandidate:
    """Represents one LLM model/endpoint in the automatic failover cascade."""

    provider: str  # "gemini" | "groq" | "openrouter"
    model: str
    api_key: str
    base_url: Optional[str] = None


class ResponseCache:
    """Bounded LRU in-memory response cache to avoid duplicate API quota burn."""

    def __init__(self, max_entries: int = 128) -> None:
        self.max_entries = max_entries
        self._store: OrderedDict[str, tuple[str, str]] = OrderedDict()

    @staticmethod
    def make_key(repo_fingerprint: str, kind: str, query_text: str) -> str:
        norm = re.sub(r"\s+", " ", (query_text or "").strip().lower())
        raw = f"{repo_fingerprint}::{kind}::{norm}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def get(self, key: str) -> Optional[tuple[str, str]]:
        val = self._store.get(key)
        if val is not None:
            self._store.move_to_end(key)
        return val

    def put(self, key: str, text: str, provider_label: str) -> None:
        self._store[key] = (text, provider_label)
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()


_FOLLOWUP_PRONOUN_RE = re.compile(r"\b(it|its|that|this|these|those|they|them|there|above|previous)\b", re.IGNORECASE)


def contextualize_query(user_query: str, chat_history: list[dict]) -> str:
    """Augment short/pronoun follow-up questions with prior user context without extra LLM latency."""
    stripped = user_query.strip()
    if not chat_history:
        return stripped

    prior_users = [m["content"] for m in chat_history if m.get("role") == "user" and m.get("content")]
    if not prior_users:
        return stripped

    needs_context = len(stripped.split()) <= 7 or bool(_FOLLOWUP_PRONOUN_RE.search(stripped))
    if not needs_context:
        return stripped

    last_topic = prior_users[-1].strip()
    return f"{last_topic} — {stripped}"


def format_history_window(chat_history: list[dict], max_turns: int = DEFAULT_CONFIG.max_history_turns) -> str:
    """Format the most recent chat turns into a bounded conversation snippet."""
    if not chat_history:
        return "None"
    recent = chat_history[-(max_turns * 2) :]
    lines: list[str] = []
    for msg in recent:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = str(msg.get("content", "")).strip()
        if len(content) > 600:
            content = content[:600] + "..."
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def build_qa_prompt(
    user_query: str,
    retrieved_docs: list[LCDocument],
    files: list[IndexedFile],
    chat_history: list[dict],
    max_history_turns: int = DEFAULT_CONFIG.max_history_turns,
) -> str:
    """Construct a grounded Q&A prompt with architectural map, line-numbered snippets, and history."""
    repo_map = build_repo_map(files)
    history_block = format_history_window(chat_history, max_turns=max_history_turns)

    context_blocks: list[str] = []
    for doc in retrieved_docs:
        src = doc.metadata.get("source", "unknown")
        s_line = doc.metadata.get("start_line", 1)
        e_line = doc.metadata.get("end_line", 1)
        context_blocks.append(f"--- FILE: {src} (Lines {s_line}-{e_line}) ---\n{doc.page_content}\n---")
    context_txt = "\n\n".join(context_blocks)

    return f"""You are an expert senior software engineer and codebase analyzer.
Answer the developer's question accurately and concisely, strictly grounded in the provided repository evidence.
Always cite exact file paths and line ranges using the format `path/to/file:Lstart-Lend` (for example `src/app.py:L12-L40`).
If the retrieved snippets do not contain enough evidence to confirm a detail, state what is missing rather than guessing.

1. Repository Architecture & Symbol Map:
{repo_map}

2. Recent Conversation Context:
{history_block}

3. Top Retrieved Code Chunks:
{context_txt}

User Question: "{user_query}"

Provide a clear technical explanation with exact `file:Lstart-Lend` citations and relevant code snippets."""


_CITATION_RE = re.compile(
    r"([A-Za-z0-9_.\-/\\]+\.[A-Za-z0-9_]+)(?::|#)?L(\d+)(?:-L?(\d+))?"
)


def extract_validated_citations(
    response_text: str,
    retrieved_docs: list[LCDocument],
    valid_paths: set[str],
) -> list[CitationRef]:
    """Extract and validate file:line citations from LLM output and retrieved chunks."""
    merged: dict[str, CitationRef] = {}

    for match in _CITATION_RE.finditer(response_text or ""):
        raw_path = match.group(1).replace("\\", "/").lstrip("./")
        if raw_path not in valid_paths:
            continue
        start_l = max(1, int(match.group(2)))
        end_l = max(start_l, int(match.group(3) or start_l))
        key = f"{raw_path}:{start_l}-{end_l}"
        if key not in merged:
            merged[key] = CitationRef(path=raw_path, start_line=start_l, end_line=end_l)

    cited_paths = {ref.path for ref in merged.values()}
    for doc in retrieved_docs:
        src = str(doc.metadata.get("source", ""))
        if src not in valid_paths or src in cited_paths:
            continue
        start_l = max(1, int(doc.metadata.get("start_line", 1)))
        end_l = max(start_l, int(doc.metadata.get("end_line", start_l)))
        key = f"{src}:{start_l}-{end_l}"
        if key not in merged:
            merged[key] = CitationRef(path=src, start_line=start_l, end_line=end_l)
            cited_paths.add(src)

    return list(merged.values())


def _extract_chunk_text(chunk) -> str:
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "".join(parts)
    return str(content) if content else ""


def create_chat_llm(api_key: str, model: str = DEFAULT_CONFIG.llm_model) -> ChatGoogleGenerativeAI:
    """Instantiate a configured Gemini chat model."""
    return ChatGoogleGenerativeAI(model=model, google_api_key=api_key, temperature=0.2)


def build_provider_cascade(
    keys: dict[str, Optional[str]],
    preferred_provider: str = "auto",
    config: AppConfig = DEFAULT_CONFIG,
) -> list[ProviderCandidate]:
    """Build an ordered failover list of LLM candidates from available API keys."""
    gemini_key = (keys.get("gemini") or "").strip()
    groq_key = (keys.get("groq") or "").strip()
    openrouter_key = (keys.get("openrouter") or "").strip()

    all_candidates: list[ProviderCandidate] = []
    if gemini_key:
        for gm in config.llm_fallback_models:
            all_candidates.append(ProviderCandidate(provider="gemini", model=gm, api_key=gemini_key))
    if groq_key:
        all_candidates.append(
            ProviderCandidate(
                provider="groq",
                model=config.groq_model,
                api_key=groq_key,
                base_url="https://api.groq.com/openai/v1",
            )
        )
    if openrouter_key:
        all_candidates.append(
            ProviderCandidate(
                provider="openrouter",
                model=config.openrouter_model,
                api_key=openrouter_key,
                base_url="https://openrouter.ai/api/v1",
            )
        )

    if preferred_provider in {"gemini", "groq", "openrouter"}:
        preferred = [c for c in all_candidates if c.provider == preferred_provider]
        others = [c for c in all_candidates if c.provider != preferred_provider]
        return preferred + others
    return all_candidates


def _stream_openai_compat(candidate: ProviderCandidate, prompt: str) -> Iterator[str]:
    from openai import OpenAI

    client = OpenAI(api_key=candidate.api_key, base_url=candidate.base_url)
    stream = client.chat.completions.create(
        model=candidate.model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        stream=True,
    )
    for event in stream:
        if not event.choices:
            continue
        delta = event.choices[0].delta
        text = getattr(delta, "content", None)
        if text:
            yield text


def _invoke_openai_compat(candidate: ProviderCandidate, prompt: str) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=candidate.api_key, base_url=candidate.base_url)
    resp = client.chat.completions.create(
        model=candidate.model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        stream=False,
    )
    if not resp.choices:
        return ""
    return resp.choices[0].message.content or ""


def stream_llm_with_retry(
    llm: ChatGoogleGenerativeAI,
    prompt: str,
    max_retries: int = DEFAULT_CONFIG.llm_max_retries,
) -> Iterator[str]:
    """Stream tokens from Gemini with exponential backoff if 429 occurs before streaming starts."""
    for attempt in range(max_retries):
        emitted_any = False
        try:
            for chunk in llm.stream(prompt):
                text = _extract_chunk_text(chunk)
                if text:
                    emitted_any = True
                    yield text
            return
        except Exception as err:
            if emitted_any or not is_rate_limit_error(err) or attempt >= max_retries - 1:
                raise
            wait_time = min(20.0, float((2**attempt) * 3))
            delay_match = re.search(r"retry in (\d+\.?\d*)s", str(err), re.IGNORECASE)
            if delay_match:
                wait_time = min(25.0, max(wait_time, float(delay_match.group(1)) + 1.0))
            time.sleep(wait_time)


def invoke_llm_with_retry(
    llm: ChatGoogleGenerativeAI,
    prompt: str,
    max_retries: int = DEFAULT_CONFIG.llm_max_retries,
) -> str:
    """Invoke Gemini synchronously with exponential backoff on 429 rate limits."""
    for attempt in range(max_retries):
        try:
            msg = llm.invoke(prompt)
            return _extract_chunk_text(msg)
        except Exception as err:
            if not is_rate_limit_error(err) or attempt >= max_retries - 1:
                raise
            wait_time = min(20.0, float((2**attempt) * 3))
            delay_match = re.search(r"retry in (\d+\.?\d*)s", str(err), re.IGNORECASE)
            if delay_match:
                wait_time = min(25.0, max(wait_time, float(delay_match.group(1)) + 1.0))
            time.sleep(wait_time)
    return ""


def format_extractive_fallback(
    user_query: str,
    retrieval_result: RetrievalResult,
    reason: str = "LLM quota exhausted or no API key configured",
) -> str:
    """Produce a grounded snippet summary when all LLM providers are unavailable."""
    lines = [
        f"> **Extractive Search Fallback** ({reason}). Showing top matched code locations for: `{user_query}`\n"
    ]
    if not retrieval_result.documents:
        lines.append("No matching code chunks were found in the indexed repository.")
        return "\n".join(lines)

    for idx, doc in enumerate(retrieval_result.documents, start=1):
        src = doc.metadata.get("source", "unknown")
        s_l = int(doc.metadata.get("start_line", 1))
        e_l = int(doc.metadata.get("end_line", s_l))
        lang = str(doc.metadata.get("language", "text"))
        sym = str(doc.metadata.get("symbol", "")).strip()
        sym_tag = f" — `{sym}`" if sym else ""
        # Strip injected header comment line for cleaner display
        body_lines = doc.page_content.splitlines()
        snippet = "\n".join(body_lines[1:]) if len(body_lines) > 1 else doc.page_content
        if len(snippet) > 900:
            snippet = snippet[:900] + "\n..."
        lines.append(f"### {idx}. `{src}:L{s_l}-L{e_l}`{sym_tag}")
        lines.append(f"```{lang}\n{snippet}\n```\n")
    return "\n".join(lines)


def stream_cascade_answer(
    prompt: str,
    candidates: list[ProviderCandidate],
    retrieval_result: RetrievalResult,
    user_query: str,
    max_retries_per_provider: int = 1,
    gemini_factory: Optional[Callable[[ProviderCandidate], object]] = None,
    openai_streamer: Optional[Callable[[ProviderCandidate, str], Iterator[str]]] = None,
) -> tuple[Iterator[str], dict[str, str]]:
    """Stream an answer across provider candidates, failing over on quota/429 and falling back to extractive mode.

    Returns (token_iterator, meta_dict) where meta_dict['provider'] is populated during/after consumption.
    """
    meta: dict[str, str] = {"provider": "extractive-fallback", "errors": ""}
    streamer_oai = openai_streamer or _stream_openai_compat
    g_factory = gemini_factory or (lambda c: create_chat_llm(api_key=c.api_key, model=c.model))

    def _generator() -> Iterator[str]:
        errors: list[str] = []
        for cand in candidates:
            for attempt in range(max_retries_per_provider):
                emitted_any = False
                try:
                    if cand.provider == "gemini":
                        llm = g_factory(cand)
                        for chunk in llm.stream(prompt):
                            text = _extract_chunk_text(chunk)
                            if text:
                                emitted_any = True
                                yield text
                    else:
                        for text in streamer_oai(cand, prompt):
                            if text:
                                emitted_any = True
                                yield text

                    if emitted_any:
                        meta["provider"] = f"{cand.provider}:{cand.model}"
                        return
                    raise RuntimeError(f"{cand.provider}:{cand.model} returned empty stream.")
                except Exception as err:
                    if emitted_any:
                        meta["provider"] = f"{cand.provider}:{cand.model}"
                        return
                    errors.append(f"{cand.provider}/{cand.model}: {err}")
                    if is_rate_limit_error(err):
                        if attempt < max_retries_per_provider - 1:
                            time.sleep(1.5)
                            continue
                        break  # Fail over immediately to next provider/model in cascade
                    break  # Fail over to backup provider if configured

        meta["errors"] = " | ".join(errors)
        meta["provider"] = "extractive-fallback"
        reason = "All configured LLM providers hit rate/quota limits" if errors else "No LLM API key configured"
        yield format_extractive_fallback(user_query, retrieval_result, reason=reason)

    return _generator(), meta


def invoke_cascade_text(
    prompt: str,
    candidates: list[ProviderCandidate],
    max_retries_per_provider: int = 1,
    gemini_factory: Optional[Callable[[ProviderCandidate], object]] = None,
    openai_invoker: Optional[Callable[[ProviderCandidate, str], str]] = None,
) -> tuple[str, str]:
    """Invoke LLM candidates synchronously with failover; returns (text, provider_label)."""
    invoker_oai = openai_invoker or _invoke_openai_compat
    g_factory = gemini_factory or (lambda c: create_chat_llm(api_key=c.api_key, model=c.model))
    errors: list[str] = []

    for cand in candidates:
        for attempt in range(max_retries_per_provider):
            try:
                if cand.provider == "gemini":
                    llm = g_factory(cand)
                    text = _extract_chunk_text(llm.invoke(prompt))
                else:
                    text = invoker_oai(cand, prompt)
                if text.strip():
                    return text, f"{cand.provider}:{cand.model}"
                raise RuntimeError(f"{cand.provider}:{cand.model} returned empty output.")
            except Exception as err:
                errors.append(f"{cand.provider}/{cand.model}: {err}")
                if is_rate_limit_error(err) and attempt < max_retries_per_provider - 1:
                    time.sleep(1.5)
                    continue
                break

    raise RuntimeError("All LLM providers failed: " + (" | ".join(errors) if errors else "No API keys configured."))


_SECTION_QUERIES: dict[str, str] = {
    "Complete README Overview": "entry point main architecture features installation configuration",
    "Installation & Setup": "requirements dependencies install setup environment variables docker",
    "Architecture & Folder Layout": "architecture pipeline modules classes entry point flow",
    "Usage Guide": "usage run cli ui commands examples workflow",
    "API Reference": "api routes endpoints functions parameters responses",
    "Configuration & Env Settings": "config env secrets settings constants parameters",
}

_MANIFEST_BASENAMES = frozenset({
    "package.json",
    "requirements.txt",
    "pyproject.toml",
    "cargo.toml",
    "go.mod",
    "setup.py",
    "dockerfile",
    "makefile",
    "readme.md",
    "config.toml",
})


def generate_readme_section(
    llm: Optional[ChatGoogleGenerativeAI],
    section: str,
    instructions: str,
    files: list[IndexedFile],
    retriever: Optional[HybridRetriever],
    config: AppConfig = DEFAULT_CONFIG,
    candidates: Optional[list[ProviderCandidate]] = None,
    cache: Optional[ResponseCache] = None,
    repo_fingerprint: str = "",
) -> tuple[str, str]:
    """Draft a README section using RAG retrieval, token-budgeted manifests, cache, and provider cascade.

    Returns (markdown_text, provider_or_cache_label).
    """
    cache_key = ""
    if cache is not None and repo_fingerprint:
        cache_key = ResponseCache.make_key(repo_fingerprint, f"readme:{section}", instructions)
        cached = cache.get(cache_key)
        if cached is not None:
            return cached[0], f"cache-hit ({cached[1]})"

    repo_map = build_repo_map(files)

    manifest_blocks: list[str] = []
    used_chars = 0
    budget = config.readme_context_char_budget

    prioritized = sorted(
        files,
        key=lambda f: (
            0 if os.path.basename(f.path).lower() in _MANIFEST_BASENAMES else 1,
            0 if "/" not in f.path else 1,
            f.size,
        ),
    )
    for f in prioritized:
        if os.path.basename(f.path).lower() not in _MANIFEST_BASENAMES and "/" in f.path:
            continue
        excerpt = f.content[:6000]
        block = f"--- FILE: {f.path} ---\n{excerpt}\n---"
        if used_chars + len(block) > budget // 2:
            break
        manifest_blocks.append(block)
        used_chars += len(block)

    rag_blocks: list[str] = []
    if retriever is not None:
        section_query = _SECTION_QUERIES.get(section, section)
        if instructions.strip():
            section_query = f"{section_query} {instructions.strip()}"
        res = retriever.search(section_query, candidate_k=config.candidate_k, final_k=6)
        for doc in res.documents:
            src = doc.metadata.get("source", "unknown")
            s_l = doc.metadata.get("start_line", 1)
            e_l = doc.metadata.get("end_line", 1)
            block = f"--- SNIPPET: {src} (Lines {s_l}-{e_l}) ---\n{doc.page_content}\n---"
            if used_chars + len(block) > budget:
                break
            rag_blocks.append(block)
            used_chars += len(block)

    context_str = "\n\n".join(manifest_blocks + rag_blocks)
    prompt = f"""You are an expert technical writer and senior software engineer.
Draft the "{section}" section of a GitHub README.md for this codebase.
Stay 100% grounded in the real files, packages, commands, and symbols shown below. Do not invent endpoints, CLI flags, or features.

Repository Architecture Map:
{repo_map}

Grounded Context:
{context_str}

Additional User Instructions: "{instructions.strip() or 'None'}"

Output clean, production-ready Markdown."""

    if candidates:
        draft, label = invoke_cascade_text(prompt, candidates=candidates)
    elif llm is not None:
        draft = invoke_llm_with_retry(llm, prompt, max_retries=config.llm_max_retries)
        label = "gemini"
    else:
        raise RuntimeError("No LLM provider configured for README generation.")

    if cache is not None and cache_key:
        cache.put(cache_key, draft, label)
    return draft, label
