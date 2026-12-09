"""Configuration constants, secret management, cloud mode detection, and redaction utilities."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional


IGNORED_DIRS: frozenset[str] = frozenset({
    ".git",
    "node_modules",
    "dist",
    "build",
    ".next",
    ".nuxt",
    "out",
    "target",
    "bin",
    "obj",
    ".idea",
    ".vscode",
    ".gemini",
    ".kilo",
    "venv",
    ".venv",
    "env",
    "temp_repos",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    "coverage",
    "htmlcov",
    ".cache",
})

IGNORED_FILES: frozenset[str] = frozenset({
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "Cargo.lock",
    "poetry.lock",
    ".DS_Store",
    "thumbs.db",
    "internship_report.docx",
    ".env",
    "secrets.toml",
})

ALLOWED_EXTENSIONS: frozenset[str] = frozenset({
    ".js", ".jsx", ".ts", ".tsx", ".py", ".java", ".cpp", ".c", ".h", ".hpp",
    ".cs", ".go", ".html", ".css", ".json", ".md", ".txt", ".yml", ".yaml",
    ".ini", ".conf", ".properties", ".sh", ".bat", ".ps1", ".rb", ".php",
    ".sql", ".rs", ".kt", ".swift", ".gradle", ".xml", ".toml",
})

SPECIAL_FILENAMES: frozenset[str] = frozenset({
    "dockerfile", "makefile", "gemfile", "rakefile", "procfile",
})

LANG_MAP: dict[str, str] = {
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".py": "python",
    ".java": "java",
    ".cpp": "cpp",
    ".c": "c",
    ".h": "c",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".go": "go",
    ".html": "html",
    ".css": "css",
    ".json": "json",
    ".md": "markdown",
    ".txt": "text",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".ini": "ini",
    ".conf": "ini",
    ".properties": "properties",
    ".sh": "bash",
    ".bat": "batch",
    ".ps1": "powershell",
    ".rb": "ruby",
    ".php": "php",
    ".sql": "sql",
    ".rs": "rust",
    ".kt": "kotlin",
    ".swift": "swift",
    ".gradle": "groovy",
    ".xml": "xml",
    ".toml": "toml",
    "dockerfile": "dockerfile",
    "makefile": "makefile",
    "gemfile": "ruby",
    "rakefile": "ruby",
    "procfile": "yaml",
}


@dataclass(frozen=True)
class AppConfig:
    """Centralized runtime settings for scanning, chunking, retrieval, and LLMs."""

    max_file_bytes: int = 150 * 1024
    max_zip_bytes: int = 25 * 1024 * 1024
    max_zip_files: int = 1000
    chunk_size: int = 1800
    chunk_overlap: int = 200
    embed_model: str = "models/gemini-embedding-001"
    llm_model: str = "gemini-2.5-flash"
    llm_fallback_models: tuple[str, ...] = ("gemini-2.5-flash", "gemini-2.5-flash-lite")
    groq_model: str = "llama-3.3-70b-versatile"
    openrouter_model: str = "meta-llama/llama-3.3-70b-instruct:free"
    embed_batch_size: int = 15
    embed_batch_chars: int = 20000
    embed_inter_batch_delay_s: float = 0.5
    embed_max_retries: int = 2
    embed_max_total_wait_s: float = 25.0
    llm_max_retries: int = 2
    candidate_k: int = 20
    final_k: int = 6
    rrf_k: int = 60
    max_history_turns: int = 4
    readme_context_char_budget: int = 24000
    cache_dir: str = ".cache/sourceinsight"
    clone_timeout_s: int = 120


DEFAULT_CONFIG = AppConfig()

# Common secret patterns scrubbed prior to indexing/LLM transmission
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"AIza[0-9A-Za-z\-_]{35,}"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"sk-[A-Za-z0-9]{20,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"), "[REDACTED_GITHUB_TOKEN]"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "[REDACTED_AWS_KEY]"),
    (
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        re.compile(r"(?i)((?:api[_-]?key|secret|token|password)\s*[=:]\s*['\"])(?!\[REDACTED)[^'\"\n]{12,}(['\"])"),
        r"\1[REDACTED]\2",
    ),
)


def redact_secrets(text: str) -> str:
    """Scrub likely API keys, tokens, and private keys before external LLM calls."""
    redacted = text
    for pattern, replacement in _SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def detect_language(file_path: str) -> str:
    """Return a display/syntax language identifier for a file path."""
    basename = os.path.basename(file_path).lower()
    if basename in LANG_MAP:
        return LANG_MAP[basename]
    ext = os.path.splitext(basename)[1].lower()
    return LANG_MAP.get(ext, "text")


def _read_setting(key: str) -> Optional[str]:
    """Read a non-empty string setting from environment variables or Streamlit secrets."""
    env_val = os.getenv(key)
    if env_val and env_val.strip():
        return env_val.strip()

    try:
        import streamlit as st

        secret_val = st.secrets.get(key)
        if isinstance(secret_val, str) and secret_val.strip():
            return secret_val.strip()
    except Exception:
        pass
    return None


def load_gemini_api_key() -> Optional[str]:
    """Resolve GEMINI_API_KEY from environment variables or Streamlit secrets."""
    return _read_setting("GEMINI_API_KEY")


def load_provider_keys() -> dict[str, Optional[str]]:
    """Resolve all supported LLM provider API keys from environment/secrets."""
    return {
        "gemini": _read_setting("GEMINI_API_KEY"),
        "groq": _read_setting("GROQ_API_KEY"),
        "openrouter": _read_setting("OPENROUTER_API_KEY"),
    }


def is_cloud_mode() -> bool:
    """Return True when running in hardened public cloud mode (disables host path browsing)."""
    val = _read_setting("SOURCEINSIGHT_CLOUD_MODE") or _read_setting("CLOUD_MODE") or ""
    return val.lower() in {"1", "true", "yes", "on"}
