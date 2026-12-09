"""Tests for configuration, secret redaction, ZIP scanning, gitignore walks, URL validation, and import graphs."""

from __future__ import annotations

import io
import os
import subprocess
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

from src.config import detect_language, is_cloud_mode, load_provider_keys, redact_secrets
from src.ingestion import (
    build_import_graph,
    build_repo_map,
    clone_and_scan_github,
    extract_file_symbols,
    scan_directory,
    scan_zip_bytes,
    validate_git_url,
)


def _make_zip_bytes(entries: dict[str, bytes | str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            zf.writestr(name, content)
    return buf.getvalue()


def test_redact_secrets_masks_api_keys():
    sample = (
        'GOOGLE_KEY = "AIzaSyD-1234567890abcdef1234567890abcdef"\n'
        'OPENAI_KEY = "sk-abcdefghijklmnop123456"\n'
        'GH_TOKEN = "ghp_1234567890abcdef1234567890abcdef1234"\n'
    )
    scrubbed = redact_secrets(sample)
    assert "AIzaSy" not in scrubbed
    assert "sk-abcdefghijklmnop" not in scrubbed
    assert "ghp_123456" not in scrubbed
    assert "[REDACTED_GOOGLE_KEY]" in scrubbed
    assert "[REDACTED_API_KEY]" in scrubbed
    assert "[REDACTED_GITHUB_TOKEN]" in scrubbed


def test_cloud_mode_and_provider_keys(monkeypatch):
    monkeypatch.setenv("SOURCEINSIGHT_CLOUD_MODE", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    monkeypatch.setenv("GROQ_API_KEY", "q-key")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert is_cloud_mode() is True
    keys = load_provider_keys()
    assert keys["gemini"] == "g-key"
    assert keys["groq"] == "q-key"
    assert keys["openrouter"] is None


def test_detect_language_covers_special_and_code_extensions():
    assert detect_language("Dockerfile") == "dockerfile"
    assert detect_language("src/main.rs") == "rust"
    assert detect_language("cmd/server.go") == "go"
    assert detect_language("db/schema.sql") == "sql"
    assert detect_language("scripts/deploy.ps1") == "powershell"


def test_validate_git_url_accepts_github_and_rejects_unsafe():
    url, name = validate_git_url("https://github.com/Kush870/CodeBase-Q-A")
    assert url == "https://github.com/Kush870/CodeBase-Q-A.git"
    assert name == "Kush870/CodeBase-Q-A"

    for bad in [
        "file:///etc/passwd",
        "--upload-pack=evil",
        "https://evil.example.com/owner/repo",
        "https://github.com/onlyowner",
        "",
    ]:
        with pytest.raises(ValueError):
            validate_git_url(bad)


def test_scan_directory_respects_gitignore_and_ignores_kilo_and_env(tmp_path: Path):
    (tmp_path / ".gitignore").write_text("ignored_dir/\n*.secret.py\n", encoding="utf-8")
    (tmp_path / ".kilo" / "worktrees").mkdir(parents=True)
    (tmp_path / ".kilo" / "worktrees" / "dup.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "ignored_dir").mkdir()
    (tmp_path / "ignored_dir" / "skip.py").write_text("x = 2\n", encoding="utf-8")
    (tmp_path / "keys.secret.py").write_text("KEY = '123'\n", encoding="utf-8")
    (tmp_path / ".env").write_text("GEMINI_API_KEY=AIzaSyTest12345\n", encoding="utf-8")
    (tmp_path / ".env.local").write_text("SECRET='abcdef1234567890'\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")

    files = scan_directory(str(tmp_path))
    paths = [f.path for f in files]
    assert paths == ["app.py"]

    with pytest.raises(ValueError):
        scan_directory(str(tmp_path / "does_not_exist"))


def test_scan_zip_bytes_strips_github_wrapper_and_filters_files():
    raw_zip = _make_zip_bytes({
        "repo-main/.gitignore": "build_out/\n",
        "repo-main/src/main.py": "def run():\n    return 1\n",
        "repo-main/build_out/gen.py": "x = 1\n",
        "repo-main/.env": "GEMINI_API_KEY=secret\n",
        "repo-main/bin.py": b"\x00\x01binary",
    })
    files = scan_zip_bytes(raw_zip)
    assert [f.path for f in files] == ["src/main.py"]


def test_scan_zip_bytes_blocks_zip_slip_zip_bomb_and_bad_archives():
    with pytest.raises(ValueError, match="empty"):
        scan_zip_bytes(b"")
    with pytest.raises(ValueError, match="Invalid"):
        scan_zip_bytes(b"not a zip")

    slip_zip = _make_zip_bytes({"../../etc/passwd.py": "bad = 1\n"})
    with pytest.raises(ValueError, match="Unsafe path"):
        scan_zip_bytes(slip_zip)

    bomb_zip = _make_zip_bytes({"a.py": "x" * 500, "b.py": "y" * 500})
    with pytest.raises(ValueError, match="size exceeds"):
        scan_zip_bytes(bomb_zip, max_total_bytes=600)

    many_zip = _make_zip_bytes({f"f{i}.py": "x=1\n" for i in range(5)})
    with pytest.raises(ValueError, match="limit is 3"):
        scan_zip_bytes(many_zip, max_files=3)


def test_extract_file_symbols_and_build_import_graph(tmp_path: Path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "auth.py").write_text(
        "class AuthManager:\n"
        "    def verify_token(self, tok):\n"
        "        return bool(tok)\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / "server.py").write_text(
        "from src.auth import AuthManager\n\n"
        "def run_server():\n"
        "    return AuthManager()\n",
        encoding="utf-8",
    )
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "helper.js").write_text("export function help() { return 1; }\n", encoding="utf-8")
    (tmp_path / "web" / "index.js").write_text("import { help } from './helper';\n", encoding="utf-8")

    files = scan_directory(str(tmp_path))
    graph = build_import_graph(files)
    assert "src/auth.py" in graph["src/server.py"]
    assert "web/helper.js" in graph["web/index.js"]

    repo_map = build_repo_map(files)
    assert "AuthManager" in repo_map


def test_clone_and_scan_github_cleans_temp_dir_on_success(tmp_path: Path):
    created_dirs: list[str] = []

    def fake_mkdtemp(prefix: str = ""):
        d = tmp_path / "cloned"
        d.mkdir(exist_ok=True)
        (d / "main.py").write_text("print('ok')\n", encoding="utf-8")
        created_dirs.append(str(d))
        return str(d)

    def fake_run(cmd, **kwargs):
        if "rev-parse" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="abc1234\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with patch("src.ingestion.tempfile.mkdtemp", side_effect=fake_mkdtemp), patch(
        "src.ingestion.subprocess.run", side_effect=fake_run
    ):
        files, name, sha = clone_and_scan_github("https://github.com/owner/demo")

    assert name == "owner/demo"
    assert sha == "abc1234"
    assert [f.path for f in files] == ["main.py"]
    assert not os.path.exists(created_dirs[0])
