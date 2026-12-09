"""Repository ingestion: GitHub cloning, ZIP scanning, gitignore-aware walks, hashing, and import graphs."""

from __future__ import annotations

import ast
import fnmatch
import hashlib
import io
import os
import posixpath
import re
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from typing import Iterable
from urllib.parse import urlparse

from src.config import (
    ALLOWED_EXTENSIONS,
    DEFAULT_CONFIG,
    IGNORED_DIRS,
    IGNORED_FILES,
    SPECIAL_FILENAMES,
    detect_language,
    redact_secrets,
)


@dataclass(frozen=True)
class IndexedFile:
    """In-memory representation of a scanned repository source file."""

    path: str
    content: str
    size: int
    lines: int
    sha256: str
    language: str


_ALLOWED_GIT_HOSTS = frozenset({"github.com", "www.github.com", "gitlab.com", "bitbucket.org"})


def validate_git_url(raw_url: str) -> tuple[str, str]:
    """Validate and normalize a public HTTPS repository URL.

    Prevents git option injection (leading '-') and non-HTTPS schemes (e.g., file://, ext::).
    Returns (normalized_clone_url, owner_slash_repo).
    """
    cleaned = (raw_url or "").strip()
    if not cleaned or cleaned.startswith("-"):
        raise ValueError("Invalid repository URL.")

    parsed = urlparse(cleaned)
    if parsed.scheme not in {"https", "http"} or not parsed.netloc:
        raise ValueError("Only public http(s) repository URLs are supported.")

    host = parsed.netloc.lower().split(":")[0]
    if host not in _ALLOWED_GIT_HOSTS:
        raise ValueError(f"Unsupported Git host '{host}'. Supported hosts: github.com, gitlab.com, bitbucket.org.")

    path_parts = [p for p in parsed.path.strip("/").split("/") if p]
    if len(path_parts) < 2:
        raise ValueError("Repository URL must include owner and repository name (e.g. https://github.com/owner/repo).")

    owner = path_parts[0]
    repo = path_parts[1].removesuffix(".git")
    if not re.match(r"^[A-Za-z0-9_.\-]+$", owner) or not re.match(r"^[A-Za-z0-9_.\-]+$", repo):
        raise ValueError("Repository owner/name contains unsupported characters.")

    normalized_url = f"https://{host}/{owner}/{repo}.git"
    return normalized_url, f"{owner}/{repo}"


def _parse_gitignore_lines(lines: Iterable[str]) -> list[str]:
    rules: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("!"):
            continue
        rules.append(stripped)
    return rules


def _load_gitignore_rules(base_dir: str) -> list[str]:
    gitignore_path = os.path.join(base_dir, ".gitignore")
    if not os.path.isfile(gitignore_path):
        return []
    try:
        with open(gitignore_path, "r", encoding="utf-8", errors="ignore") as f:
            return _parse_gitignore_lines(f)
    except OSError:
        return []


def _matches_gitignore(rel_path: str, is_dir: bool, rules: list[str]) -> bool:
    """Evaluate basic .gitignore glob rules against a POSIX relative path."""
    if not rules:
        return False
    norm_path = rel_path.replace("\\", "/").strip("/")
    basename = norm_path.rsplit("/", 1)[-1]
    for raw_rule in rules:
        dir_only = raw_rule.endswith("/")
        rule = raw_rule.rstrip("/")
        if not rule:
            continue
        if dir_only and not is_dir:
            parts = norm_path.split("/")[:-1]
            if any(fnmatch.fnmatch(part, rule.lstrip("/")) for part in parts):
                return True
            continue
        anchored = rule.startswith("/")
        pattern = rule.lstrip("/")
        if anchored or "/" in pattern:
            if fnmatch.fnmatch(norm_path, pattern) or norm_path.startswith(pattern + "/"):
                return True
        else:
            if fnmatch.fnmatch(basename, pattern):
                return True
    return False


def _is_ignored_env_file(filename: str) -> bool:
    lower = filename.lower()
    return lower in IGNORED_FILES or lower.startswith(".env.")


def _is_allowed_filename(filename: str) -> bool:
    ext = os.path.splitext(filename)[1].lower()
    return ext in ALLOWED_EXTENSIONS or filename.lower() in SPECIAL_FILENAMES


def _build_indexed_file(rel_path: str, raw_content: str, file_size: int, scrub_secrets: bool) -> IndexedFile | None:
    if "\u0000" in raw_content:
        return None
    content = redact_secrets(raw_content) if scrub_secrets else raw_content
    sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return IndexedFile(
        path=rel_path,
        content=content,
        size=file_size,
        lines=len(content.splitlines()),
        sha256=sha256,
        language=detect_language(rel_path),
    )


def scan_directory(
    dir_path: str,
    max_file_bytes: int = DEFAULT_CONFIG.max_file_bytes,
    respect_gitignore: bool = True,
    scrub_secrets: bool = True,
) -> list[IndexedFile]:
    """Recursively scan a local repository directory into IndexedFile records."""
    base_dir = os.path.abspath(dir_path)
    if not os.path.isdir(base_dir):
        raise ValueError(f"Directory does not exist: {dir_path}")

    gitignore_rules = _load_gitignore_rules(base_dir) if respect_gitignore else []
    files_list: list[IndexedFile] = []

    for root, dirs, files in os.walk(base_dir, followlinks=False):
        rel_root = os.path.relpath(root, base_dir).replace("\\", "/")
        if rel_root == ".":
            rel_root = ""

        kept_dirs: list[str] = []
        for d in dirs:
            if d in IGNORED_DIRS:
                continue
            rel_d = f"{rel_root}/{d}" if rel_root else d
            if _matches_gitignore(rel_d, is_dir=True, rules=gitignore_rules):
                continue
            kept_dirs.append(d)
        dirs[:] = sorted(kept_dirs)

        for file in sorted(files):
            if _is_ignored_env_file(file) or not _is_allowed_filename(file):
                continue

            full_path = os.path.join(root, file)
            if os.path.islink(full_path):
                continue

            rel_path = f"{rel_root}/{file}" if rel_root else file
            if _matches_gitignore(rel_path, is_dir=False, rules=gitignore_rules):
                continue

            try:
                file_size = os.path.getsize(full_path)
                if file_size > max_file_bytes:
                    continue
                with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                    raw_content = f.read()
                item = _build_indexed_file(rel_path, raw_content, file_size, scrub_secrets)
                if item is not None:
                    files_list.append(item)
            except OSError:
                continue

    return files_list


def scan_zip_bytes(
    zip_bytes: bytes,
    max_file_bytes: int = DEFAULT_CONFIG.max_file_bytes,
    max_total_bytes: int = DEFAULT_CONFIG.max_zip_bytes,
    max_files: int = DEFAULT_CONFIG.max_zip_files,
    respect_gitignore: bool = True,
    scrub_secrets: bool = True,
) -> list[IndexedFile]:
    """Safely scan an uploaded ZIP archive in memory with Zip-Slip and Zip-Bomb guards."""
    if not zip_bytes:
        raise ValueError("Uploaded ZIP file is empty.")

    try:
        zf_ctx = zipfile.ZipFile(io.BytesIO(zip_bytes), mode="r")
    except zipfile.BadZipFile as exc:
        raise ValueError("Invalid or corrupted ZIP archive.") from exc

    with zf_ctx as zf:
        infos = [info for info in zf.infolist() if not info.is_dir()]
        if len(infos) > max_files:
            raise ValueError(f"ZIP contains {len(infos)} files (limit is {max_files}).")

        # Validate paths against Zip Slip and compute normalized POSIX paths
        raw_paths: list[tuple[zipfile.ZipInfo, str]] = []
        total_uncompressed = 0
        for info in infos:
            total_uncompressed += info.file_size
            if total_uncompressed > max_total_bytes:
                raise ValueError(f"ZIP uncompressed size exceeds {max_total_bytes // (1024 * 1024)} MB limit.")

            raw_name = info.filename.replace("\\", "/")
            if raw_name.startswith("/") or re.match(r"^[A-Za-z]:", raw_name):
                raise ValueError(f"Unsafe path detected inside ZIP: {info.filename}")
            norm = posixpath.normpath(raw_name)
            while norm.startswith("./"):
                norm = norm[2:]
            parts = norm.split("/")
            if not norm or norm == "." or norm.startswith("/") or ".." in parts:
                raise ValueError(f"Unsafe path detected inside ZIP: {info.filename}")
            raw_paths.append((info, norm))

        # Strip common single top-level wrapper folder (standard GitHub ZIP archive layout)
        first_parts = {p.split("/", 1)[0] for _, p in raw_paths if "/" in p}
        has_root_files = any("/" not in p for _, p in raw_paths)
        strip_prefix = f"{next(iter(first_parts))}/" if (len(first_parts) == 1 and not has_root_files) else ""

        normalized_entries: list[tuple[zipfile.ZipInfo, str]] = []
        gitignore_rules: list[str] = []
        for info, norm in raw_paths:
            rel_path = norm[len(strip_prefix) :] if strip_prefix and norm.startswith(strip_prefix) else norm
            if not rel_path:
                continue
            normalized_entries.append((info, rel_path))
            if respect_gitignore and rel_path == ".gitignore":
                try:
                    raw_gi = zf.read(info).decode("utf-8", errors="ignore")
                    gitignore_rules = _parse_gitignore_lines(raw_gi.splitlines())
                except Exception:
                    gitignore_rules = []

        files_list: list[IndexedFile] = []
        for info, rel_path in sorted(normalized_entries, key=lambda pair: pair[1]):
            parts = rel_path.split("/")
            if any(part in IGNORED_DIRS for part in parts[:-1]):
                continue
            filename = parts[-1]
            if _is_ignored_env_file(filename) or not _is_allowed_filename(filename):
                continue
            if info.file_size > max_file_bytes:
                continue
            if _matches_gitignore(rel_path, is_dir=False, rules=gitignore_rules):
                continue

            raw_content = zf.read(info).decode("utf-8", errors="ignore")
            item = _build_indexed_file(rel_path, raw_content, info.file_size, scrub_secrets)
            if item is not None:
                files_list.append(item)

        return files_list


def clone_and_scan_github(
    github_url: str,
    max_file_bytes: int = DEFAULT_CONFIG.max_file_bytes,
    timeout_s: int = DEFAULT_CONFIG.clone_timeout_s,
) -> tuple[list[IndexedFile], str, str]:
    """Shallow-clone a public repository, scan it, and always remove the temp directory."""
    normalized_url, repo_name = validate_git_url(github_url)
    temp_dir = tempfile.mkdtemp(prefix="sourceinsight_clone_")

    try:
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--single-branch",
                "-c",
                "core.symlinks=false",
                normalized_url,
                temp_dir,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
        )
        head_proc = subprocess.run(
            ["git", "-C", temp_dir, "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        commit_sha = head_proc.stdout.strip() if head_proc.returncode == 0 else ""
        files = scan_directory(temp_dir, max_file_bytes=max_file_bytes)
        return files, repo_name, commit_sha
    except subprocess.CalledProcessError as exc:
        err_msg = (exc.stderr or "").strip() or str(exc)
        raise RuntimeError(f"Git clone failed: {err_msg}") from exc
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def compute_repo_fingerprint(files: Iterable[IndexedFile]) -> str:
    """Compute a deterministic fingerprint over all indexed file paths and hashes."""
    hasher = hashlib.sha256()
    for f in sorted(files, key=lambda item: item.path):
        hasher.update(f.path.encode("utf-8"))
        hasher.update(b":")
        hasher.update(f.sha256.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()[:16]


_JS_TS_SYMBOL_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?"
    r"(?:function\s+([A-Za-z_]\w*)|class\s+([A-Za-z_]\w*)|(?:const|let|var)\s+([A-Za-z_]\w*)\s*=\s*(?:async\s*)?\([^)]*\)\s*=>)",
    re.MULTILINE,
)
_GENERIC_DEF_RE = re.compile(
    r"^\s*(?:pub\s+)?(?:func|fn|def|class|struct|interface|enum|type)\s+([A-Za-z_]\w*)",
    re.MULTILINE,
)
_JS_IMPORT_RE = re.compile(
    r"""(?:import\s+[\s\S]*?from\s+['"]([^'"]+)['"]|require\(\s*['"]([^'"]+)['"]\s*\))"""
)


def extract_file_symbols(indexed_file: IndexedFile) -> list[str]:
    """Extract top-level class/function symbols for lightweight architectural repo mapping."""
    if indexed_file.language == "python":
        try:
            tree = ast.parse(indexed_file.content)
        except SyntaxError:
            return []
        symbols: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                methods = [
                    n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                ][:6]
                method_hint = f"({', '.join(methods)})" if methods else ""
                symbols.append(f"class {node.name}{method_hint}@L{node.lineno}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                symbols.append(f"def {node.name}@L{node.lineno}")
        return symbols[:12]

    if indexed_file.language in {"javascript", "typescript"}:
        found = [next(g for g in m.groups() if g) for m in _JS_TS_SYMBOL_RE.finditer(indexed_file.content)]
        return found[:12]

    if indexed_file.language in {"go", "rust", "java", "cpp", "c", "csharp", "kotlin", "swift", "ruby", "php"}:
        return _GENERIC_DEF_RE.findall(indexed_file.content)[:12]

    return []


def extract_file_imports(indexed_file: IndexedFile) -> list[str]:
    """Extract raw module/path import targets from Python or JS/TS files."""
    if indexed_file.language == "python":
        try:
            tree = ast.parse(indexed_file.content)
        except SyntaxError:
            return []
        targets: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    targets.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level > 0:
                    prefix = "." * node.level
                    targets.append(f"{prefix}{mod}")
                elif mod:
                    targets.append(mod)
        return targets

    if indexed_file.language in {"javascript", "typescript"}:
        return [next(g for g in m.groups() if g) for m in _JS_IMPORT_RE.finditer(indexed_file.content)]

    return []


def build_import_graph(files: list[IndexedFile]) -> dict[str, set[str]]:
    """Resolve intra-repo imports into a directed adjacency map {source_path: {imported_paths}}."""
    all_paths = {f.path for f in files}
    py_module_map: dict[str, str] = {}
    for p in all_paths:
        if p.endswith(".py"):
            mod = p[:-3].replace("/", ".")
            py_module_map[mod] = p
            if mod.endswith(".__init__"):
                py_module_map[mod[: -len(".__init__")]] = p

    graph: dict[str, set[str]] = {f.path: set() for f in files}
    for f in files:
        raw_imports = extract_file_imports(f)
        cur_dir = posixpath.dirname(f.path)
        for imp in raw_imports:
            if f.language == "python":
                if imp.startswith("."):
                    dots = len(imp) - len(imp.lstrip("."))
                    rel_mod = imp.lstrip(".").replace(".", "/")
                    base_dir = cur_dir
                    for _ in range(max(0, dots - 1)):
                        base_dir = posixpath.dirname(base_dir)
                    joined = posixpath.normpath(posixpath.join(base_dir, rel_mod)) if rel_mod else base_dir
                    for cand in (f"{joined}.py", f"{joined}/__init__.py"):
                        cand_clean = cand.lstrip("./")
                        if cand_clean in all_paths and cand_clean != f.path:
                            graph[f.path].add(cand_clean)
                elif imp in py_module_map and py_module_map[imp] != f.path:
                    graph[f.path].add(py_module_map[imp])
            elif f.language in {"javascript", "typescript"} and imp.startswith("."):
                joined = posixpath.normpath(posixpath.join(cur_dir, imp)).lstrip("./")
                for ext in ("", ".js", ".jsx", ".ts", ".tsx", "/index.js", "/index.ts"):
                    cand = f"{joined}{ext}"
                    if cand in all_paths and cand != f.path:
                        graph[f.path].add(cand)
                        break
    return graph


def build_repo_map(files: list[IndexedFile], max_files: int = 120) -> str:
    """Build a compact architectural repo map with paths and top-level symbols."""
    lines: list[str] = []
    for f in files[:max_files]:
        syms = extract_file_symbols(f)
        if syms:
            lines.append(f"- {f.path} ({f.lines}L): {', '.join(syms)}")
        else:
            lines.append(f"- {f.path} ({f.lines}L)")
    if len(files) > max_files:
        lines.append(f"... (+{len(files) - max_files} more files)")
    return "\n".join(lines)
