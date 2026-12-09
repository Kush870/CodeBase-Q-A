# SourceInsight (CodeBase Q&A) — Improved Project Metrics Report (v2)

**Baseline Reference:** [`PROJECT_METRICS_REPORT.md`](PROJECT_METRICS_REPORT.md) (Tag `main-revert-point` / `3d1fe8a`)  
**Environment Verified:** Python `3.14.0` | **Test Suite:** `29 passed, 0 failed` (`python -m pytest -v`)

---

## 1. Executive Summary & Key Highlights

- **Zero-Quota Instant Indexing & Cache Hits:** Defaulting to **BM25F + Word/Char N-Gram + 1-Hop Import Graph** indexes `CodeBase Q&A` (`14` files, `134` chunks) in **`237.10 ms`** and `agripredict` (`19` files, `93` chunks) in **`136.91 ms`** with **`0` API calls**. With disk caching enabled, hybrid dense+lexical rebuilds achieve **`0` embedding API calls** in **`284.31 ms`** (`CodeBase Q&A`) and **`159.07 ms`** (`agripredict`).
- **21×–23× Reduction in Forced Embedding Throttle Wait:** Replacing `batch_size=5` + `4 s` sleep with token-aware batching (`embed_batch_size=15`, `embed_batch_chars=20,000`, `0.5 s` pacing) cuts `agripredict` forced wait from **`64.0 s` → `3.0 s`** (`21.3×` faster) and `CodeBase Q&A` forced wait from **`104.0 s` (at v1 rate for 134 chunks) → `4.5 s`** (`23.1×` faster), while capping 429 retry stalls at **`25.0 s`** max (down from `250.7 s` observed on `Kush870/GCO-Scanner`).
- **Quota-Proof Multi-Provider Cascade:** Automatic failover across **`gemini-2.5-flash` → `gemini-2.5-flash-lite` → Groq (`llama-3.3-70b-versatile`) → OpenRouter (`llama-3.3-70b-instruct:free`) → Extractive Code Fallback**, backed by an LRU `ResponseCache` (`128` entries).
- **Modular Architecture & Test Coverage:** Refactored the 773-line single-file monolith into `7` application modules (`3,048` total lines, `81` functions, `12` classes, `64` docstrings, max nesting depth reduced from **`8` → `4`**) plus `4` test modules (`806` lines, **`29` automated `pytest` tests**).

---

## 2. Modular Codebase & AST Complexity Metrics (v2)

### 2.1 Application & Core Modules (`app.py` + `src/`)

| File | Bytes | Total Lines | Code Lines | Functions | Classes | Docstrings | Module Complexity | Peak Function (Complexity / Nesting / Lines) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [`app.py`](app.py) | `32,177` | `794` | `718` | `6` | `0` | `2` | `100` | `run_indexing_pipeline` (`14` / `4` / `73L`) |
| [`src/__init__.py`](src/__init__.py) | `32` | `1` | `1` | `0` | `0` | `1` | `1` | `—` |
| [`src/config.py`](src/config.py) | `5,793` | `206` | `177` | `6` | `1` | `8` | `10` | `_read_setting` (`6` / `2` / `15L`) |
| [`src/ingestion.py`](src/ingestion.py) | `17,807` | `463` | `391` | `15` | `1` | `12` | `143` | `scan_zip_bytes` (`36` / `4` / `79L`) |
| [`src/chunking.py`](src/chunking.py) | `8,308` | `249` | `215` | `6` | `0` | `7` | `46` | `_chunk_python_ast` (`32` / `3` / `97L`) |
| [`src/retrieval.py`](src/retrieval.py) | `30,533` | `773` | `654` | `26` | `7` | `18` | `167` | `build_hybrid_index` (`54` / `4` / `208L`) |
| [`src/llm.py`](src/llm.py) | `21,498` | `562` | `469` | `22` | `3` | `16` | `113` | `generate_readme_section` (`19` / `3` / `88L`) |
| **Total (`app.py` + `src/`)** | **`116,148`** | **`3,048`** | **`2,625`** | **`81`** | **`12`** | **`64`** | **—** | **Max nesting depth across all functions: `4`** |

### 2.2 Automated Test Suite (`tests/`)

| Test File | Bytes | Total Lines | Code Lines | Test Cases (`pytest`) | Focus Areas |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`tests/test_chunking.py`](tests/test_chunking.py) | `2,595` | `78` | `62` | `4` | AST line preservation, JS repeated-block offsets, syntax errors, oversized split |
| [`tests/test_ingestion.py`](tests/test_ingestion.py) | `6,856` | `185` | `149` | `9` | Secret redaction, cloud mode, URL validation, `.gitignore`/`.kilo`, Zip-Slip/Zip-Bomb, import graph, clone cleanup |
| [`tests/test_llm.py`](tests/test_llm.py) | `7,596` | `232` | `197` | `7` | Multi-turn contextualization, citation validation, provider cascade, 429 failover, extractive fallback, LRU cache |
| [`tests/test_retrieval.py`](tests/test_retrieval.py) | `10,313` | `311` | `262` | `9` | Camel/snake tokenization, BM25F field weighting, char n-grams, import boost, incremental cache & corruption recovery, 429 retry/daily fast-fail |
| **Total (`tests/`)** | **`27,360`** | **`806`** | **`670`** | **`29`** | **`29 passed, 0 failed` in `66.94s`** |

---

## 3. Retrieval, Ingestion & Cloud Readiness Metrics

### 3.1 Configuration & Language Coverage ([`src/config.py`](src/config.py))
- **Ignored Directories (`26`):** Adds `.kilo`, `.cache`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache`, `.tox`, `coverage`, `htmlcov` (prevents self-scan worktree duplication).
- **Ignored Files (`10`):** Adds `.env` and `secrets.toml` explicitly (plus `.env.*` prefix rule).
- **Syntax Highlighting (`LANG_MAP`):** Covers **`34` of `34` (`100%`)** `ALLOWED_EXTENSIONS` plus **`5` of `5`** `SPECIAL_FILENAMES`, up from `12 / 34` (`35.3%`).
- **Cloud Security Guards:**
  - `SOURCEINSIGHT_CLOUD_MODE` disables host local-folder scanning on public deployments.
  - `validate_git_url()` enforces public `http(s)` allowlisted hosts (`github.com`, `gitlab.com`, `bitbucket.org`) and blocks `file://` and leading `-` git-option injection.
  - `clone_and_scan_github()` uses `--depth 1 --single-branch -c core.symlinks=false` with `finally: shutil.rmtree(...)` cleanup.
  - `scan_zip_bytes()` enforces Zip-Slip (`..` / absolute path rejection) and Zip-Bomb (`25 MB` / `1,000` files) limits.
  - `redact_secrets()` masks Google/OpenAI/GitHub/AWS keys, private key blocks, and inline secret assignments prior to indexing/LLM calls.

### 3.2 Hybrid Retrieval & Chunking Upgrades ([`src/chunking.py`](src/chunking.py), [`src/retrieval.py`](src/retrieval.py))
- **AST & Line-Range Grounding:** Python AST chunking (`_chunk_python_ast`) + language-aware splitters (`add_start_index=True` + `bisect`) attach exact `start_line`, `end_line`, `language`, `symbol`, and `file_sha256` to every chunk.
- **BM25F + Char N-Gram Lexical Index (`LexicalIndex`):**
  - Field weights: `path` (`3.0×`), `symbol` (`2.5×`), `body` (`1.0×`).
  - Score blend: `65%` BM25F + `20%` word TF-IDF + `15%` `char_wb` (`3–5`) n-gram TF-IDF.
- **Dense Vector Index (`DenseVectorIndex`):** Exact NumPy cosine similarity for `<2,000` chunks (zero Windows `_swigfaiss` DLL initialization overhead/errors) and `faiss.IndexFlatIP` for `>=2,000` chunks, zero `langchain-community` dependency.
- **RRF & Import Graph:** Fuses top `20` dense + `20` lexical candidates via RRF (`rrf_k=60`), adds `1`-hop `build_import_graph` neighbor boost, deduplicates `>50%` overlapping line spans, and caps per-file dominance (`max_per_file=3`).

### 3.3 Quota, Rate-Limit & Failover Budgets ([`src/retrieval.py`](src/retrieval.py), [`src/llm.py`](src/llm.py))
- **Embedding Budget:** `embed_batch_size=15`, `embed_batch_chars=20,000` (~5k tokens/request, safely under Gemini's 30,000 TPM free-tier ceiling), `embed_inter_batch_delay_s=0.5`, `embed_max_retries=2`, `embed_max_total_wait_s=25.0`, and instant fail-fast on `PerDay` / `limit: 0` quota errors.
- **LLM Failover Cascade:** `gemini-2.5-flash` → `gemini-2.5-flash-lite` → `groq` (`llama-3.3-70b-versatile`) → `openrouter` (`meta-llama/llama-3.3-70b-instruct:free`) → `format_extractive_fallback()` (never dead-ends).
- **Dependencies ([`requirements.txt`](requirements.txt)):** `9` lean packages (`openai>=1.0.0` added for Groq/OpenRouter; `python-docx` and `langchain-community` removed; zero PyTorch bloat).

---

## 4. Measured Performance & Caching Benchmarks (v2)

Measured locally on the current workspace (`CodeBase Q&A (v2)`) and the sample repository (`temp_repos/repo_1783588283808_agripredict`):

| Target Repo | Files | Lines | Bytes | Approx. Tokens | Chunks (`1800/200`) | Scan (ms) | Chunk (ms) | Lexical Build (ms) | Query Latency (ms) | Token-Aware Batches | Forced Embed Wait | Cache-Hit Rebuild (ms, 0 API Calls) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CodeBase Q&A (v2)** | `14` | `4,018` | `156,958` | `~39,202` | `134` | `61.14` | `21.25` | `237.10` | `4.28` | `10` | `4.5 s` | `284.31 ms` |
| **agripredict** (`temp_repos/`) | `19` | `3,361` | `121,985` | `~29,229` | `93` | `390.91` | `10.80` | `136.91` | `3.82` | `7` | `3.0 s` | `159.07 ms` |

---

## 5. Before vs. After Comparison (Baseline v1 vs. Improved v2)

### Key Comparison Highlights
- **Indexing & Throttle Wait:** Forced inter-batch embedding wait on `agripredict` dropped from **64.0 s → 3.0 s** (`21.3×` faster via token-aware batching), and `429` retry stalls are now capped at **25.0 s** (with instant `PerDay`/`limit: 0` fast-fail, vs. `250.7 s` observed earlier on `Kush870/GCO-Scanner`).
- **Disk Cache & Instant Lexical Search:** Incremental cache hits rebuild in **159.07 ms** (`agripredict`) and **284.31 ms** (`CodeBase Q&A`) with **0 API calls**; instant **BM25F + Word/Char N-Gram + 1-Hop Import Graph** builds in **136.91 ms** / **237.10 ms** (`3.82 ms` / `4.28 ms` query latency).
- **Codebase & Verification:** Refactored from 1 file (`773` lines, `0` docstrings, `0` tests, max nesting `8`) into 7 modules (`3,048` lines, `64` docstrings, max nesting `4`) plus `4` test files (**`29 passed`** via `python -m pytest -v`), with `100%` (`34/34`) `LANG_MAP` syntax coverage and `4`-tier LLM quota failover + extractive fallback.

| Dimension | Metric | Previous (v1 Baseline `3d1fe8a`) | Current (v2 Improved) | Improvement / Delta |
| :--- | :--- | :--- | :--- | :--- |
| **Architecture** | Code organization | Single-file monolith (`app.py`, `773` lines) | Modular (`app.py` + `5` `src/` modules, `3,048` lines) | Clean separation of concerns |
| **Code Quality** | Peak function nesting depth | `8` (`index_codebase`, `116L`, CC `21`) | `4` (across all `81` functions) | **50% shallower max nesting** |
| **Documentation** | Function/class docstrings | `0` | `64` | Full module & API docstrings |
| **Test Coverage** | Automated `pytest` tests | `0` tests | **`29` tests (`29 passed`)** | Covers edge cases, Zip-Slip, 429s |
| **Chunking** | Splitting & line grounding | Generic char split, no line numbers | Python AST + language splitters, exact `start_line`/`end_line` | Exact `file:Lstart-Lend` citations |
| **Retrieval** | Search algorithm | Either FAISS *or* `langchain-community` TF-IDF | Hybrid RRF (Dense + **BM25F** + Word/Char N-Grams + **1-Hop Import Graph**) | Multi-signal + symbol/path boost |
| **Dependencies** | Deprecation & bloat | `langchain-community` sunset warning; unused `python-docx` | `0` `langchain-community` warnings; lean `9`-pkg [`requirements.txt`](requirements.txt) | Cloud-ready, no PyTorch bloat |
| **Embedding Throttle** | Batching & forced wait (`agripredict`) | `batch_size=5`, `4 s` sleep → `64 s` min wait (`82` chunks) | `batch=15` / `20k chars`, `0.5 s` sleep → **`3.0 s` wait** (`93` chunks) | **21.3× lower forced wait** |
| **429 Resilience** | Worst-case retry hang | Up to `150 s`/batch (`250.7 s` observed on `GCO-Scanner`) | Bounded **`25.0 s` max wait** + instant `PerDay`/`limit: 0` fast-fail | **~10× faster fallback** |
| **Re-Indexing** | Disk cache & incremental updates | None (re-embeds 100% on refresh) | `sha256` manifest + `.npy` vectors (`159–284 ms` cache hit) | **`0` API calls** on unchanged files |
| **LLM Reliability** | Q&A / README quota handling | Single Gemini `2.5-flash` (`invoke()`, no retry, single-turn) | Streaming + **4-tier cascade** (Flash → Lite → Groq → OpenRouter → **Extractive**) + LRU cache + multi-turn | **Zero dead-ends on quota exhaustion** |
| **Code Viewer** | Language coverage & jump-to-line | `12 / 34` extensions (`35.3%`), no line highlight | **`34 / 34` (`100%`)**, clickable scroll & line highlight | Full coverage + visual jump |
| **Security** | Secrets, git & cloud safety | Unscrubbed snippets, temp clone leak, arbitrary local path scan, `.kilo` scanned | `redact_secrets()`, `finally` clone cleanup, URL allowlist, ZIP guards, `CLOUD_MODE`, `.kilo` ignored | Hardened for public deployment |
