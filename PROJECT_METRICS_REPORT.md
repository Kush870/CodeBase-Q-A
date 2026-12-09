# SourceInsight (CodeBase Q&A) — Project Metrics Report

**Generated:** 2026-12-09 | **Repository Head (Pre-Report):** `f5620f7` (`main` == `origin/main`) | **Runtime Observed:** Python `3.14.0`

---

## 1. Executive Summary

### Key Highlights
- **Revert & Recovery Times:** `0` explicit `git revert` commits (all rollbacks were forward fixes). The theme-selector rollback cycle took **10.37 min** (`622 s`, `9acda76` → `f66554a`), while post-migration recovery intervals from `4a10216` ranged from **7.27 min** (first embedding fix `d2d250d`) to **86.93 min** (full exponential backoff + TF-IDF fallback `42b17fc`).
- **Codebase & AST Complexity:** [`app.py`](app.py) is `773` lines (`601` source, `110` blank, `62` comments; module cyclomatic complexity `111`), with `index_codebase` being the main hotspot (`116` lines, complexity `21`, max nesting `8`).
- **Measured Pipeline Benchmarks:** Local scanning + chunking + TF-IDF indexing ran in **45.73 ms** on this repo (`4` files, `41` chunks, excluding `.kilo`) and **180.99 ms** on `temp_repos/repo_1783588283808_agripredict` (`19` files, `82` chunks), compared against a **32 s** / **64 s** minimum Gemini API batch-throttle wait.

| Category | Key Metric | Value |
| :--- | :--- | :--- |
| **Git History** | Total commits / contributors | `25` commits / `1` author (`Kush870`) |
| **Revert & Recovery** | Explicit `git revert` commits | `0` (all rollbacks done as forward fixes) |
| **Feature Rollback Time** | Theme selector added → permanently removed | `10.37 min` (`622 s`, `9acda76` → `f66554a`) |
| **Migration Recovery** | Python migration → 1st fix / full resilience | `7.27 min` (`d2d250d`) / `86.93 min` (`42b17fc`) |
| **Codebase Size** | [`app.py`](app.py) lines (code / blank / comment) | `773` total (`601` / `110` / `62`) |
| **Complexity** | Module / peak function cyclomatic complexity | `111` module / `21` (`index_codebase`) |
| **Local Indexing Speed** | Self-repo scan + split + TF-IDF build | `45.73 ms` (`4` files, `41` chunks) |
| **API Throttle Budget** | Nominal embedding throughput & min wait | `75 req/min` (`32 s` min wait for `41` chunks) |
| **Git Store** | Loose objects / unpacked size | `121` objects / `8.61 MiB` (`0` packs) |

---

## 2. Git Velocity, Revert Time & Recovery Metrics

### 2.1 Repository & Sprint Cadence
Development occurred across two concentrated sprints on `2026-07-09` (Node.js/Express phase) and `2026-07-15` (Documentation + Python/Streamlit/LangChain migration):

| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Total Commits** | `25` | All on `main` |
| **Total Lines Added / Deleted** | `+5,657` / `-4,198` | Net `+1,459` lines |
| **Sprint 1 (`2026-07-09`)** | `10` commits in `67.45 min` | Node.js SPA build, theme iterations, permanent light theme |
| **Sprint 2 (`2026-07-15`)** | `15` commits over `12.65 hr` (`758.83 min`) | Report/gitignore prep, Python rewrite, stabilization, log update |
| **Sprint 2 Python Code Burst** | `10` commits in `94.35 min` | `4a10216` (`15:03:17`) → `fca5119` (`16:37:38`) |
| **Intra-Sprint Commit Interval** | Median `7.42 min` (mean `35.93 min`) | Min `1.68 min`, Max `408.43 min` (overnight/day break excluded) |

### 2.2 Revert Time & Time-to-Recovery (MTTR) Analysis
No `git revert` commands exist in the commit history (`0` explicit reverts). Instead, unwanted features and post-migration runtime failures were resolved via forward-fix commits. Measured intervals between introduction and resolution:

| Event / Incident | Start Commit | Resolution Commit | Elapsed Time | Churn |
| :--- | :--- | :--- | :--- | :--- |
| **Theme default flip #1** (Slate → Nord Frost) | `9acda76` (`14:30:02`) | `12707f7` (`14:31:43`) | **1.68 min** (`101 s`) | `+12/-12` (1 file) |
| **Theme default flip #2** (Nord Frost → One Dark) | `12707f7` (`14:31:43`) | `2c90bb5` (`14:34:09`) | **2.43 min** (`146 s`) | `+12/-12` (1 file) |
| **Full feature rollback** (Theme selector → removed) | `9acda76` (`14:30:02`) | `f66554a` (`14:40:24`) | **10.37 min** (`622 s`) | `+29/-162` (4 files) |
| **1st embedding model fix** (`embedding-001`) | `4a10216` (`15:03:17`) | `d2d250d` (`15:10:33`) | **7.27 min** (`436 s`) | `+1/-1` (1 file) |
| **Working embedding model** (`gemini-embedding-001`) | `4a10216` (`15:03:17`) | `a025a09` (`15:24:19`) | **21.03 min** (`1,262 s`) | `+1/-1` (1 file) |
| **Deprecated `.predict()` → `.invoke()` fix** | `4a10216` (`15:03:17`) | `41daa6b` (`15:29:20`) | **26.05 min** (`1,563 s`) | `+4/-2` (1 file) |
| **UI API & dark-mode CSS fix** (`rows=` → `height=`) | `4a10216` (`15:03:17`) | `67e48aa` (`15:39:32`) | **36.25 min** (`2,175 s`) | `+14/-4` (1 file) |
| **Initial 429 rate-limit batching fix** | `4a10216` (`15:03:17`) | `ea09f69` (`15:47:49`) | **44.53 min** (`2,672 s`) | `+27/-2` (1 file) |
| **Resilient backoff + TF-IDF fallback** | `4a10216` (`15:03:17`) | `42b17fc` (`16:30:13`) | **86.93 min** (`5,216 s`) | `+80/-30` (2 files) |
| **Batching → backoff + TF-IDF upgrade** | `ea09f69` (`15:47:49`) | `42b17fc` (`16:30:13`) | **42.40 min** (`2,544 s`) | `+80/-30` (2 files) |

### 2.3 Rollback Blast Radius & Working-Tree State
- **Single-File Containment:** All `9` post-migration code commits touch only `app.py` (plus `requirements.txt` in `42b17fc` and `.gitignore`/`.streamlit/config.toml` in `fca5119`), keeping individual commit rollback blast radius very low (`1–2` files, `1–91` lines).
- **Architectural Migration Pivot (`4a10216`):** Rewriting from Node.js/Express to Python/Streamlit generated `+585 / -3,566` lines across `11` files (`73.3%` of all deletions in repo history).

---

## 3. Codebase Size, Structure & AST Complexity

### 3.1 File & Structural Breakdown ([`app.py`](app.py))
| Metric | Count | Share / Notes |
| :--- | :--- | :--- |
| **Total Lines** | `773` | `34,025` bytes |
| **Executable / Source Lines** | `601` | `77.7%` (includes embedded HTML/CSS/JS string literals) |
| **Blank Lines** | `110` | `14.2%` |
| **Comment Lines (`#`)** | `62` | `8.0%` (`0` function docstrings) |
| **Embedded CSS** | `95` lines | `<style>` block ([`app.py#L29-L124`](app.py#L29-L124)) |
| **Embedded JavaScript** | `73` lines | Split-pane `MutationObserver` resizer ([`app.py#L482-L555`](app.py#L482-L555)) |
| **Streamlit API Calls (`st.*`)** | `133` | Across sidebar + 2 tabs |
| **Session State Keys** | `10` | `active_file`, `chat_history`, `indexed_files`, `indexing_warning`, `readme_draft`, `repo_name`, `retriever_type`, `stats`, `tfidf_retriever`, `vector_store` |
| **Error-Handling Blocks** | `7` `try` / `7` `except` | Covers file reading, git clone, batch embedding, fallback, Q&A, README draft |
| **LLM Prompt Templates** | `2` | Q&A prompt + README section prompt |
| **Configured Models** | `2` | `models/gemini-embedding-001` (embeddings), `gemini-2.5-flash` (×2, Q&A + README) |

### 3.2 Function-Level AST Complexity
Module-level total cyclomatic complexity is **`111`** (`5` functions + top-level Streamlit UI script):

| Function | Lines | SLOC | Cyclomatic Complexity | Max Nesting Depth | Arguments | Assessment |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [`index_codebase`](app.py#L275-L390) | `275–390` | `116` | **21** | **8** | `3` | High complexity — mixes repo ingestion, chunking, retry/backoff loop, TF-IDF fallback, and UI progress updates |
| [`scan_directory`](app.py#L175-L217) | `175–217` | `43` | **12** | **5** | `1` | Moderate complexity — recursive walk, filter rules, size/binary checks |
| [`render_tree`](app.py#L231-L251) | `231–251` | `21` | **10** | **2** | `2` | Moderate — recursive `st.expander` + `st.button` tree rendering |
| [`build_tree_dict`](app.py#L219-L229) | `219–229` | `11` | `4` | `3` | `1` | Low complexity |
| [`clone_and_scan_github`](app.py#L253-L273) | `253–273` | `21` | `3` | `1` | `1` | Low complexity |

### 3.3 Scanner & Viewer Configuration Coverage
- **Ignored Directories (`18`):** `.git`, `node_modules`, `dist`, `build`, `.next`, `.nuxt`, `out`, `target`, `bin`, `obj`, `.idea`, `.vscode`, `.gemini`, `venv`, `.venv`, `env`, `temp_repos`, `__pycache__` *(Note: `.kilo` is not in `IGNORED_DIRS`)*.
- **Ignored Files (`8`):** Lockfiles (`package-lock.json`, `yarn.lock`, `pnpm-lock.yaml`, `Cargo.lock`, `poetry.lock`), OS artifacts (`.DS_Store`, `thumbs.db`), `internship_report.docx`.
- **Allowed Extensions (`34` + `5` exact filenames):** Code Viewer [`lang_map`](app.py#L673-L680) maps **`12` of `34` (`35.3%`)** extensions explicitly; the remaining **`22` (`64.7%`)**, including `.java`, `.cpp`, `.c`, `.go`, `.rs`, `.sql`, `.sh`, `.rb`, `.php`, fall back to `'plaintext'`.

---

## 4. Measured Runtime, Indexing & API Quota Metrics

### 4.1 Local Pipeline Benchmark (Measured In-Memory)
Measured locally using `app.py`'s exact `scan_directory` rules (with `.kilo` additionally excluded for self-scan), `RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)`, and `TFIDFRetriever(k=5)`:

| Target Repository | Files | Lines | Bytes | Approx. Tokens (`chars/4`) | Chunks | Scan Time | Split Time | TF-IDF Build | TF-IDF Query |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CodeBase Q&A** (self, excl. `.kilo`) | `4` | `1,135` | `52,141` | `~13,027` | `41` | `1.63 ms` | `2.40 ms` | `41.70 ms` | `79.26 ms` |
| **agripredict** (`temp_repos/` sample) | `19` | `3,361` | `121,985` | `~29,229` | `82` | `171.78 ms` | `1.21 ms` | `8.00 ms` | `1.00 ms` |

> [!NOTE]
> Cold import/setup overhead for Python + LangChain + scikit-learn during the first query accounted for the higher `TF-IDF Build`/`Query` times on the first run (`41.70 ms` / `79.26 ms`); warm execution on the second repository (`82` chunks) completed TF-IDF indexing in `8.00 ms` and querying in `1.00 ms`.

### 4.2 Gemini API Rate-Limit & Latency Model (Derived from `app.py`)
| Parameter | Configured Value | Impact / Budget |
| :--- | :--- | :--- |
| **Per-File Size Cap** | `150 KB` (`153,600 B`) | Skips oversized/minified files before chunking |
| **Chunk Size / Overlap** | `2,000` / `200` chars | `~500` tokens/chunk max |
| **Embedding Batch Size** | `5` chunks/request | `9` batches (self-repo) / `17` batches (`agripredict`) |
| **Inter-Batch Throttle** | `4 s` sleep | Nominal rate `75 req/min` (under `100 req/min` free-tier cap) |
| **Min Forced Indexing Wait** | `(batches - 1) * 4 s` | `32 s` (self-repo, 41 chunks) / `64 s` (`agripredict`, 82 chunks) |
| **Retry Backoff Ceiling** | `5` attempts (`10s, 20s, 40s, 80s`) | Up to `150 s` (`2.5 min`) wait per failing batch (or higher if server `retry in Xs` exceeds backoff) before falling back to TF-IDF |
| **Retrieval Top-K** | `k = 5` | Caps retrieved code context at `~10,000` chars (`~2,500` tokens) + full file tree list |

---

## 5. Workspace Footprint, Dependencies & Technical Debt

### 5.1 Workspace & Dependency Inventory
| Asset | Size / Version | Status |
| :--- | :--- | :--- |
| `SourceInsight Local & Cloud-Integrated Codebase Q&A Analyzer.pptx` | `7,916,971 B` (`7.55 MiB`) | Tracked in baseline |
| `Kush Report for CodeBase Q&A Submission.pdf` | `1,103,575 B` (`1.05 MiB`) | Tracked in baseline |
| `app.py` | `34,025 B` (`33.23 KiB`) | Tracked |
| `prompts.txt` | `17,738 B` (`17.32 KiB`) | Tracked (listed in `.gitignore`, committed at `f5620f7`) |
| `.streamlit/config.toml` | `185 B` | Tracked |
| `requirements.txt` | `202 B` (`9` packages) | Tracked (`python-docx>=1.1.0` unused by `app.py`) |
| `.env` | `138 B` (`GEMINI_API_KEY`, `PORT`) | Ignored (`PORT` is leftover from Node.js era) |

- **Installed Runtime Packages (`requirements.txt` check):** `streamlit 1.59.2`, `langchain 1.3.13`, `langchain-community 0.4.2`, `langchain-google-genai 4.2.7`, `langchain-text-splitters 1.1.2`, `faiss-cpu 1.14.3`, `scikit-learn 1.8.0`, `python-dotenv 1.2.2`, `python-docx 1.2.0`.
- **Runtime Deprecation Warning Observed:** `langchain-community` emitted a sunset/deprecation warning during TF-IDF retriever import (`langchain-community` is no longer actively maintained).

### 5.2 Key Engineering Risks & Improvement Opportunities
1. **Self-Scan Worktree Contamination:** `.kilo` is not in `IGNORED_DIRS`, so indexing the project root scans `.kilo/worktrees/enchanting-bar` and duplicates files.
2. **Temp Directory Leak on GitHub Clone:** `clone_and_scan_github` cleans up `temp_dir` only inside `except`, leaving cloned directories in OS temp storage after successful scans.
3. **LLM Q&A / README Resilience & Cloud Secrets:** Embedding calls have 5-attempt exponential backoff, but `ChatGoogleGenerativeAI.invoke()` calls have no `429` retry handling; `GEMINI_API_KEY` reads only `os.getenv` without a `st.secrets` fallback for Streamlit Cloud.
4. **Dead / Unsurfaced State:** `st.session_state.indexing_warning` is initialized ([`app.py#L169-L170`](app.py#L169-L170)) but never used, and `retriever_type` (`semantic` vs `keyword`) is omitted from the persistent sidebar status card.
5. **Line-Range Grounding Gap:** Chunks omit start/end line metadata, and `st.code` does not highlight or scroll to specific lines when clicking referenced files.
