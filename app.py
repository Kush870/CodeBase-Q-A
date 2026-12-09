"""SourceInsight v2 — Lightweight Cloud-Ready Hybrid RAG Codebase Q&A Workspace."""

from __future__ import annotations

import html
import os
import time

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from src.config import DEFAULT_CONFIG, is_cloud_mode, load_provider_keys
from src.ingestion import (
    IndexedFile,
    clone_and_scan_github,
    compute_repo_fingerprint,
    scan_directory,
    scan_zip_bytes,
)
from src.llm import (
    CitationRef,
    ResponseCache,
    build_provider_cascade,
    build_qa_prompt,
    contextualize_query,
    extract_validated_citations,
    generate_readme_section,
    stream_cascade_answer,
)
from src.retrieval import (
    IndexBuildReport,
    build_hybrid_index,
    clear_all_caches,
    is_local_dense_available,
)

load_dotenv()

st.set_page_config(
    page_title="SourceInsight - Codebase Q&A Workspace",
    page_icon="🧩",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    :root {
        --bg-primary: #ffffff;
        --bg-secondary: #f6f8fa;
        --bg-tertiary: #eaeef2;
        --accent-teal: #1a7f37;
        --accent-cyan: #0969da;
        --text-main: #24292f;
        --text-muted: #57606a;
        --text-dim: #8c959f;
        --border-color: #d0d7de;
    }

    .stApp {
        background-color: var(--bg-primary) !important;
        color: var(--text-main) !important;
    }

    .stApp [data-testid="stMarkdownContainer"] {
        color: var(--text-main) !important;
    }

    .status-card {
        padding: 10px 14px;
        border-radius: 6px;
        font-size: 0.82rem;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 8px;
        border: 1px solid var(--border-color);
    }
    .status-success {
        background-color: #dafbe1;
        color: #1a7f37;
        border-color: #a2e9b1;
    }
    .status-warning {
        background-color: #fff8c5;
        color: #9a6700;
        border-color: #f8e3a1;
    }
    .indicator-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        display: inline-block;
        flex-shrink: 0;
    }
    .dot-success { background-color: #1a7f37; }
    .dot-warning { background-color: #bf8700; }

    div[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
        background-color: transparent !important;
        border: none !important;
        color: var(--text-main) !important;
        text-align: left !important;
        justify-content: flex-start !important;
        padding: 4px 8px !important;
        font-size: 0.8rem !important;
        font-family: monospace !important;
        box-shadow: none !important;
        margin-bottom: 2px !important;
    }
    div[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
        background-color: var(--bg-secondary) !important;
        color: var(--accent-cyan) !important;
    }

    pre code {
        font-family: 'Fira Code', monospace !important;
        font-size: 0.8rem !important;
    }
</style>
""",
    unsafe_allow_html=True,
)


def _init_session_state() -> None:
    defaults = {
        "indexed_files": [],
        "hybrid_retriever": None,
        "index_report": None,
        "chat_history": [],
        "stats": {"total_files": 0, "total_lines": 0, "total_bytes": 0},
        "repo_name": "",
        "repo_fingerprint": "",
        "active_file": None,
        "active_line_range": None,
        "readme_draft": "",
        "indexing_warning": None,
        "commit_sha": "",
        "response_cache": ResponseCache(max_entries=128),
        "byok_gemini": "",
        "byok_groq": "",
        "byok_openrouter": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


_init_session_state()


@st.cache_data(show_spinner=False)
def build_tree_dict(paths_tuple: tuple[str, ...]) -> dict:
    tree: dict = {"files": [], "dirs": {}}
    for path in paths_tuple:
        path_parts = path.split("/")
        current_node = tree
        for part in path_parts[:-1]:
            if part not in current_node["dirs"]:
                current_node["dirs"][part] = {"files": [], "dirs": {}}
            current_node = current_node["dirs"][part]
        current_node["files"].append(path_parts[-1])
    return tree


def render_tree(node: dict, current_path: str = "") -> None:
    for file in sorted(node["files"]):
        rel_file_path = f"{current_path}/{file}" if current_path else file
        is_active = st.session_state.active_file == rel_file_path
        label = f"👉 📄 {file}" if is_active else f"📄 {file}"
        if st.button(label, key=f"tree-file-{rel_file_path}", use_container_width=True):
            st.session_state.active_file = rel_file_path
            st.session_state.active_line_range = None
            st.rerun()

    for dir_name, sub_node in sorted(node["dirs"].items()):
        rel_dir_path = f"{current_path}/{dir_name}" if current_path else dir_name
        is_expanded = False
        if st.session_state.active_file:
            is_expanded = (
                st.session_state.active_file.startswith(rel_dir_path + "/")
                or st.session_state.active_file == rel_dir_path
            )
        with st.expander(f"📁 {dir_name}", expanded=is_expanded):
            render_tree(sub_node, rel_dir_path)


def render_highlighted_code_html(content: str, start_line: int, end_line: int) -> None:
    """Render an HTML line-numbered code viewer that highlights and scrolls to [start_line, end_line]."""
    lines = content.splitlines()
    rows: list[str] = []
    for idx, line in enumerate(lines, start=1):
        is_hl = start_line <= idx <= end_line
        row_cls = "line-row line-highlight" if is_hl else "line-row"
        row_id = ' id="target-line"' if idx == start_line else ""
        escaped = html.escape(line) or " "
        rows.append(
            f'<div class="{row_cls}"{row_id}>'
            f'<span class="ln">{idx}</span>'
            f'<span class="lc">{escaped}</span>'
            f"</div>"
        )

    doc_html = f"""<!DOCTYPE html>
<html>
<head>
<style>
  body {{
    margin: 0;
    padding: 0;
    background: #ffffff;
    color: #24292f;
    font-family: 'Fira Code', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12.5px;
    line-height: 1.5;
  }}
  .code-wrap {{
    border: 1px solid #d0d7de;
    border-radius: 6px;
    overflow: auto;
    height: 540px;
    background: #ffffff;
  }}
  .line-row {{
    display: flex;
    padding: 0 10px 0 0;
    white-space: pre;
  }}
  .line-highlight {{
    background-color: #ddf4ff;
    border-left: 3px solid #0969da;
  }}
  .ln {{
    width: 48px;
    min-width: 48px;
    text-align: right;
    padding-right: 12px;
    color: #8c959f;
    user-select: none;
    border-right: 1px solid #eaeef2;
    margin-right: 12px;
  }}
  .line-highlight .ln {{
    color: #0969da;
    font-weight: 600;
  }}
  .lc {{
    flex: 1;
  }}
</style>
</head>
<body>
  <div class="code-wrap" id="wrap">{''.join(rows)}</div>
  <script>
    const target = document.getElementById('target-line');
    if (target) {{
      target.scrollIntoView({{ block: 'center', behavior: 'smooth' }});
    }}
  </script>
</body>
</html>"""
    components.html(doc_html, height=555, scrolling=False)


def run_indexing_pipeline(
    target_path: str,
    repo_type: str,
    uploaded_zip,
    gemini_key: str | None,
    embedding_mode: str,
    use_cache: bool,
) -> None:
    if repo_type in {"local", "github"} and (not target_path or not target_path.strip()):
        st.error("Please enter a valid folder path or GitHub repository URL.")
        return
    if repo_type == "zip" and uploaded_zip is None:
        st.error("Please upload a .zip repository archive.")
        return

    with st.spinner("Scanning repository and building search index..."):
        try:
            commit_sha = ""
            if repo_type == "github":
                files, name, commit_sha = clone_and_scan_github(target_path)
                repo_key = f"github:{name}"
            elif repo_type == "zip":
                files = scan_zip_bytes(uploaded_zip.getvalue())
                name = uploaded_zip.name
                repo_key = f"zip:{name}"
            else:
                abs_path = os.path.abspath(target_path.strip())
                name = os.path.basename(abs_path) or abs_path
                files = scan_directory(abs_path)
                repo_key = f"local:{abs_path}"

            if not files:
                st.error("No indexable code files found.")
                return

            progress_bar = st.progress(0.0, text="Preparing index...")

            def _on_progress(frac: float, msg: str) -> None:
                progress_bar.progress(max(0.0, min(1.0, frac)), text=msg)

            report: IndexBuildReport = build_hybrid_index(
                files=files,
                repo_key=repo_key,
                embedding_mode=embedding_mode,
                api_key=gemini_key,
                use_cache=use_cache,
                config=DEFAULT_CONFIG,
                progress_cb=_on_progress,
            )
            progress_bar.empty()

            st.session_state.indexed_files = files
            st.session_state.hybrid_retriever = report.retriever
            st.session_state.index_report = report
            st.session_state.repo_name = name
            st.session_state.repo_fingerprint = compute_repo_fingerprint(files)
            st.session_state.commit_sha = commit_sha
            st.session_state.stats = {
                "total_files": len(files),
                "total_lines": sum(f.lines for f in files),
                "total_bytes": sum(f.size for f in files),
            }
            st.session_state.chat_history = []
            st.session_state.active_file = files[0].path
            st.session_state.active_line_range = None
            st.session_state.indexing_warning = report.warning

            st.success(
                f"Indexed {name} ({len(files)} files, {report.total_chunks} chunks) in "
                f"{report.build_ms:.0f} ms — Mode: {report.retriever_mode} ({report.cache_status})"
            )
        except Exception as exc:
            st.error(f"Failed to index codebase: {exc}")


# --------------------------------------------------------------------------
# SIDEBAR (KEYS, PROVIDER CASCADE & INDEXING)
# --------------------------------------------------------------------------
env_keys = load_provider_keys()
cloud_mode = is_cloud_mode()

with st.sidebar:
    st.markdown(
        '<div class="logo"><h2>SourceInsight</h2>'
        '<p style="font-size:0.75rem; color:#57606a;">Lightweight Hybrid RAG Codebase Q&A</p></div>',
        unsafe_allow_html=True,
    )

    with st.expander("API Keys (Session BYOK)", expanded=False):
        st.caption("Optional: override server keys for this session only (never saved to disk).")
        st.session_state.byok_gemini = st.text_input(
            "Gemini API Key", value=st.session_state.byok_gemini, type="password"
        )
        st.session_state.byok_groq = st.text_input(
            "Groq API Key", value=st.session_state.byok_groq, type="password"
        )
        st.session_state.byok_openrouter = st.text_input(
            "OpenRouter API Key", value=st.session_state.byok_openrouter, type="password"
        )

    active_keys = {
        "gemini": st.session_state.byok_gemini.strip() or env_keys.get("gemini"),
        "groq": st.session_state.byok_groq.strip() or env_keys.get("groq"),
        "openrouter": st.session_state.byok_openrouter.strip() or env_keys.get("openrouter"),
    }
    configured_names = [k.title() for k, v in active_keys.items() if v]

    if configured_names:
        st.markdown(
            f'<div class="status-card status-success">'
            f'<span class="indicator-dot dot-success"></span>'
            f'<span><strong>Providers Ready:</strong> {", ".join(configured_names)} (+ Extractive Fallback)</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="status-card status-warning">'
            '<span class="indicator-dot dot-warning"></span>'
            '<span><strong>Offline Search Mode:</strong> No API keys detected. BM25F indexing &amp; '
            "extractive code search work; add a Gemini/Groq/OpenRouter key for AI summaries.</span>"
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown("### Index Repository")
    repo_options = ["github", "zip"] if cloud_mode else ["local", "github", "zip"]
    repo_labels = {
        "local": "Local Folder",
        "github": "GitHub Repository URL",
        "zip": "Upload ZIP Archive",
    }
    repo_type = st.radio(
        "Repository Source",
        options=repo_options,
        format_func=lambda x: repo_labels[x],
    )

    repo_path = ""
    uploaded_zip = None
    if repo_type == "local":
        repo_path = st.text_input("Local Absolute Path", placeholder="e.g. C:\\Users\\dell\\Documents\\project")
    elif repo_type == "github":
        repo_path = st.text_input("GitHub URL", placeholder="e.g. https://github.com/owner/repo")
    else:
        uploaded_zip = st.file_uploader("Upload Repository (.zip)", type=["zip"])

    mode_options = ["lexical_only", "auto"]
    mode_labels = {
        "lexical_only": "Instant Zero-Quota: BM25F + Char N-Gram",
        "auto": "Hybrid: Gemini Embeddings + BM25F",
    }
    if is_local_dense_available():
        mode_options.append("local_dense")
        mode_labels["local_dense"] = "Offline Dense: SentenceTransformers + BM25F"

    embedding_mode = st.selectbox(
        "Retrieval Index Mode",
        options=mode_options,
        index=0,
        format_func=lambda m: mode_labels[m],
    )

    preferred_provider = st.selectbox(
        "LLM Failover Preference",
        options=["auto", "gemini", "groq", "openrouter"],
        format_func=lambda p: {
            "auto": "Auto Cascade (Gemini Flash -> Lite -> Groq -> OpenRouter)",
            "gemini": "Prefer Gemini (2.5-Flash -> 2.5-Flash-Lite)",
            "groq": "Prefer Groq (Llama 3.3 70B)",
            "openrouter": "Prefer OpenRouter (Free Tier)",
        }[p],
    )
    use_cache = st.checkbox("Use Incremental Disk Cache", value=True)

    c_idx, c_clr = st.columns([3, 2])
    if c_idx.button("Index Codebase", type="primary", use_container_width=True):
        run_indexing_pipeline(
            repo_path,
            repo_type,
            uploaded_zip,
            active_keys.get("gemini"),
            embedding_mode,
            use_cache,
        )
    if c_clr.button("Clear Cache", use_container_width=True):
        clear_all_caches(DEFAULT_CONFIG.cache_dir)
        st.session_state.response_cache.clear()
        st.toast("Disk embedding and response caches cleared.")

    if st.session_state.indexed_files:
        st.markdown("---")
        st.markdown("### Current Index Status")
        repo_label = f"`{st.session_state.repo_name}`"
        if st.session_state.commit_sha:
            repo_label += f" (`{st.session_state.commit_sha}`)"
        st.markdown(f"**Indexed Repo**: {repo_label}")

        c1, c2, c3 = st.columns(3)
        c1.metric("Files", st.session_state.stats["total_files"])
        c2.metric("Lines", f"{st.session_state.stats['total_lines']:,}")
        kb_size = st.session_state.stats["total_bytes"] / 1024
        c3.metric("Size", f"{kb_size:.1f} KB" if kb_size < 1024 else f"{kb_size / 1024:.2f} MB")

        report: IndexBuildReport | None = st.session_state.index_report
        if report is not None:
            st.caption(
                f"Mode: **{report.retriever_mode}** • Cache: **{report.cache_status}** "
                f"({report.chunks_reused} reused / {report.chunks_embedded} embedded) • {report.build_ms:.0f} ms"
            )
        if st.session_state.indexing_warning:
            st.warning(st.session_state.indexing_warning)

        st.markdown("---")
        st.markdown("### Codebase Files")
        file_paths = [f.path for f in st.session_state.indexed_files]
        search_query = st.text_input("Filter files...", placeholder="Type to filter files list...")
        filtered_paths = (
            [p for p in file_paths if search_query.lower() in p.lower()] if search_query else file_paths
        )
        if filtered_paths:
            tree_dict = build_tree_dict(tuple(filtered_paths))
            render_tree(tree_dict)
        else:
            st.caption("No matching files found.")


# --------------------------------------------------------------------------
# MAIN WORKSPACE TABS
# --------------------------------------------------------------------------
candidates = build_provider_cascade(active_keys, preferred_provider=preferred_provider, config=DEFAULT_CONFIG)
tab1, tab2 = st.tabs(["💬 Code Q&A Workspace", "📝 README Draft Workspace"])

with tab1:
    if not st.session_state.indexed_files:
        st.info("👈 Select a repository source in the sidebar and click **Index Codebase** to begin.")
    else:
        col_chat, col_code = st.columns([1, 1])

        components.html(
            """
<script>
    const doc = window.parent.document;
    function setupDragPane() {
        const blocks = doc.querySelectorAll('[data-testid="stHorizontalBlock"]');
        blocks.forEach(block => {
            if (block.children.length === 2 && !block.querySelector('.custom-resizer-bar')) {
                const leftCol = block.children[0];
                const rightCol = block.children[1];
                const resizer = doc.createElement('div');
                resizer.className = 'custom-resizer-bar';
                resizer.style.width = '8px';
                resizer.style.cursor = 'col-resize';
                resizer.style.backgroundColor = '#eaeef2';
                resizer.style.margin = '0 6px';
                resizer.style.borderRadius = '4px';
                resizer.style.flexShrink = '0';
                resizer.style.alignSelf = 'stretch';
                resizer.style.transition = 'background-color 0.2s';

                resizer.addEventListener('mouseover', () => resizer.style.backgroundColor = '#0969da');
                resizer.addEventListener('mouseout', () => resizer.style.backgroundColor = '#eaeef2');
                block.insertBefore(resizer, rightCol);

                leftCol.style.flex = 'none';
                rightCol.style.flex = '1';

                const savedWidth = localStorage.getItem('streamlit_left_col_width');
                leftCol.style.width = savedWidth ? savedWidth + 'px' : '55%';

                let isDragging = false;
                resizer.addEventListener('mousedown', function(e) {
                    isDragging = true;
                    doc.body.style.cursor = 'col-resize';
                    doc.body.style.userSelect = 'none';
                    e.preventDefault();
                });
                doc.addEventListener('mousemove', function(e) {
                    if (!isDragging) return;
                    const blockRect = block.getBoundingClientRect();
                    const newWidth = e.clientX - blockRect.left;
                    if (newWidth > 250 && newWidth < (blockRect.width - 250)) {
                        leftCol.style.width = newWidth + 'px';
                        localStorage.setItem('streamlit_left_col_width', newWidth);
                    }
                });
                doc.addEventListener('mouseup', function() {
                    if (isDragging) {
                        isDragging = false;
                        doc.body.style.cursor = '';
                        doc.body.style.userSelect = '';
                    }
                });
            }
        });
    }
    setupDragPane();
    const observer = new MutationObserver(setupDragPane);
    observer.observe(doc.body, { childList: true, subtree: true });
</script>
""",
            height=0,
            width=0,
        )

        with col_chat:
            st.markdown("### Explain & Search Your Code")
            chat_container = st.container(height=450)
            with chat_container:
                if not st.session_state.chat_history:
                    st.markdown(
                        """
                        <div style="text-align: center; padding: 40px; color: var(--text-muted);">
                            <h4>Welcome to SourceInsight Chat!</h4>
                            <p>BM25F + char n-gram + import-graph retrieval with multi-provider failover and line-level citations.</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    for idx_msg, msg in enumerate(st.session_state.chat_history):
                        with st.chat_message(msg["role"]):
                            st.markdown(msg["content"])
                            if msg["role"] == "assistant":
                                if msg.get("telemetry"):
                                    st.caption(msg["telemetry"])
                                refs: list[CitationRef] = msg.get("references", [])
                                if refs:
                                    st.markdown("**Referenced Locations:**")
                                    ref_cols = st.columns(min(len(refs), 3))
                                    for idx_ref, ref in enumerate(refs):
                                        col_target = ref_cols[idx_ref % len(ref_cols)]
                                        btn_key = f"chat-ref-{idx_msg}-{idx_ref}-{ref.label}"
                                        if col_target.button(ref.label, key=btn_key, use_container_width=True):
                                            st.session_state.active_file = ref.path
                                            st.session_state.active_line_range = (
                                                (ref.start_line, ref.end_line)
                                                if ref.start_line >= 1
                                                else None
                                            )
                                            st.rerun()

            st.caption("Suggested Questions:")
            s_cols = st.columns(4)
            suggestions = [
                "Where is the entry point?",
                "List all API endpoints",
                "How is config loaded?",
                "Explain error handling",
            ]
            clicked_query = None
            for idx, sug in enumerate(suggestions):
                if s_cols[idx].button(sug, key=f"sug-{idx}", use_container_width=True):
                    clicked_query = sug

            user_query = st.chat_input("Ask a question about the codebase...")
            if clicked_query:
                user_query = clicked_query

            if user_query:
                if st.session_state.hybrid_retriever is None:
                    st.error("No search index available. Please re-index the codebase.")
                else:
                    prior_history = list(st.session_state.chat_history)
                    st.session_state.chat_history.append({"role": "user", "content": user_query})

                    try:
                        search_query = contextualize_query(user_query, prior_history)
                        retrieval_res = st.session_state.hybrid_retriever.search(
                            search_query,
                            candidate_k=DEFAULT_CONFIG.candidate_k,
                            final_k=DEFAULT_CONFIG.final_k,
                        )

                        cache_obj: ResponseCache = st.session_state.response_cache
                        history_tag = str(len(prior_history)) if prior_history else "0"
                        cache_key = ResponseCache.make_key(
                            st.session_state.repo_fingerprint,
                            f"qa:{preferred_provider}:{history_tag}",
                            search_query,
                        )
                        cached_hit = cache_obj.get(cache_key)

                        with chat_container:
                            with st.chat_message("user"):
                                st.markdown(user_query)
                            with st.chat_message("assistant"):
                                t_gen0 = time.perf_counter()
                                if cached_hit is not None:
                                    response_text, cached_provider = cached_hit
                                    st.markdown(response_text)
                                    provider_label = f"cache-hit ({cached_provider})"
                                else:
                                    prompt = build_qa_prompt(
                                        user_query=user_query,
                                        retrieved_docs=retrieval_res.documents,
                                        files=st.session_state.indexed_files,
                                        chat_history=prior_history,
                                        max_history_turns=DEFAULT_CONFIG.max_history_turns,
                                    )
                                    token_stream, stream_meta = stream_cascade_answer(
                                        prompt=prompt,
                                        candidates=candidates,
                                        retrieval_result=retrieval_res,
                                        user_query=user_query,
                                    )
                                    response_text = str(st.write_stream(token_stream))
                                    provider_label = stream_meta.get("provider", "unknown")
                                    if provider_label != "extractive-fallback" and response_text.strip():
                                        cache_obj.put(cache_key, response_text, provider_label)
                                gen_ms = (time.perf_counter() - t_gen0) * 1000.0

                        valid_paths = {f.path for f in st.session_state.indexed_files}
                        citations = extract_validated_citations(
                            response_text=response_text,
                            retrieved_docs=retrieval_res.documents,
                            valid_paths=valid_paths,
                        )
                        telemetry_line = (
                            f"Retrieval: {retrieval_res.latency_ms:.1f} ms ({retrieval_res.mode}, "
                            f"{retrieval_res.dense_hits} dense / {retrieval_res.lexical_hits} lexical) "
                            f"• Provider: {provider_label} • {gen_ms:.0f} ms"
                        )
                        st.session_state.chat_history.append(
                            {
                                "role": "assistant",
                                "content": response_text,
                                "references": citations,
                                "telemetry": telemetry_line,
                            }
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Error executing retrieval/generation query: {exc}")

        with col_code:
            st.markdown("### Code Viewer")
            if st.session_state.active_file:
                active_path = st.session_state.active_file
                file_obj: IndexedFile | None = next(
                    (f for f in st.session_state.indexed_files if f.path == active_path),
                    None,
                )
                if file_obj is not None:
                    line_range = st.session_state.active_line_range
                    header_col, action_col = st.columns([4, 1])
                    if line_range:
                        s_l, e_l = line_range
                        header_col.markdown(
                            f"📄 **Viewing**: `{active_path}` ({file_obj.lines} lines) — "
                            f"**Highlighted L{s_l}–L{e_l}**"
                        )
                        if action_col.button("Full Syntax View", use_container_width=True):
                            st.session_state.active_line_range = None
                            st.rerun()
                        render_highlighted_code_html(file_obj.content, s_l, e_l)
                    else:
                        header_col.markdown(f"📄 **Viewing**: `{active_path}` ({file_obj.lines} lines)")
                        st.code(file_obj.content, language=file_obj.language, line_numbers=True)
                else:
                    st.caption("File not found in current index directory.")
            else:
                st.info("Select a file from the sidebar browser or click citation badges in chat to inspect code.")


with tab2:
    if not st.session_state.indexed_files:
        st.info("👈 Please index a repository first to activate the README generator.")
    else:
        st.markdown("## Draft a README Section")
        st.caption("Generates grounded Markdown sections using RAG retrieval, project manifests, and provider failover.")

        col_params, col_preview = st.columns([1, 1])
        with col_params:
            readme_section = st.selectbox(
                "README Section to Draft",
                options=[
                    "Complete README Overview",
                    "Installation & Setup",
                    "Architecture & Folder Layout",
                    "Usage Guide",
                    "API Reference",
                    "Configuration & Env Settings",
                ],
            )
            readme_instructions = st.text_area(
                "Special Instructions (Optional)",
                placeholder="e.g. Include Docker parameters, highlight CLI commands, or target contributors...",
                height=100,
            )
            if st.button("Draft README Section", use_container_width=True):
                if not candidates:
                    st.error("Add at least one API key (Gemini, Groq, or OpenRouter) to draft README sections.")
                else:
                    with st.spinner("Retrieving grounded context and drafting section..."):
                        try:
                            draft, used_label = generate_readme_section(
                                llm=None,
                                section=readme_section,
                                instructions=readme_instructions,
                                files=st.session_state.indexed_files,
                                retriever=st.session_state.hybrid_retriever,
                                config=DEFAULT_CONFIG,
                                candidates=candidates,
                                cache=st.session_state.response_cache,
                                repo_fingerprint=st.session_state.repo_fingerprint,
                            )
                            st.session_state.readme_draft = draft
                            st.success(f"Draft generated via {used_label}!")
                        except Exception as exc:
                            st.error(f"Failed to generate draft: {exc}")

        with col_preview:
            st.markdown("### Draft Preview")
            if st.session_state.readme_draft:
                st.text_area("Markdown Code", value=st.session_state.readme_draft, height=350)
                st.download_button(
                    "Download README.md",
                    data=st.session_state.readme_draft,
                    file_name="README.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
                with st.expander("Rendered Preview", expanded=True):
                    st.markdown(st.session_state.readme_draft)
            else:
                st.caption("No draft generated yet. Configure settings on the left and click Draft.")
