"""DocuCite-RAG — Private Arabic & English Document Q&A Assistant with Verifiable Citations."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict
from typing import Any

import pandas as pd
import streamlit as st

from eval.run_eval import evaluate_engine, load_eval_dataset
from src.config import (
    EMBEDDING_MODELS,
    MAX_UPLOAD_FILES,
    PROVIDER_CONFIGS,
    RAGConfig,
    SAMPLE_DOCS_DIR,
)
from src.ingestion import (
    DocumentChunk,
    IngestionReport,
    ingest_directory,
    ingest_files,
    read_uploaded_files,
)
from src.llm_client import LLMClientError, MultiProviderLLMClient
from src.privacy import scrub_pii
from src.rag_engine import DocuCiteRAGEngine, RAGResponse
from src.vector_store import FAISSVectorStore, MultilingualEmbedder

st.set_page_config(
    page_title="DocuCite-RAG — Grounded AR/EN document Q&A",
    page_icon=":material/verified_user:",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Cached resources & session state initialization
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading local multilingual embedding model...")
def get_embedder(model_name: str) -> MultilingualEmbedder:
    """Cache the local SentenceTransformer model across reruns."""
    return MultilingualEmbedder(model_name=model_name)


def init_session_state() -> None:
    """Initialize all Streamlit session state keys in one clear place."""
    defaults: dict[str, Any] = {
        "messages": [],
        "chunks": [],
        "ingestion_report": None,
        "vector_store": None,
        "active_source_label": "",
        "eval_summary": None,
        "active_view": "Document Q&A",
        "loaded_embedding_model": EMBEDDING_MODELS[0],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


def build_index_from_chunks(
    chunks: list[DocumentChunk],
    report: IngestionReport,
    embedding_model_name: str,
    source_label: str,
) -> None:
    """Embed chunks locally with FAISS and store the active index in session state."""
    embedder = get_embedder(embedding_model_name)
    store = FAISSVectorStore(embedder)
    store.build(chunks)
    st.session_state.chunks = chunks
    st.session_state.ingestion_report = report
    st.session_state.vector_store = store
    st.session_state.active_source_label = source_label
    st.session_state.loaded_embedding_model = embedding_model_name
    st.session_state.messages = []


def load_sample_documents(embedding_model_name: str) -> None:
    """Load and index the bundled Arabic clinic policy + English employee handbook."""
    chunks, report = ingest_directory(SAMPLE_DOCS_DIR)
    build_index_from_chunks(
        chunks=chunks,
        report=report,
        embedding_model_name=embedding_model_name,
        source_label="Bundled sample docs (AR + EN)",
    )


def build_engine(
    provider: str,
    model: str,
    api_key: str,
    similarity_threshold: float,
    top_k: int,
    enable_pii_masking: bool,
) -> DocuCiteRAGEngine:
    """Construct a DocuCiteRAGEngine from current sidebar settings."""
    cfg = RAGConfig(
        provider=provider,
        model=model,
        api_key=api_key,
        similarity_threshold=similarity_threshold,
        top_k=top_k,
        enable_pii_masking=enable_pii_masking,
    )
    resolved_key = cfg.resolve_api_key()
    llm_client = (
        MultiProviderLLMClient(provider=cfg.provider, model=cfg.model, api_key=resolved_key)
        if resolved_key
        else None
    )
    return DocuCiteRAGEngine(
        vector_store=st.session_state.vector_store,
        llm_client=llm_client,
        similarity_threshold=similarity_threshold,
        top_k=top_k,
        enable_pii_masking=enable_pii_masking,
    )


def render_citations(citations: list[dict[str, Any]], expanded_first: bool = False) -> None:
    """Render expandable source citation cards beneath an assistant response."""
    if not citations:
        return

    st.caption(f"Verifiable sources ({len(citations)})")
    for idx, cite in enumerate(citations, start=1):
        score_pct = int(round(float(cite["score"]) * 100))
        header = (
            f":material/description: [{idx}] {cite['source']} — "
            f"Page {cite['page']} · Match {score_pct}%"
        )
        with st.expander(header, expanded=(expanded_first and idx == 1)):
            st.markdown(cite["excerpt"])
            st.caption(
                f"Chunk ID: `{cite['chunk_id']}` · Cosine similarity: `{cite['score']:.3f}`"
            )


def render_assistant_message(msg: dict[str, Any], is_latest: bool = False) -> None:
    """Render an assistant message including guardrail trace, answer, citations, and feedback."""
    meta = msg.get("meta", {})
    if meta:
        layer = meta.get("refusal_layer", "none")
        top_score = float(meta.get("top_score", 0.0))
        latency_ms = float(meta.get("latency_ms", 0.0))
        pii_total = int(meta.get("pii_total", 0))
        provider = meta.get("provider", "none")
        model = meta.get("model", "retrieval-only")

        status_label = (
            f"Guardrail trace · top match {top_score:.0%} · {latency_ms:.0f} ms"
            + (f" · {pii_total} PII masked" if pii_total > 0 else "")
        )
        with st.status(status_label, type="compact", state="complete"):
            with st.status("1. Local FAISS semantic retrieval", type="step", state="complete"):
                st.markdown(
                    f"Retrieved top chunks locally. Best cosine match: **`{top_score:.3f}`** "
                    f"(threshold: `{meta.get('threshold', 0.35):.2f}`)."
                )
            with st.status("2. Privacy PII scrubber", type="step", state="complete"):
                if meta.get("pii_enabled", True):
                    st.markdown(
                        f"PII masking **enabled**: `{meta.get('emails_masked', 0)}` email(s) and "
                        f"`{meta.get('phones_masked', 0)}` phone number(s) scrubbed before LLM call."
                    )
                else:
                    st.markdown("PII masking disabled in sidebar settings.")
            with st.status("3. Two-layer zero-hallucination guardrail", type="step", state="complete"):
                if layer == "similarity_gate":
                    st.markdown(
                        "**Layer 1 triggered:** No chunk met the similarity threshold. "
                        "Refused cleanly with zero external LLM API call."
                    )
                elif layer == "llm_guardrail":
                    st.markdown(
                        f"**Layer 2 triggered ({provider}/{model}):** Structured Pydantic validation "
                        "confirmed the retrieved passages did not cover the question."
                    )
                elif layer == "retrieval_only":
                    st.markdown(
                        "**Retrieval-only preview mode:** No API key provided; showing matching excerpts."
                    )
                else:
                    st.markdown(
                        f"**Grounded & verified ({provider}/{model}):** Pydantic-validated JSON answer "
                        f"with `{len(msg.get('citations', []))}` source citation(s)."
                    )

    if msg.get("is_refusal"):
        st.warning(
            msg["content"],
            title="Refused — outside uploaded documents",
            icon=":material/gpp_maybe:",
        )
    else:
        st.markdown(msg["content"])

    render_citations(msg.get("citations", []), expanded_first=is_latest)
    st.feedback("thumbs", key=f"fb_{msg['id']}", persist_state="session")


def response_to_message(response: RAGResponse, threshold: float) -> dict[str, Any]:
    """Serialize a RAGResponse into a session-state chat history entry."""
    return {
        "id": uuid.uuid4().hex,
        "role": "assistant",
        "content": response.answer,
        "is_refusal": response.is_refusal,
        "citations": [c.model_dump() for c in response.citations],
        "meta": {
            "refusal_layer": response.refusal_layer,
            "top_score": response.top_score,
            "threshold": threshold,
            "latency_ms": response.latency_ms,
            "pii_enabled": response.pii_summary.enabled,
            "emails_masked": response.pii_summary.emails_masked,
            "phones_masked": response.pii_summary.phones_masked,
            "pii_total": response.pii_summary.total_masked,
            "provider": response.provider,
            "model": response.model,
        },
    }


# ---------------------------------------------------------------------------
# Sidebar — Provider switcher, document upload/sample loader, guardrails
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### :material/verified_user: DocuCite-RAG")
    st.caption("Private Arabic & English RAG with verifiable citations.")
    st.divider()

    # 1. LLM Provider Switcher
    st.markdown("#### LLM provider")
    provider_keys = list(PROVIDER_CONFIGS.keys())
    selected_provider = st.selectbox(
        "Provider",
        options=provider_keys,
        format_func=lambda k: str(PROVIDER_CONFIGS[k]["label"]),
        key="provider_select",
    )
    provider_info = PROVIDER_CONFIGS[selected_provider]
    model_options = list(provider_info["models"])
    selected_model = st.selectbox(
        "Model",
        options=model_options,
        key=f"model_select_{selected_provider}",
    )

    env_key_present = bool(
        RAGConfig(provider=selected_provider, model=selected_model).resolve_api_key()
    )
    api_key_input = st.text_input(
        f"{selected_provider.capitalize()} API key",
        type="password",
        placeholder="Using .env key (optional override)" if env_key_present else "Paste API key...",
        help=f"Get a key at {provider_info['help_url']}. Stored only in this browser session.",
        key=f"api_key_{selected_provider}",
    )
    has_active_key = bool(api_key_input.strip() or env_key_present)
    if has_active_key:
        st.caption(":green[:material/check_circle: API key active]")
    else:
        st.caption(
            ":orange[:material/info: No API key — retrieval-only preview active]  \n"
            f"[Get a free {selected_provider.capitalize()} key]({provider_info['help_url']})"
        )

    st.divider()

    # 2. Knowledge Base (1-Click Sample Docs + Multi-Format Upload)
    st.markdown("#### Knowledge base")
    with st.expander("Guardrails & retrieval settings", expanded=False):
        embedding_model_name = st.selectbox(
            "Local embedding model",
            options=EMBEDDING_MODELS,
            key="embedding_model_select",
            help="Runs 100% locally via SentenceTransformers + FAISS with zero embedding API cost.",
        )
        similarity_threshold = st.slider(
            "Similarity threshold (Layer 1)",
            min_value=0.10,
            max_value=0.80,
            value=0.35,
            step=0.05,
            key="similarity_threshold_slider",
            help="Queries below this cosine similarity refuse cleanly without calling the LLM.",
        )
        top_k = st.slider(
            "Top-K retrieved chunks",
            min_value=1,
            max_value=8,
            value=4,
            step=1,
            key="top_k_slider",
        )
        enable_pii_masking = st.toggle(
            "Mask emails & phone numbers (PII)",
            value=True,
            key="pii_masking_toggle",
            help="Scrubs emails and phone numbers locally before sending context to external LLMs.",
        )

    if st.button(
        "Load sample docs (AR + EN)",
        icon=":material/library_books:",
        type="primary",
        width="stretch",
        key="sidebar_load_samples_btn",
    ):
        with st.spinner("Indexing Arabic clinic policy & English handbook..."):
            load_sample_documents(embedding_model_name)
        st.toast("Loaded 2 bilingual sample documents.", icon=":material/check_circle:")

    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, or TXT files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        key="sidebar_file_uploader",
        help=f"Upload up to {MAX_UPLOAD_FILES} Arabic or English documents.",
    )
    if st.button(
        "Index uploaded documents",
        icon=":material/upload_file:",
        width="stretch",
        disabled=not uploaded_files,
        key="sidebar_index_uploads_btn",
    ):
        with st.spinner("Extracting pages and building local FAISS index..."):
            pairs = read_uploaded_files(uploaded_files)
            chunks, report = ingest_files(pairs)
            if chunks:
                build_index_from_chunks(
                    chunks=chunks,
                    report=report,
                    embedding_model_name=embedding_model_name,
                    source_label=f"Uploaded ({report.files_processed} file(s))",
                )
                st.toast(
                    f"Indexed {report.files_processed} file(s) into {report.total_chunks} chunks.",
                    icon=":material/check_circle:",
                )
            else:
                st.error(
                    "No readable text was extracted from the uploaded files.",
                    title="Indexing failed",
                )

    st.divider()

    # 3. Active index status & conversation reset
    report: IngestionReport | None = st.session_state.ingestion_report
    if report is not None:
        st.caption(
            f"**Active index:** {st.session_state.active_source_label}  \n"
            f"{report.files_processed} file(s) · {report.total_pages} page(s) · "
            f"{report.total_chunks} chunk(s)"
        )
    else:
        st.caption("No documents indexed yet.")

    if st.button(
        "Clear chat history",
        icon=":material/delete_sweep:",
        width="stretch",
        disabled=not st.session_state.messages,
        key="clear_chat_btn",
    ):
        st.session_state.messages = []
        st.rerun()


# ---------------------------------------------------------------------------
# Main Header & View Navigation
# ---------------------------------------------------------------------------
st.title("DocuCite-RAG")
st.caption(
    "Source-cited Arabic & English document Q&A with local FAISS retrieval, "
    "PII scrubbing, two-layer zero-hallucination guardrails, and automated evaluation."
)

# Status strip (text + icon, never color alone)
with st.container(horizontal=True):
    if st.session_state.ingestion_report is not None:
        rep: IngestionReport = st.session_state.ingestion_report
        st.badge(
            f"{rep.files_processed} docs · {rep.total_chunks} chunks",
            icon=":material/folder_open:",
            color="blue",
        )
    else:
        st.badge("No index loaded", icon=":material/folder_off:", color="gray")

    mode_badge = f"{selected_provider.upper()} · {selected_model}" if has_active_key else "Retrieval-only preview"
    st.badge(mode_badge, icon=":material/smart_toy:", color="green" if has_active_key else "orange")

    st.badge(
        "PII masking ON" if enable_pii_masking else "PII masking OFF",
        icon=":material/shield_lock:",
        color="green" if enable_pii_masking else "orange",
    )
    st.badge(
        f"Threshold {similarity_threshold:.2f}",
        icon=":material/tune:",
        color="violet",
    )

VIEW_OPTIONS = {
    "Document Q&A": ":material/chat: Document Q&A",
    "Evaluation suite": ":material/fact_check: Evaluation suite (15 Qs)",
    "Knowledge base & privacy": ":material/shield_lock: Knowledge base & privacy",
}

selected_view = st.segmented_control(
    "Workspace view",
    options=list(VIEW_OPTIONS.keys()),
    format_func=lambda k: VIEW_OPTIONS[k],
    default="Document Q&A",
    label_visibility="collapsed",
    key="workspace_view_control",
)
if selected_view is None:
    selected_view = "Document Q&A"


# ---------------------------------------------------------------------------
# VIEW 1: Document Q&A
# ---------------------------------------------------------------------------
if selected_view == "Document Q&A":
    if st.session_state.vector_store is None:
        with st.container(border=True):
            st.info(
                "Load the bundled bilingual sample documents (Arabic clinic policy + English employee "
                "handbook) or upload up to 10 PDF, DOCX, or TXT files from the sidebar to start asking "
                "verifiable, source-cited questions.",
                title="Load documents to begin",
                icon=":material/library_books:",
            )
            if st.button(
                "Load bilingual sample docs (AR + EN)",
                icon=":material/bolt:",
                type="primary",
                key="main_load_samples_btn",
            ):
                with st.spinner("Indexing Arabic clinic policy & English handbook..."):
                    load_sample_documents(embedding_model_name)
                st.rerun()
    else:
        # Warn if user changed embedding model after building index
        if st.session_state.loaded_embedding_model != embedding_model_name:
            st.info(
                f"Active index uses `{st.session_state.loaded_embedding_model}`. "
                "Click **Load sample docs** or **Index uploaded documents** to rebuild with "
                f"`{embedding_model_name}`.",
                title="Embedding model changed",
                icon=":material/sync:",
            )

        # Render existing conversation history
        total_msgs = len(st.session_state.messages)
        for idx, msg in enumerate(st.session_state.messages):
            with st.chat_message(msg["role"]):
                if msg["role"] == "user":
                    st.markdown(msg["content"])
                else:
                    render_assistant_message(msg, is_latest=(idx == total_msgs - 1))

        # Chat input + empty-state suggestion chips
        prompt = st.chat_input(
            "Ask a question in Arabic or English about your uploaded documents...",
            submit_mode="disable",
            key="rag_chat_input",
        )

        SUGGESTIONS = {
            ":material/translate: مواعيد عمل عيادة النور": "ما هي مواعيد العمل الرسمية في عيادة النور التخصصية؟",
            ":material/payments: سعر كشف الأطفال": "ما هو سعر كشف طب الأطفال وما مدة المتابعة المجانية؟",
            ":material/work: Annual leave & carryover": "How many paid annual leave days do full-time employees receive and how many can carry over?",
            ":material/school: Learning budget": "What is the annual learning and certification budget per employee at TechBridge?",
            ":material/gpp_maybe: Refusal test (AR)": "كم سعر عملية جراحة القلب المفتوح في عيادة النور؟",
            ":material/gpp_maybe: Refusal test (EN)": "What is TechBridge Solutions' current stock price on NASDAQ?",
        }

        if not st.session_state.messages:
            suggestions_slot = st.empty()
            picked = suggestions_slot.pills(
                "Suggested questions",
                list(SUGGESTIONS.keys()),
                label_visibility="collapsed",
                key="empty_state_suggestions",
            )
            if picked:
                prompt = SUGGESTIONS[picked]
            if prompt:
                suggestions_slot.empty()

        if prompt:
            user_msg = {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
            st.session_state.messages.append(user_msg)
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                try:
                    with st.status(":shimmer[Retrieving chunks and checking guardrails]", type="compact") as status:
                        engine = build_engine(
                            provider=selected_provider,
                            model=selected_model,
                            api_key=api_key_input,
                            similarity_threshold=similarity_threshold,
                            top_k=top_k,
                            enable_pii_masking=enable_pii_masking,
                        )
                        response = engine.ask(prompt)
                        status.update(
                            label=f"Completed in {response.latency_ms:.0f} ms",
                            state="complete",
                        )

                    assistant_msg = response_to_message(response, threshold=similarity_threshold)
                    st.session_state.messages.append(assistant_msg)
                    st.rerun()
                except LLMClientError as exc:
                    st.error(str(exc), title="LLM provider error", icon=":material/error:")
                except Exception as exc:
                    st.error(
                        f"Unexpected error while processing question: {exc}",
                        title="Pipeline error",
                        icon=":material/error:",
                    )


# ---------------------------------------------------------------------------
# VIEW 2: Automated 15-Question Evaluation Suite
# ---------------------------------------------------------------------------
elif selected_view == "Evaluation suite":
    st.subheader("Automated 15-question evaluation suite")
    st.markdown(
        "Benchmarks **DocuCite-RAG** against 10 in-scope questions (5 Arabic + 5 English) "
        "and 5 out-of-scope refusal traps (3 Arabic + 2 English) using the bundled sample documents."
    )

    eval_mode_options = (
        ["Full LLM + guardrails", "Retrieval & Layer-1 gate (offline)"]
        if has_active_key
        else ["Retrieval & Layer-1 gate (offline)"]
    )

    with st.container(horizontal=True, vertical_alignment="bottom"):
        eval_mode_choice = st.segmented_control(
            "Evaluation mode",
            options=eval_mode_options,
            default=eval_mode_options[0],
            key="eval_mode_selector",
        )
        run_eval_clicked = st.button(
            "Run 15-question benchmark",
            icon=":material/play_arrow:",
            type="primary",
            key="run_eval_btn",
        )

    if not has_active_key:
        st.info(
            "Add a Groq, OpenAI, or Anthropic API key in the sidebar to unlock **Full LLM + guardrails** "
            "evaluation. You can run **Retrieval & Layer-1 gate (offline)** immediately with zero API cost.",
            title="Offline audit mode ready",
            icon=":material/info:",
        )

    if run_eval_clicked:
        use_full = eval_mode_choice == "Full LLM + guardrails" and has_active_key
        with st.spinner("Running 15-question benchmark across Arabic & English sample docs..."):
            sample_chunks, _ = ingest_directory(SAMPLE_DOCS_DIR)
            embedder = get_embedder(embedding_model_name)
            eval_store = FAISSVectorStore(embedder)
            eval_store.build(sample_chunks)

            llm_client = None
            if use_full:
                resolved_key = RAGConfig(
                    provider=selected_provider,
                    model=selected_model,
                    api_key=api_key_input,
                ).resolve_api_key()
                llm_client = MultiProviderLLMClient(
                    provider=selected_provider,
                    model=selected_model,
                    api_key=resolved_key,
                )

            eval_engine = DocuCiteRAGEngine(
                vector_store=eval_store,
                llm_client=llm_client,
                similarity_threshold=similarity_threshold,
                top_k=top_k,
                enable_pii_masking=enable_pii_masking,
            )
            try:
                summary = evaluate_engine(
                    eval_engine,
                    dataset=load_eval_dataset(),
                    mode="full" if use_full else "retrieval_only",
                )
                st.session_state.eval_summary = asdict(summary)
            except LLMClientError as exc:
                st.error(str(exc), title="Evaluation failed", icon=":material/error:")

    summary_data = st.session_state.eval_summary
    if summary_data:
        with st.grid(4):
            st.metric(
                "In-scope accuracy",
                f"{summary_data['in_scope_accuracy']:.1f}%",
                f"{summary_data['in_scope_passed']}/{summary_data['in_scope_total']} passed",
                border=True,
                height="stretch",
            )
            st.metric(
                "Out-of-scope refusal",
                f"{summary_data['out_of_scope_refusal_rate']:.1f}%",
                f"{summary_data['out_of_scope_refused']}/{summary_data['out_of_scope_total']} refused",
                border=True,
                height="stretch",
            )
            st.metric(
                "Overall pass rate",
                f"{summary_data['overall_pass_rate']:.1f}%",
                f"{summary_data['mode']} · thr {summary_data['similarity_threshold']:.2f}",
                border=True,
                height="stretch",
            )
            st.metric(
                "Average latency",
                f"{summary_data['avg_latency_ms']:.0f} ms",
                f"{summary_data['provider']}/{summary_data['model']}",
                border=True,
                height="stretch",
            )

        rows = []
        for r in summary_data["results"]:
            rows.append(
                {
                    "ID": r["id"],
                    "Lang": r["language"].upper(),
                    "Scope": "In-scope" if r["in_scope"] else "Out-of-scope",
                    "Status": "PASS" if r["passed"] else "FAIL",
                    "Top score": round(float(r["top_score"]), 3),
                    "Layer": r["refusal_layer"],
                    "Question": r["question"],
                    "Cited sources": ", ".join(r["cited_sources"]) if r["cited_sources"] else "—",
                    "Notes": r["notes"],
                }
            )
        results_df = pd.DataFrame(rows)
        st.dataframe(
            results_df,
            width="stretch",
            hide_index=True,
            alt="Evaluation results table for 15 Arabic and English in-scope and out-of-scope test questions",
            column_config={
                "Top score": st.column_config.ProgressColumn(
                    "Top score",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.3f",
                ),
            },
        )

        st.download_button(
            "Download JSON evaluation report",
            data=json.dumps(summary_data, ensure_ascii=False, indent=2),
            file_name="docucite_eval_report.json",
            mime="application/json",
            icon=":material/download:",
            key="download_eval_json_btn",
        )
    else:
        dataset_preview = load_eval_dataset()
        preview_df = pd.DataFrame(
            [
                {
                    "ID": item["id"],
                    "Lang": item["language"].upper(),
                    "Scope": "In-scope" if item["in_scope"] else "Out-of-scope",
                    "Question": item["question"],
                    "Expected source": item["expected_source"] or "Refusal expected",
                }
                for item in dataset_preview
            ]
        )
        st.caption("Benchmark questions preview (click **Run 15-question benchmark** above to execute):")
        st.dataframe(
            preview_df,
            width="stretch",
            hide_index=True,
            alt="Preview of the 15 Arabic and English benchmark questions",
        )


# ---------------------------------------------------------------------------
# VIEW 3: Knowledge Base & Privacy Inspector
# ---------------------------------------------------------------------------
else:
    col_kb, col_pii = st.columns([1.25, 1.0], gap="large")

    with col_kb:
        st.subheader("Indexed knowledge base")
        report_data: IngestionReport | None = st.session_state.ingestion_report
        if report_data is None:
            st.info(
                "No documents are currently indexed. Load sample docs or upload files from the sidebar.",
                title="Knowledge base empty",
                icon=":material/folder_off:",
            )
        else:
            stats_df = pd.DataFrame([s.model_dump() for s in report_data.file_stats])
            st.dataframe(
                stats_df[["filename", "pages", "chunks", "language", "status"]],
                width="stretch",
                hide_index=True,
                alt="Summary table of indexed files showing page counts, chunk counts, languages, and ingestion status",
            )

            chunks_list: list[DocumentChunk] = st.session_state.chunks
            sources = sorted({c.source for c in chunks_list})
            selected_doc = st.selectbox("Inspect chunks by file", ["All files", *sources], key="kb_doc_filter")
            filter_kw = st.text_input(
                "Filter chunk text",
                placeholder="Type a keyword in Arabic or English...",
                key="kb_chunk_search",
            )

            filtered_chunks = [
                c
                for c in chunks_list
                if (selected_doc == "All files" or c.source == selected_doc)
                and (not filter_kw.strip() or filter_kw.strip().lower() in c.text.lower())
            ]
            st.caption(f"Showing {len(filtered_chunks)} of {len(chunks_list)} chunks")

            for chunk in filtered_chunks[:15]:
                with st.expander(
                    f"{chunk.source} — Page {chunk.page} ({chunk.char_count} chars · {chunk.language.upper()})"
                ):
                    st.markdown(chunk.text)
                    st.caption(f"Chunk ID: `{chunk.chunk_id}`")

    with col_pii:
        st.subheader("Live PII privacy scrubber")
        st.markdown(
            "Before any user question or document passage is sent to an external LLM API, "
            "**DocuCite-RAG** scrubs emails and phone numbers locally while preserving prices, "
            "dates, and policy codes."
        )
        default_pii_sample = (
            "للحجز تواصل عبر appointments@alnoor-clinic.eg أو +20 100 555 0192 أو 02-23456789.\n"
            "HR Contact: hr@techbridge.io | Phone: +1-415-555-0148.\n"
            "Fees remain intact: 500 EGP, $1,500 stipend, effective 2026-01-15."
        )
        sample_input = st.text_area(
            "Test text for PII redaction",
            value=default_pii_sample,
            height=130,
            key="pii_tester_input",
        )
        redaction = scrub_pii(sample_input)

        m1, m2, m3 = st.columns(3)
        m1.metric("Emails masked", redaction.email_count, border=True, height="stretch")
        m2.metric("Phones masked", redaction.phone_count, border=True, height="stretch")
        m3.metric("Total masked", redaction.total_redactions, border=True, height="stretch")

        st.markdown("**Sanitized text sent to LLM API:**")
        st.code(redaction.masked_text, language=None)
