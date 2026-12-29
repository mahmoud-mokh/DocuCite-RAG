"""Unit tests for DocuCite-RAG core modules (privacy, ingestion, FAISS, guardrails)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from docx import Document as DocxDocument

from src.ingestion import (
    DocumentChunk,
    detect_language,
    ingest_bytes,
    ingest_files,
    split_text_into_chunks,
)
from src.privacy import EMAIL_TOKEN, PHONE_TOKEN, scrub_pii
from src.rag_engine import DocuCiteRAGEngine, parse_llm_json
from src.vector_store import FAISSVectorStore


class DeterministicHashEmbedder:
    """Fast, offline deterministic bag-of-word-trigrams embedder for unit tests."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        cleaned = text.lower()
        for token in cleaned.split():
            vec[hash(token) % self.dim] += 1.0
        for i in range(max(0, len(cleaned) - 2)):
            tri = cleaned[i : i + 3]
            vec[hash(tri) % self.dim] += 0.25
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query).reshape(1, -1).astype(np.float32)


class StubLLMClient:
    """Mock LLM client that captures the exact prompt sent (to verify PII redaction)."""

    def __init__(self, payload: dict[str, object], wrap_think: bool = False) -> None:
        self.provider = "groq"
        self.model = "stub-model"
        self.payload = payload
        self.wrap_think = wrap_think
        self.called = False
        self.last_user_prompt = ""

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 800,
    ) -> str:
        self.called = True
        self.last_user_prompt = user_prompt
        body = json.dumps(self.payload, ensure_ascii=False)
        if self.wrap_think:
            return f"<think>Checking citations carefully.</think>\n```json\n{body}\n```"
        return body


def test_pii_scrubbing_masks_emails_and_phones_but_preserves_prices_and_dates() -> None:
    sample = (
        "Contact hr@techbridge.io or appointments@alnoor-clinic.eg. "
        "Call +20 100 555 0192, 02-23456789, or +1-415-555-0148. "
        "Fees: 500 EGP, $1,500 stipend, effective 2026-01-15, hours 09:00-17:00."
    )
    res = scrub_pii(sample)
    assert res.email_count == 2
    assert res.phone_count == 3
    assert EMAIL_TOKEN in res.masked_text
    assert PHONE_TOKEN in res.masked_text
    assert "hr@techbridge.io" not in res.masked_text
    assert "+20 100 555 0192" not in res.masked_text
    assert "500 EGP" in res.masked_text
    assert "$1,500" in res.masked_text
    assert "2026-01-15" in res.masked_text
    assert "09:00-17:00" in res.masked_text


def test_ingestion_txt_and_docx_preserves_pages_and_languages() -> None:
    txt_content = (
        "--- Page 1 ---\n"
        "TechBridge offers 21 days of paid annual leave.\n"
        "--- Page 2 ---\n"
        "Home office stipend is $1,200 USD.\n"
    ).encode("utf-8")
    txt_chunks, txt_stats = ingest_bytes("handbook.txt", txt_content)
    assert txt_stats.status == "ok"
    assert txt_stats.pages == 2
    assert txt_stats.language == "en"
    assert {c.page for c in txt_chunks} == {1, 2}

    # Build in-memory Arabic DOCX with explicit page break
    doc = DocxDocument()
    doc.add_paragraph("مواعيد عمل عيادة النور من السبت إلى الخميس من الساعة 9:00 صباحاً.")
    doc.add_page_break()
    doc.add_paragraph("سعر كشف طب الأطفال هو 500 جنيه مصري ويشمل متابعة مجانية.")
    buf = io.BytesIO()
    doc.save(buf)

    docx_chunks, docx_stats = ingest_bytes("clinic_ar.docx", buf.getvalue())
    assert docx_stats.status == "ok"
    assert docx_stats.pages == 2
    assert docx_stats.language == "ar"
    assert detect_language(docx_chunks[0].text) == "ar"
    assert {c.page for c in docx_chunks} == {1, 2}


def test_ingestion_pdf_extracts_pages() -> None:
    from pypdf import PdfWriter
    from pypdf.generic import ContentStream, NameObject

    # Minimal valid PDF with readable text stream using built-in Helvetica font
    pdf_bytes = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
        b"5 0 obj << /Length 62 >> stream\n"
        b"BT /F1 12 Tf 72 720 Td (TechBridge annual leave is 21 days.) Tj ET\n"
        b"endstream endobj\n"
        b"xref\n0 6\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"0000000115 00000 n \n"
        b"0000000241 00000 n \n"
        b"0000000310 00000 n \n"
        b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n422\n%%EOF\n"
    )
    chunks, stats = ingest_bytes("policy.pdf", pdf_bytes)
    assert stats.status == "ok"
    assert stats.pages == 1
    assert len(chunks) == 1
    assert "21 days" in chunks[0].text
    assert chunks[0].source == "policy.pdf"
    assert chunks[0].page == 1


def test_ingest_files_enforces_max_limit() -> None:
    files = [(f"doc_{i}.txt", f"Policy section {i} content.".encode("utf-8")) for i in range(12)]
    chunks, report = ingest_files(files, max_files=10)
    assert report.files_processed == 10
    assert len(chunks) == 10
    assert report.warnings


def test_split_text_respects_chunk_size() -> None:
    long_text = " ".join(f"Sentence number {i} explains company policy clearly." for i in range(80))
    parts = split_text_into_chunks(long_text, chunk_size=300, chunk_overlap=50)
    assert len(parts) > 3
    assert all(len(p) <= 300 for p in parts)


def test_layer1_similarity_gate_refuses_without_calling_llm() -> None:
    chunks = [
        DocumentChunk(
            chunk_id="c_1_1_aaa",
            source="handbook.docx",
            page=1,
            text="Annual paid vacation is 21 business days per year for full-time staff.",
            char_count=69,
            language="en",
        )
    ]
    store = FAISSVectorStore(DeterministicHashEmbedder())
    store.build(chunks)
    stub = StubLLMClient({"grounded": True, "answer": "Should never be called", "cited_chunk_ids": []})
    engine = DocuCiteRAGEngine(
        vector_store=store,
        llm_client=stub,
        similarity_threshold=0.85,
    )

    resp = engine.ask("How do I bake sourdough bread in an oven?")
    assert resp.is_refusal is True
    assert resp.refusal_layer == "similarity_gate"
    assert stub.called is False
    assert resp.citations == []


def test_layer2_grounded_answer_masks_pii_and_returns_citations() -> None:
    chunks = [
        DocumentChunk(
            chunk_id="c_2_1_bbb",
            source="handbook.docx",
            page=2,
            text="Annual learning stipend is $1,500 USD. Contact hr@techbridge.io or +1-415-555-0148.",
            char_count=84,
            language="en",
        )
    ]
    store = FAISSVectorStore(DeterministicHashEmbedder())
    store.build(chunks)
    stub = StubLLMClient(
        {
            "grounded": True,
            "answer": "The annual learning stipend is $1,500 USD.",
            "cited_chunk_ids": ["c_2_1_bbb"],
            "refusal_reason": None,
        },
        wrap_think=True,
    )
    engine = DocuCiteRAGEngine(
        vector_store=store,
        llm_client=stub,
        similarity_threshold=0.10,
        enable_pii_masking=True,
    )

    resp = engine.ask("What is the annual learning stipend? Email me at user@example.com")
    assert stub.called is True
    assert resp.is_refusal is False
    assert resp.refusal_layer == "none"
    assert len(resp.citations) == 1
    assert resp.citations[0].source == "handbook.docx"
    assert resp.citations[0].page == 2
    assert "hr@techbridge.io" not in stub.last_user_prompt
    assert "user@example.com" not in stub.last_user_prompt
    assert "+1-415-555-0148" not in stub.last_user_prompt
    assert resp.pii_summary.emails_masked == 2
    assert resp.pii_summary.phones_masked == 1


def test_layer2_llm_guardrail_refusal() -> None:
    chunks = [
        DocumentChunk(
            chunk_id="c_1_1_ccc",
            source="clinic.docx",
            page=1,
            text="General medicine consultation fee is 450 EGP at Al-Noor Clinic.",
            char_count=64,
            language="en",
        )
    ]
    store = FAISSVectorStore(DeterministicHashEmbedder())
    store.build(chunks)
    stub = StubLLMClient(
        {
            "grounded": False,
            "answer": "The uploaded clinic policy does not mention open-heart surgery prices.",
            "cited_chunk_ids": [],
            "refusal_reason": "Topic not covered in context",
        }
    )
    engine = DocuCiteRAGEngine(
        vector_store=store,
        llm_client=stub,
        similarity_threshold=0.05,
    )
    resp = engine.ask("What is the Al-Noor Clinic fee for open-heart surgery?")
    assert resp.is_refusal is True
    assert resp.refusal_layer == "llm_guardrail"
    assert resp.citations == []


def test_parse_llm_json_handles_reasoning_tags_and_fences() -> None:
    raw = '<think>Reasoning steps...</think>\n```json\n{"grounded": true, "answer": "OK", "cited_chunk_ids": ["c1"]}\n```'
    parsed = parse_llm_json(raw)
    assert parsed.grounded is True
    assert parsed.answer == "OK"
    assert parsed.cited_chunk_ids == ["c1"]


def test_vector_store_save_and_load(tmp_path: Path) -> None:
    chunks = [
        DocumentChunk(
            chunk_id="c_1_1_x",
            source="a.txt",
            page=1,
            text="Remote work policy allows 4 days per week from home.",
            char_count=52,
            language="en",
        )
    ]
    embedder = DeterministicHashEmbedder()
    store = FAISSVectorStore(embedder)
    store.build(chunks)
    store.save(tmp_path / "idx")

    reloaded = FAISSVectorStore(embedder)
    reloaded.load(tmp_path / "idx")
    assert reloaded.size == 1
    hits = reloaded.search("remote work policy", top_k=1)
    assert hits and hits[0].chunk.chunk_id == "c_1_1_x"
