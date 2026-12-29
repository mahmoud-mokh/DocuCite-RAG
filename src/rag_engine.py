"""Two-layer zero-hallucination RAG engine with PII masking & Pydantic validation."""

from __future__ import annotations

import json
import re
import time
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from src.ingestion import detect_language
from src.llm_client import LLMClientProtocol, strip_reasoning_tags
from src.privacy import scrub_pii
from src.vector_store import FAISSVectorStore, RetrievedChunk

JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.DOTALL | re.IGNORECASE)

REFUSAL_MESSAGE_EN = (
    "I cannot answer this question based on the uploaded documents. "
    "No sufficiently relevant supporting passage was found in your knowledge base."
)
REFUSAL_MESSAGE_AR = (
    "لا يمكنني الإجابة عن هذا السؤال استناداً إلى المستندات المرفوعة. "
    "لم يتم العثور على فقرة داعمة وثيقة الصلة داخل قاعدة المعرفة الحالية."
)

SYSTEM_PROMPT = """You are DocuCite-RAG, a strict, zero-hallucination enterprise document assistant.
You must answer user questions EXCLUSIVELY from the provided document context chunks.

CRITICAL RULES:
1. NEVER invent, guess, extrapolate, or use outside knowledge for prices, fees, dates, policies, medical advice, or procedures.
2. Answer in the SAME language as the user's question (Arabic for Arabic questions, English for English questions).
3. If the provided chunks do NOT contain enough explicit information to answer the question completely and accurately, you MUST refuse: set "grounded": false, set "cited_chunk_ids": [], and write a polite refusal in the user's language stating the uploaded documents do not cover this topic.
4. When you answer, cite ONLY the exact chunk_id values from the context that directly support your answer.
5. Keep answers concise, clear, and directly grounded in the excerpts.
6. Return ONLY a valid JSON object matching this exact schema (no extra commentary, no markdown wrapper):
{
  "grounded": true or false,
  "answer": "string",
  "cited_chunk_ids": ["chunk_id_1", "chunk_id_2"],
  "refusal_reason": null or "short reason if grounded is false"
}"""


class CitationItem(BaseModel):
    """A verifiable source card rendered beneath every grounded answer."""

    chunk_id: str
    source: str
    page: int
    score: float
    excerpt: str


class LLMGroundedResponse(BaseModel):
    """Pydantic-validated structured output contract from the LLM."""

    grounded: bool
    answer: str = Field(min_length=1)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    refusal_reason: str | None = None


class PIISummary(BaseModel):
    """Counts of sensitive PII items redacted prior to the LLM API call."""

    enabled: bool
    emails_masked: int = 0
    phones_masked: int = 0

    @property
    def total_masked(self) -> int:
        return self.emails_masked + self.phones_masked


class RAGResponse(BaseModel):
    """Complete, auditable response returned by DocuCiteRAGEngine.ask()."""

    query: str
    answer: str
    is_refusal: bool
    refusal_layer: Literal["none", "similarity_gate", "llm_guardrail", "retrieval_only"] = "none"
    citations: list[CitationItem] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    top_score: float = 0.0
    pii_summary: PIISummary = Field(default_factory=lambda: PIISummary(enabled=True))
    provider: str = ""
    model: str = ""
    latency_ms: float = 0.0


def _refusal_text_for_query(query: str) -> str:
    return REFUSAL_MESSAGE_AR if detect_language(query) == "ar" else REFUSAL_MESSAGE_EN


def parse_llm_json(raw_text: str) -> LLMGroundedResponse:
    """Extract and Pydantic-validate the structured LLM JSON payload."""
    cleaned = strip_reasoning_tags(raw_text)

    # Try direct JSON parse first
    candidates = [cleaned]
    fence_match = JSON_FENCE_RE.search(cleaned)
    if fence_match:
        candidates.insert(0, fence_match.group(1).strip())

    # Also attempt outermost {...} slice
    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(cleaned[first_brace : last_brace + 1])

    last_error: Exception | None = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            return LLMGroundedResponse.model_validate(parsed)
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = exc

    raise ValueError(f"LLM returned invalid structured JSON: {last_error}")


class DocuCiteRAGEngine:
    """Orchestrates retrieval, PII scrubbing, two-layer zero-hallucination guardrails, and citations."""

    def __init__(
        self,
        vector_store: FAISSVectorStore,
        llm_client: LLMClientProtocol | None = None,
        similarity_threshold: float = 0.35,
        top_k: int = 4,
        enable_pii_masking: bool = True,
        temperature: float = 0.0,
        max_tokens: int = 800,
    ) -> None:
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.similarity_threshold = similarity_threshold
        self.top_k = top_k
        self.enable_pii_masking = enable_pii_masking
        self.temperature = temperature
        self.max_tokens = max_tokens

    def ask(self, query: str) -> RAGResponse:
        """Run the full two-layer zero-hallucination RAG pipeline for a user query."""
        start = time.perf_counter()
        query = query.strip()
        if not query:
            raise ValueError("Query must not be empty.")

        retrieved = self.vector_store.search(query, top_k=self.top_k)
        top_score = retrieved[0].score if retrieved else 0.0
        relevant = [r for r in retrieved if r.score >= self.similarity_threshold]

        provider_name = self.llm_client.provider if self.llm_client else "none"
        model_name = self.llm_client.model if self.llm_client else "retrieval-only"

        # === LAYER 1: Similarity Threshold Gate (Zero LLM Cost on Out-of-Scope) ===
        if not relevant:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return RAGResponse(
                query=query,
                answer=_refusal_text_for_query(query),
                is_refusal=True,
                refusal_layer="similarity_gate",
                citations=[],
                retrieved_chunks=retrieved,
                top_score=top_score,
                pii_summary=PIISummary(enabled=self.enable_pii_masking),
                provider=provider_name,
                model=model_name,
                latency_ms=round(elapsed_ms, 1),
            )

        # If no LLM client is configured (e.g. Retrieval-Only Preview Mode), return top citations directly
        if self.llm_client is None:
            citations = [
                CitationItem(
                    chunk_id=item.chunk.chunk_id,
                    source=item.chunk.source,
                    page=item.chunk.page,
                    score=round(item.score, 4),
                    excerpt=item.chunk.text,
                )
                for item in relevant
            ]
            lang = detect_language(query)
            preview_msg = (
                "وضع المعاينة الاسترجاعية (بدون مفتاح API): تم العثور على الفقرات المطابقة أدناه. "
                "أضف مفتاح Groq المجاني في الشريط الجانبي لتوليد إجابة مُلخّصة وموثقة."
                if lang == "ar"
                else "Retrieval-Only Preview Mode (no API key set): matching passages were found below. "
                "Add a free Groq API key in the sidebar to synthesize a grounded answer."
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return RAGResponse(
                query=query,
                answer=preview_msg,
                is_refusal=False,
                refusal_layer="retrieval_only",
                citations=citations,
                retrieved_chunks=retrieved,
                top_score=top_score,
                pii_summary=PIISummary(enabled=self.enable_pii_masking),
                provider="none",
                model="retrieval-only",
                latency_ms=round(elapsed_ms, 1),
            )

        # === Privacy-First PII Scrubbing Before External LLM Call ===
        emails_masked = 0
        phones_masked = 0

        if self.enable_pii_masking:
            q_redacted = scrub_pii(query)
            safe_query = q_redacted.masked_text
            emails_masked += q_redacted.email_count
            phones_masked += q_redacted.phone_count
        else:
            safe_query = query

        context_blocks: list[str] = []
        chunk_lookup: dict[str, RetrievedChunk] = {}

        for item in relevant:
            chunk_lookup[item.chunk.chunk_id] = item
            chunk_text = item.chunk.text
            if self.enable_pii_masking:
                c_redacted = scrub_pii(chunk_text)
                chunk_text = c_redacted.masked_text
                emails_masked += c_redacted.email_count
                phones_masked += c_redacted.phone_count

            context_blocks.append(
                f"[chunk_id: {item.chunk.chunk_id} | source: {item.chunk.source} | "
                f"page: {item.chunk.page} | score: {item.score:.3f}]\n{chunk_text}"
            )

        user_prompt = (
            "CONTEXT CHUNKS:\n"
            + "\n\n---\n\n".join(context_blocks)
            + f"\n\nUSER QUESTION:\n{safe_query}\n\n"
            "Remember: Return ONLY the strict JSON object with grounded, answer, cited_chunk_ids, and refusal_reason."
        )

        # === LAYER 2: Strict Grounded Prompt + Pydantic Validation ===
        raw_output = self.llm_client.complete_json(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        structured = parse_llm_json(raw_output)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        pii_summary = PIISummary(
            enabled=self.enable_pii_masking,
            emails_masked=emails_masked,
            phones_masked=phones_masked,
        )

        if not structured.grounded:
            return RAGResponse(
                query=query,
                answer=structured.answer or _refusal_text_for_query(query),
                is_refusal=True,
                refusal_layer="llm_guardrail",
                citations=[],
                retrieved_chunks=retrieved,
                top_score=top_score,
                pii_summary=pii_summary,
                provider=provider_name,
                model=model_name,
                latency_ms=round(elapsed_ms, 1),
            )

        # Resolve valid cited chunks; if LLM didn't echo exact IDs, fall back to top relevant chunks
        cited_items: list[RetrievedChunk] = []
        seen_ids: set[str] = set()
        for cid in structured.cited_chunk_ids:
            if cid in chunk_lookup and cid not in seen_ids:
                cited_items.append(chunk_lookup[cid])
                seen_ids.add(cid)
        if not cited_items:
            cited_items = relevant[:2]

        citations = [
            CitationItem(
                chunk_id=item.chunk.chunk_id,
                source=item.chunk.source,
                page=item.chunk.page,
                score=round(item.score, 4),
                excerpt=(
                    scrub_pii(item.chunk.text).masked_text
                    if self.enable_pii_masking
                    else item.chunk.text
                ),
            )
            for item in cited_items
        ]

        return RAGResponse(
            query=query,
            answer=structured.answer,
            is_refusal=False,
            refusal_layer="none",
            citations=citations,
            retrieved_chunks=retrieved,
            top_score=top_score,
            pii_summary=pii_summary,
            provider=provider_name,
            model=model_name,
            latency_ms=round(elapsed_ms, 1),
        )
