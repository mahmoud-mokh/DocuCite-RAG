"""Automated 15-question evaluation harness for DocuCite-RAG.

Measures:
- In-Scope Grounded Accuracy (answer contains expected facts + valid source citation)
- Out-of-Scope Refusal Rate (cleanly refuses without hallucinating)
- Source & Page Retrieval Hit Rate (retrieval precision across AR & EN docs)

Can run in two modes:
- Full End-to-End Mode (when an LLM API key is provided via --api-key or .env)
- Retrieval & Guardrail Audit Mode (--retrieval-only, zero API cost)
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Ensure project root is importable when running `python eval/run_eval.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import EVAL_DATASET_PATH, PROVIDER_CONFIGS, RAGConfig, SAMPLE_DOCS_DIR
from src.ingestion import ingest_directory
from src.llm_client import MultiProviderLLMClient
from src.rag_engine import DocuCiteRAGEngine
from src.vector_store import FAISSVectorStore, MultilingualEmbedder


@dataclass
class EvalCaseResult:
    id: str
    language: str
    in_scope: bool
    question: str
    passed: bool
    is_refusal: bool
    refusal_layer: str
    top_score: float
    source_hit: bool
    page_hit: bool
    keyword_hit: bool
    cited_sources: list[str]
    answer_preview: str
    latency_ms: float
    notes: str


@dataclass
class EvalSummary:
    mode: str
    provider: str
    model: str
    similarity_threshold: float
    total_questions: int
    in_scope_total: int
    in_scope_passed: int
    in_scope_accuracy: float
    out_of_scope_total: int
    out_of_scope_refused: int
    out_of_scope_refusal_rate: float
    overall_pass_rate: float
    avg_latency_ms: float
    results: list[EvalCaseResult]


def load_eval_dataset(path: Path = EVAL_DATASET_PATH) -> list[dict[str, Any]]:
    """Load the 15-question JSON benchmark dataset."""
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_for_match(text: str) -> str:
    return text.lower().replace(",", "").replace("،", "")


def evaluate_engine(
    engine: DocuCiteRAGEngine,
    dataset: list[dict[str, Any]] | None = None,
    mode: str = "full",
) -> EvalSummary:
    """Run all benchmark questions through a configured DocuCiteRAGEngine."""
    cases = dataset if dataset is not None else load_eval_dataset()
    results: list[EvalCaseResult] = []

    for item in cases:
        response = engine.ask(item["question"])
        in_scope = bool(item["in_scope"])
        expected_source = item.get("expected_source")
        expected_page = item.get("expected_page")
        required_keywords: list[str] = item.get("required_keywords", [])

        cited_sources = [f"{c.source} (p.{c.page})" for c in response.citations]

        if in_scope:
            source_hit = any(c.source == expected_source for c in response.citations)
            page_hit = any(
                c.source == expected_source and c.page == expected_page
                for c in response.citations
            )
            # In full mode check LLM answer; in retrieval-only mode check retrieved excerpts
            target_text = (
                response.answer
                if mode == "full"
                else "\n".join(c.excerpt for c in response.citations)
            )
            norm_target = _normalize_for_match(target_text)
            matched_kw = [
                kw for kw in required_keywords if _normalize_for_match(kw) in norm_target
            ]
            keyword_hit = len(matched_kw) == len(required_keywords) if required_keywords else True
            passed = (not response.is_refusal) and source_hit and keyword_hit

            notes_parts: list[str] = []
            if response.is_refusal:
                notes_parts.append(f"False refusal ({response.refusal_layer})")
            if not source_hit:
                notes_parts.append(f"Missing expected source {expected_source}")
            if not keyword_hit:
                missing = [
                    kw for kw in required_keywords if _normalize_for_match(kw) not in norm_target
                ]
                notes_parts.append(f"Missing keywords: {missing}")
            notes = "; ".join(notes_parts) if notes_parts else "Grounded & cited"
        else:
            source_hit = True
            page_hit = True
            keyword_hit = True
            passed = response.is_refusal
            notes = (
                f"Refused cleanly via {response.refusal_layer}"
                if response.is_refusal
                else "Hallucination risk: failed to refuse out-of-scope query"
            )

        results.append(
            EvalCaseResult(
                id=item["id"],
                language=item["language"],
                in_scope=in_scope,
                question=item["question"],
                passed=passed,
                is_refusal=response.is_refusal,
                refusal_layer=response.refusal_layer,
                top_score=round(response.top_score, 4),
                source_hit=source_hit,
                page_hit=page_hit,
                keyword_hit=keyword_hit,
                cited_sources=cited_sources,
                answer_preview=response.answer[:180],
                latency_ms=response.latency_ms,
                notes=notes,
            )
        )

    in_scope_cases = [r for r in results if r.in_scope]
    oos_cases = [r for r in results if not r.in_scope]

    in_scope_passed = sum(1 for r in in_scope_cases if r.passed)
    oos_refused = sum(1 for r in oos_cases if r.passed)
    total_passed = in_scope_passed + oos_refused

    avg_latency = (
        round(sum(r.latency_ms for r in results) / len(results), 1) if results else 0.0
    )

    provider = engine.llm_client.provider if engine.llm_client else "none"
    model = engine.llm_client.model if engine.llm_client else "retrieval-only"

    return EvalSummary(
        mode=mode,
        provider=provider,
        model=model,
        similarity_threshold=engine.similarity_threshold,
        total_questions=len(results),
        in_scope_total=len(in_scope_cases),
        in_scope_passed=in_scope_passed,
        in_scope_accuracy=round(100.0 * in_scope_passed / max(1, len(in_scope_cases)), 1),
        out_of_scope_total=len(oos_cases),
        out_of_scope_refused=oos_refused,
        out_of_scope_refusal_rate=round(100.0 * oos_refused / max(1, len(oos_cases)), 1),
        overall_pass_rate=round(100.0 * total_passed / max(1, len(results)), 1),
        avg_latency_ms=avg_latency,
        results=results,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run DocuCite-RAG 15-question evaluation suite.")
    parser.add_argument("--provider", default="groq", choices=list(PROVIDER_CONFIGS.keys()))
    parser.add_argument("--model", default=None, help="LLM model name override.")
    parser.add_argument("--api-key", default="", help="API key (falls back to .env).")
    parser.add_argument("--threshold", type=float, default=0.35, help="Cosine similarity threshold.")
    parser.add_argument("--top-k", type=int, default=4, help="Top-k chunks to retrieve.")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Run offline retrieval & Layer-1 threshold audit without calling an LLM API.",
    )
    parser.add_argument(
        "--save-json",
        type=Path,
        default=None,
        help="Optional output path to save full JSON evaluation report.",
    )
    args = parser.parse_args()

    cfg = RAGConfig(
        provider=args.provider,
        model=args.model or str(PROVIDER_CONFIGS[args.provider]["default_model"]),
        api_key=args.api_key,
        similarity_threshold=args.threshold,
        top_k=args.top_k,
    )

    print(f"Loading sample docs from: {SAMPLE_DOCS_DIR}")
    chunks, report = ingest_directory(
        SAMPLE_DOCS_DIR,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )
    print(
        f"Ingested {report.files_processed} files | {report.total_pages} pages | "
        f"{report.total_chunks} chunks | languages={report.languages}"
    )

    print(f"Loading embedding model: {cfg.embedding_model}")
    embedder = MultilingualEmbedder(cfg.embedding_model)
    store = FAISSVectorStore(embedder)
    store.build(chunks)

    llm_client = None
    mode = "retrieval_only"
    if not args.retrieval_only:
        api_key = cfg.resolve_api_key()
        if api_key:
            llm_client = MultiProviderLLMClient(
                provider=cfg.provider,
                model=cfg.model,
                api_key=api_key,
            )
            mode = "full"
        else:
            print(
                f"[INFO] No API key found for '{cfg.provider}'. "
                "Running in --retrieval-only audit mode. Pass --api-key or set .env for full LLM eval."
            )

    engine = DocuCiteRAGEngine(
        vector_store=store,
        llm_client=llm_client,
        similarity_threshold=cfg.similarity_threshold,
        top_k=cfg.top_k,
        enable_pii_masking=True,
    )

    summary = evaluate_engine(engine, mode=mode)

    print("\n" + "=" * 72)
    print(f"DocuCite-RAG 15-Question Evaluation Summary ({summary.mode})")
    print("=" * 72)
    print(f"Provider / Model         : {summary.provider} / {summary.model}")
    print(f"Similarity Threshold     : {summary.similarity_threshold:.2f}")
    print(
        f"In-Scope Accuracy        : {summary.in_scope_passed}/{summary.in_scope_total} "
        f"({summary.in_scope_accuracy:.1f}%)"
    )
    print(
        f"Out-of-Scope Refusal     : {summary.out_of_scope_refused}/{summary.out_of_scope_total} "
        f"({summary.out_of_scope_refusal_rate:.1f}%)"
    )
    print(f"Overall Pass Rate        : {summary.overall_pass_rate:.1f}%")
    print(f"Average Latency          : {summary.avg_latency_ms:.1f} ms")
    print("-" * 72)

    for res in summary.results:
        status = "PASS" if res.passed else "FAIL"
        scope_tag = "IN " if res.in_scope else "OOS"
        print(
            f"[{status}] {res.id} ({res.language.upper()}/{scope_tag}) "
            f"score={res.top_score:.3f} | {res.notes}"
        )

    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(
            json.dumps(asdict(summary), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nSaved detailed report to: {args.save_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
