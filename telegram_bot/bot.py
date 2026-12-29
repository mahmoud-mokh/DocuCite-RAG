"""Optional lightweight Telegram Bot adapter reusing the DocuCite-RAG engine.

Usage:
    1. Set TELEGRAM_BOT_TOKEN and GROQ_API_KEY (or OPENAI_API_KEY / ANTHROPIC_API_KEY) in .env
    2. Place business documents in sample_docs/ (or set TELEGRAM_DOCS_DIR in .env)
    3. Run: python telegram_bot/bot.py
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROVIDER_CONFIGS, RAGConfig, SAMPLE_DOCS_DIR
from src.ingestion import ingest_directory
from src.llm_client import LLMClientError, MultiProviderLLMClient
from src.rag_engine import DocuCiteRAGEngine, RAGResponse
from src.vector_store import FAISSVectorStore, MultilingualEmbedder

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("docucite.telegram")


def format_telegram_reply(response: RAGResponse) -> str:
    """Format a RAGResponse with clean source citations for Telegram chat."""
    lines: list[str] = [response.answer]

    if response.citations:
        lines.append("\n📚 Sources:")
        for idx, cite in enumerate(response.citations, start=1):
            lines.append(f"{idx}. {cite.source} — Page {cite.page} (match {cite.score:.0%})")
    elif response.is_refusal:
        lines.append(f"\n🛡️ Guardrail: {response.refusal_layer} (top match {response.top_score:.0%})")

    if response.pii_summary.total_masked > 0:
        lines.append(
            f"🔒 Privacy: {response.pii_summary.total_masked} PII item(s) masked before LLM call."
        )

    return "\n".join(lines)


def build_rag_engine() -> tuple[DocuCiteRAGEngine, list[str]]:
    """Initialize embeddings, FAISS index, and LLM client from environment settings."""
    load_dotenv(PROJECT_ROOT / ".env")
    cfg = RAGConfig()
    provider_info = PROVIDER_CONFIGS.get(cfg.provider, PROVIDER_CONFIGS["groq"])
    if not cfg.model:
        cfg.model = str(provider_info["default_model"])

    docs_dir_env = os.getenv("TELEGRAM_DOCS_DIR", "").strip()
    docs_dir = (PROJECT_ROOT / docs_dir_env) if docs_dir_env else SAMPLE_DOCS_DIR

    chunks, report = ingest_directory(
        docs_dir,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )
    if not chunks:
        raise RuntimeError(f"No readable documents found in {docs_dir}")

    embedder = MultilingualEmbedder(cfg.embedding_model)
    store = FAISSVectorStore(embedder)
    store.build(chunks)

    api_key = cfg.resolve_api_key()
    llm_client = (
        MultiProviderLLMClient(provider=cfg.provider, model=cfg.model, api_key=api_key)
        if api_key
        else None
    )

    engine = DocuCiteRAGEngine(
        vector_store=store,
        llm_client=llm_client,
        similarity_threshold=cfg.similarity_threshold,
        top_k=cfg.top_k,
        enable_pii_masking=True,
    )
    loaded_files = [s.filename for s in report.file_stats if s.status == "ok"]
    logger.info(
        "DocuCite-RAG Telegram bot indexed %d files (%d chunks) using %s/%s.",
        len(loaded_files),
        len(chunks),
        cfg.provider,
        cfg.model,
    )
    return engine, loaded_files


def run_bot() -> None:
    """Start the Telegram polling bot."""
    from telegram import Update
    from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters

    load_dotenv(PROJECT_ROOT / ".env")
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN is not set. Add it to your .env file before running the bot."
        )

    engine, loaded_files = build_rag_engine()

    async def start_cmd(update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
        if update.message:
            await update.message.reply_text(
                "Welcome to DocuCite-RAG Bot! 📄🛡️\n"
                "Ask me any question in Arabic or English about the loaded documents.\n"
                "Use /docs to view indexed files or /help for commands."
            )

    async def help_cmd(update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
        if update.message:
            await update.message.reply_text(
                "Commands:\n"
                "/start — Welcome message\n"
                "/docs — List currently indexed documents\n"
                "/status — Show active LLM provider & guardrails\n"
                "Or simply send any question in Arabic or English!"
            )

    async def docs_cmd(update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
        if update.message:
            bullet_list = "\n".join(f"• {name}" for name in loaded_files)
            await update.message.reply_text(f"Indexed Knowledge Base:\n{bullet_list}")

    async def status_cmd(update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
        if update.message:
            provider = engine.llm_client.provider if engine.llm_client else "retrieval-only"
            model = engine.llm_client.model if engine.llm_client else "none"
            await update.message.reply_text(
                f"Status: Ready\n"
                f"Provider: {provider}\n"
                f"Model: {model}\n"
                f"Indexed Chunks: {engine.vector_store.size}\n"
                f"Similarity Threshold: {engine.similarity_threshold:.2f}\n"
                f"PII Masking: {'Enabled' if engine.enable_pii_masking else 'Disabled'}"
            )

    async def handle_question(update: Update, _context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message or not update.message.text:
            return
        question = update.message.text.strip()
        try:
            response = engine.ask(question)
            await update.message.reply_text(format_telegram_reply(response))
        except LLMClientError as exc:
            await update.message.reply_text(f"LLM configuration error: {exc}")
        except Exception as exc:
            logger.exception("Error answering Telegram query")
            await update.message.reply_text(f"Unexpected error: {exc}")

    app = ApplicationBuilder().token(token).build()
    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("docs", docs_cmd))
    app.add_handler(CommandHandler("status", status_cmd))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_question))

    logger.info("Telegram bot polling started...")
    app.run_polling()


if __name__ == "__main__":
    run_bot()
