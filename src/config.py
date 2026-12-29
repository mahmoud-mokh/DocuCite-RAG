"""Configuration constants and runtime settings for DocuCite-RAG."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DOCS_DIR = PROJECT_ROOT / "sample_docs"
EVAL_DATASET_PATH = PROJECT_ROOT / "eval" / "eval_dataset.json"

load_dotenv(PROJECT_ROOT / ".env")

GROQ_BASE_URL = "https://api.groq.com/openai/v1"

PROVIDER_CONFIGS: dict[str, dict[str, object]] = {
    "groq": {
        "label": "Groq (Default — Fast & Free Tier)",
        "env_var": "GROQ_API_KEY",
        "models": [
            "llama-3.3-70b-versatile",
            "qwen/qwen3-32b",
            "openai/gpt-oss-120b",
        ],
        "default_model": "llama-3.3-70b-versatile",
        "help_url": "https://console.groq.com/keys",
    },
    "openai": {
        "label": "OpenAI",
        "env_var": "OPENAI_API_KEY",
        "models": [
            "gpt-4o-mini",
            "gpt-4o",
        ],
        "default_model": "gpt-4o-mini",
        "help_url": "https://platform.openai.com/api-keys",
    },
    "anthropic": {
        "label": "Anthropic Claude",
        "env_var": "ANTHROPIC_API_KEY",
        "models": [
            "claude-sonnet-4-20250514",
            "claude-3-5-haiku-20241022",
        ],
        "default_model": "claude-sonnet-4-20250514",
        "help_url": "https://console.anthropic.com/settings/keys",
    },
}

EMBEDDING_MODELS: list[str] = [
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "intfloat/multilingual-e5-small",
]

MAX_UPLOAD_FILES = 10
SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt")


@dataclass
class RAGConfig:
    """Runtime configuration for ingestion, retrieval, privacy, and generation."""

    provider: str = field(default_factory=lambda: os.getenv("DEFAULT_PROVIDER", "groq").lower())
    model: str = field(default_factory=lambda: os.getenv("DEFAULT_GROQ_MODEL", "llama-3.3-70b-versatile"))
    api_key: str = ""
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        )
    )
    chunk_size: int = 700
    chunk_overlap: int = 120
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "4")))
    similarity_threshold: float = field(
        default_factory=lambda: float(os.getenv("SIMILARITY_THRESHOLD", "0.35"))
    )
    enable_pii_masking: bool = True
    temperature: float = 0.0
    max_tokens: int = 800

    def resolve_api_key(self) -> str:
        """Return explicit API key or fall back to environment variable for the provider."""
        if self.api_key and self.api_key.strip():
            return self.api_key.strip()
        provider_info = PROVIDER_CONFIGS.get(self.provider, {})
        env_var = str(provider_info.get("env_var", ""))
        return os.getenv(env_var, "").strip() if env_var else ""
