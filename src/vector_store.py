"""Local multilingual embeddings + FAISS cosine-similarity vector store."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Protocol

# On Windows, avoid OpenMP DLL conflicts between faiss-cpu, PyTorch, and MSYS64/MinGW on PATH.
if sys.platform == "win32":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    if "msys" in os.environ.get("PATH", "").lower():
        os.environ["PATH"] = os.pathsep.join(
            p for p in os.environ.get("PATH", "").split(os.pathsep)
            if "msys" not in p.lower() and "mingw" not in p.lower()
        )

import faiss
import numpy as np
from pydantic import BaseModel

from src.ingestion import DocumentChunk


class EmbedderProtocol(Protocol):
    """Minimal embedder interface so unit tests can inject a lightweight stub."""

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...


class MultilingualEmbedder:
    """Wrapper around SentenceTransformers supporting Arabic & English locally."""

    def __init__(self, model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._is_e5 = "e5" in model_name.lower()
        self._model = SentenceTransformer(model_name)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        formatted = [f"passage: {t}" for t in texts] if self._is_e5 else texts
        vectors = self._model.encode(
            formatted,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        formatted = f"query: {query}" if self._is_e5 else query
        vector = self._model.encode(
            [formatted],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vector, dtype=np.float32)


class RetrievedChunk(BaseModel):
    """A retrieved document chunk paired with its cosine similarity score."""

    chunk: DocumentChunk
    score: float
    rank: int


class FAISSVectorStore:
    """In-memory (and persistable) FAISS cosine-similarity index over DocumentChunks."""

    def __init__(self, embedder: EmbedderProtocol) -> None:
        self.embedder = embedder
        self.chunks: list[DocumentChunk] = []
        self.index: faiss.IndexFlatIP | None = None

    @property
    def size(self) -> int:
        return len(self.chunks)

    def build(self, chunks: list[DocumentChunk]) -> None:
        """Embed all chunks and build a normalized inner-product (cosine) FAISS index."""
        self.chunks = list(chunks)
        if not self.chunks:
            self.index = None
            return

        texts = [c.text for c in self.chunks]
        embeddings = self.embedder.embed_passages(texts)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(self.chunks):
            raise ValueError("Embedder returned unexpected embedding matrix shape.")

        # Ensure L2 normalization for exact cosine similarity via IndexFlatIP
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        faiss.normalize_L2(embeddings)

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        self.index = index

    def search(self, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        """Search for the top_k most semantically similar chunks to query."""
        if self.index is None or not self.chunks or not query.strip():
            return []

        q_vec = self.embedder.embed_query(query)
        q_vec = np.ascontiguousarray(q_vec, dtype=np.float32)
        if q_vec.ndim == 1:
            q_vec = q_vec.reshape(1, -1)
        faiss.normalize_L2(q_vec)

        k = min(max(1, top_k), len(self.chunks))
        scores, indices = self.index.search(q_vec, k)

        results: list[RetrievedChunk] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx < 0 or idx >= len(self.chunks):
                continue
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[int(idx)],
                    score=float(np.clip(score, -1.0, 1.0)),
                    rank=rank,
                )
            )
        return results

    def save(self, directory: Path) -> None:
        """Persist FAISS index and chunk metadata to disk."""
        if self.index is None:
            raise ValueError("Cannot save an empty vector store.")
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        payload = [c.model_dump() for c in self.chunks]
        (directory / "chunks.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def load(self, directory: Path) -> None:
        """Load persisted FAISS index and chunk metadata from disk."""
        index_path = directory / "index.faiss"
        chunks_path = directory / "chunks.json"
        if not index_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(f"Saved index not found in {directory}")
        self.index = faiss.read_index(str(index_path))
        raw = json.loads(chunks_path.read_text(encoding="utf-8"))
        self.chunks = [DocumentChunk.model_validate(item) for item in raw]
