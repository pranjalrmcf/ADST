"""
src/memory/embedder.py
----------------------
Local embedding via Ollama nomic-embed-text model.

All embeddings are produced locally — no external API calls.
Falls back to a simple TF-IDF hash embedding if Ollama is unavailable
(useful for unit tests / CI without a running Ollama instance).
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

from src.core.logging import get_logger

log = get_logger(__name__)

_EMBEDDING_DIM = 768   # nomic-embed-text output dimension


class OllamaEmbedder:
    """
    Wraps Ollama's embedding endpoint.
    Caches embeddings in memory for the lifetime of the process.
    """

    def __init__(self, settings: Any) -> None:
        self.base_url    = settings.ollama.base_url
        self.model       = settings.ollama.embedding_model
        self.timeout     = settings.ollama.request_timeout
        self._cache: dict[str, list[float]] = {}

    async def embed(self, text: str) -> list[float]:
        """
        Return embedding vector for a single text string.
        Caches by text hash to avoid re-embedding identical strings.
        """
        cache_key = hashlib.md5(text.encode()).hexdigest()
        if cache_key in self._cache:
            return self._cache[cache_key]

        try:
            import httpx
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                # Try new Ollama API endpoint first (/api/embed, Ollama >= 0.1.26)
                # Fall back to legacy /api/embeddings if 404
                try:
                    response = await client.post(
                        f"{self.base_url}/api/embed",
                        json={"model": self.model, "input": text},
                    )
                    response.raise_for_status()
                    data = response.json()
                    embedding = data.get("embeddings", [data.get("embedding", [])])[0]
                except Exception:
                    response = await client.post(
                        f"{self.base_url}/api/embeddings",
                        json={"model": self.model, "prompt": text},
                    )
                    response.raise_for_status()
                    embedding = response.json()["embedding"]
        except Exception as exc:
            log.warning(
                "embedder.ollama_unavailable",
                error=str(exc),
                fallback="hash_embedding",
            )
            embedding = _hash_embedding(text, dim=_EMBEDDING_DIM)

        self._cache[cache_key] = embedding
        return embedding

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts, returning embeddings in the same order."""
        results = []
        for text in texts:
            emb = await self.embed(text)
            results.append(emb)
        return results


def _hash_embedding(text: str, dim: int = _EMBEDDING_DIM) -> list[float]:
    """
    Deterministic hash-based fallback embedding.
    Not semantically meaningful — only used when Ollama is unavailable.
    Produces a unit-normalised vector derived from SHA-256 of the text.
    """
    digest = hashlib.sha256(text.encode()).digest()
    # Repeat digest to fill dim floats
    rng    = np.random.default_rng(seed=int.from_bytes(digest[:8], "big"))
    vec    = rng.standard_normal(dim).astype(np.float32)
    norm   = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec.tolist()
