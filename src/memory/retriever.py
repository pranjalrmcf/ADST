"""
src/memory/retriever.py
-----------------------
Top-K memory retrieval with dataset fingerprint weighting.

Retrieval strategy (determinism-first):
  Step 1  Exact fingerprint match (SHA-256) — returns immediately if found.
          Weight: settings.memory.fingerprint_weight (default 0.6).
  Step 2  Semantic similarity query via ChromaDB cosine distance.
          Weight: 1 - fingerprint_weight (default 0.4).
  Step 3  Metadata pre-filtering: only retrieve episodes matching
          task_type to avoid cross-domain noise.
  Step 4  Score fusion: combined_score = fp_score * fp_weight + sem_score * sem_weight.
  Step 5  Filter out episodes with experience_score < min_experience_score.
  Step 6  Return top-K sorted by combined_score descending.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.core.logging import get_logger
from src.core.types import DatasetFingerprint

log = get_logger(__name__)


@dataclass
class RetrievedMemory:
    document:          str
    metadata:          dict[str, Any]
    similarity_score:  float          # raw ChromaDB cosine similarity
    fp_match:          bool           # True if SHA-256 matched exactly
    combined_score:    float          # weighted fusion score
    experience_score:  float          # stored quality score (0.0–1.0)


class MemoryRetriever:
    """
    Orchestrates fingerprint + semantic retrieval.
    Depends on the Memory MCP server (via MCPRegistry).
    """

    def __init__(self, mcp: Any, settings: Any) -> None:
        self.mcp          = mcp
        self.fp_weight    = settings.memory.fingerprint_weight
        self.sem_weight   = 1.0 - self.fp_weight
        self.top_k        = settings.memory.top_k_retrieval
        self.min_score    = settings.memory.min_experience_score
        self.episodic_col = settings.memory.episodic_collection

    async def retrieve(
        self,
        fingerprint: DatasetFingerprint,
        user_question: str,
        task_type: str,
        k: int | None = None,
    ) -> list[RetrievedMemory]:
        """
        Retrieve top-K relevant past analyses.

        Parameters
        ----------
        fingerprint    Fingerprint of the current dataset.
        user_question  Business question (used for semantic query).
        task_type      'classification' | 'regression' — used as metadata filter.
        k              Override top-K (defaults to settings.memory.top_k_retrieval).
        """
        top_k = k or self.top_k

        # ── Step 1: Exact fingerprint lookup ──────────────────────────────────
        exact_match = await self.mcp.call_tool(
            "memory", "get_by_id",
            collection=self.episodic_col,
            id=fingerprint.sha256,
        )

        fp_hit: RetrievedMemory | None = None
        if exact_match:
            meta = exact_match.get("metadata", {})
            exp_score = float(meta.get("experience_score", 0.0))
            if exp_score >= self.min_score:
                fp_hit = RetrievedMemory(
                    document=exact_match.get("document", ""),
                    metadata=meta,
                    similarity_score=1.0,
                    fp_match=True,
                    combined_score=self.fp_weight * 1.0 + self.sem_weight * 1.0,
                    experience_score=exp_score,
                )
                log.info("retriever.exact_fingerprint_hit", sha256=fingerprint.sha256[:12])

        # ── Step 2: Semantic retrieval ────────────────────────────────────────
        # Compose query from fingerprint summary + user question
        query_text = f"{fingerprint.feature_summary} Objective: {user_question}"

        # Filter by task_type to avoid cross-domain results
        filters = {"task_type": task_type} if task_type != "unknown" else None

        sem_results = await self.mcp.call_tool(
            "memory", "retrieve_similar",
            collection=self.episodic_col,
            query=query_text,
            k=top_k * 2,   # over-fetch before experience score filtering
            filters=filters,
        )

        # ── Step 3: Build scored list ─────────────────────────────────────────
        memories: list[RetrievedMemory] = []
        seen_ids: set[str] = set()

        if fp_hit:
            memories.append(fp_hit)
            seen_ids.add(fingerprint.sha256)

        for item in sem_results:
            meta       = item.get("metadata", {})
            doc_id     = meta.get("sha256", "")
            sem_score  = float(item.get("similarity_score", 0.0))
            exp_score  = float(meta.get("experience_score", 0.0))

            if exp_score < self.min_score:
                continue
            if doc_id in seen_ids:
                continue

            # Bonus for partial fingerprint match (same shape)
            fp_bonus = 0.0
            if meta.get("n_rows") == fingerprint.n_rows and meta.get("n_cols") == fingerprint.n_cols:
                fp_bonus = 0.10

            combined = min(
                self.fp_weight * fp_bonus + self.sem_weight * sem_score,
                1.0,
            )

            memories.append(RetrievedMemory(
                document=item.get("document", ""),
                metadata=meta,
                similarity_score=sem_score,
                fp_match=False,
                combined_score=combined,
                experience_score=exp_score,
            ))
            seen_ids.add(doc_id)

        # ── Step 4: Rank and truncate ─────────────────────────────────────────
        memories.sort(key=lambda m: m.combined_score, reverse=True)
        result = memories[:top_k]

        log.info(
            "retriever.done",
            candidates=len(memories),
            returned=len(result),
            fp_hit=fp_hit is not None,
        )
        return result
