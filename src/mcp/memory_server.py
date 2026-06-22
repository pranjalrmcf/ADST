"""
src/mcp/memory_server.py
------------------------
Memory MCP Server — ChromaDB vector store tools.

Tools exposed:
  store_memory(collection, document, metadata, id?) -> {id}
  retrieve_similar(collection, query, k, filters?)  -> list[{doc, meta, score}]
  delete_memory(collection, id)                     -> {success}
  list_collections()                                -> list[str]
  count_documents(collection)                       -> {count}
  get_by_id(collection, id)                         -> {doc, meta} | None
"""

from __future__ import annotations

from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.mcp.base_server import BaseMCPServer
from src.core.exceptions import MCPError
from src.core.logging import get_logger
from src.memory.embedder import OllamaEmbedder

log = get_logger(__name__)


class MemoryMCPServer(BaseMCPServer):
    server_name = "memory"

    def __init__(self, settings: Any) -> None:
        self.settings  = settings
        self.embedder  = OllamaEmbedder(settings)
        self._client   = chromadb.PersistentClient(
            path=settings.paths.chroma_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        log.info("memory_mcp.init", chroma_dir=settings.paths.chroma_dir)

    @property
    def tools(self) -> list[str]:
        return [
            "store_memory", "retrieve_similar", "delete_memory",
            "list_collections", "count_documents", "get_by_id",
        ]

    async def call(self, tool: str, **kwargs: Any) -> Any:
        await self._validate_tool(tool)
        dispatch = {
            "store_memory":      self._store_memory,
            "retrieve_similar":  self._retrieve_similar,
            "delete_memory":     self._delete_memory,
            "list_collections":  self._list_collections,
            "count_documents":   self._count_documents,
            "get_by_id":         self._get_by_id,
        }
        try:
            return await dispatch[tool](**kwargs)
        except MCPError:
            raise
        except Exception as exc:
            raise MCPError("memory", tool, str(exc)) from exc

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _get_collection(self, name: str) -> chromadb.Collection:
        return self._client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )

    # ── Tool implementations ─────────────────────────────────────────────────

    async def _store_memory(
        self,
        collection: str,
        document: str,
        metadata: dict[str, Any],
        id: str | None = None,
    ) -> dict[str, Any]:
        import uuid
        doc_id    = id or str(uuid.uuid4())
        embedding = await self.embedder.embed(document)
        col       = self._get_collection(collection)

        # ChromaDB metadata values must be str | int | float | bool
        safe_meta = _sanitise_metadata(metadata)

        col.upsert(
            ids=[doc_id],
            documents=[document],
            embeddings=[embedding],
            metadatas=[safe_meta],
        )
        log.debug("memory_mcp.stored", collection=collection, id=doc_id)
        return {"id": doc_id, "collection": collection}

    async def _retrieve_similar(
        self,
        collection: str,
        query: str,
        k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        col = self._get_collection(collection)

        # Check collection isn't empty before querying
        if col.count() == 0:
            log.debug("memory_mcp.empty_collection", collection=collection)
            return []

        embedding = await self.embedder.embed(query)
        where     = filters if filters else None
        k_actual  = min(k, col.count())

        results = col.query(
            query_embeddings=[embedding],
            n_results=k_actual,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        output = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            output.append({
                "document":        doc,
                "metadata":        meta,
                "similarity_score": float(1.0 - dist),  # cosine: distance -> similarity
            })

        log.debug("memory_mcp.retrieved", collection=collection, k=k_actual, found=len(output))
        return output

    async def _delete_memory(self, collection: str, id: str) -> dict[str, Any]:
        col = self._get_collection(collection)
        col.delete(ids=[id])
        return {"success": True, "id": id}

    async def _list_collections(self) -> list[str]:
        return [c.name for c in self._client.list_collections()]

    async def _count_documents(self, collection: str) -> dict[str, Any]:
        col = self._get_collection(collection)
        return {"count": col.count(), "collection": collection}

    async def _get_by_id(
        self, collection: str, id: str
    ) -> dict[str, Any] | None:
        col     = self._get_collection(collection)
        results = col.get(ids=[id], include=["documents", "metadatas"])
        if not results["ids"]:
            return None
        return {
            "id":       id,
            "document": results["documents"][0],
            "metadata": results["metadatas"][0],
        }


def _sanitise_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    """
    ChromaDB only accepts str | int | float | bool as metadata values.
    Convert anything else to string.
    """
    safe = {}
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool)):
            safe[k] = v
        elif v is None:
            safe[k] = ""
        else:
            import json
            try:
                safe[k] = json.dumps(v)
            except Exception:
                safe[k] = str(v)
    return safe
