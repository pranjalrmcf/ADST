"""Unit tests: memory retriever (deterministic logic only, MCP mocked)."""
import pytest
from unittest.mock import AsyncMock, MagicMock
from src.core.types import DatasetFingerprint
from src.memory.retriever import MemoryRetriever, RetrievedMemory


def _make_fingerprint(sha256="abc123", task_type="classification"):
    return DatasetFingerprint(
        sha256=sha256, n_rows=1000, n_cols=10, task_type=task_type,
        target_dtype="int64", class_imbalance=0.3,
        numeric_ratio=0.8, categorical_ratio=0.2, missing_ratio=0.05,
        feature_summary="Dataset with 1000 rows, 9 features.",
    )


def _make_settings():
    cfg = MagicMock()
    cfg.memory.fingerprint_weight   = 0.6
    cfg.memory.top_k_retrieval      = 5
    cfg.memory.min_experience_score = 0.3
    cfg.memory.episodic_collection  = "adst_episodes"
    return cfg


@pytest.mark.asyncio
async def test_exact_fingerprint_match_returned_first():
    """When exact SHA-256 match exists, it should appear with fp_match=True."""
    mcp = MagicMock()
    mcp.call_tool = AsyncMock(side_effect=[
        # get_by_id returns a match
        {
            "document": "Past credit risk analysis.",
            "metadata": {
                "sha256": "abc123",
                "task_type": "classification",
                "experience_score": 0.85,
                "n_rows": 1000,
                "n_cols": 10,
            },
        },
        # retrieve_similar returns empty
        [],
    ])

    retriever = MemoryRetriever(mcp, _make_settings())
    fp = _make_fingerprint()
    results = await retriever.retrieve(fp, "predict loan defaults", "classification")

    assert len(results) >= 1
    assert results[0].fp_match is True
    assert results[0].experience_score == 0.85


@pytest.mark.asyncio
async def test_low_experience_score_filtered_out():
    """Episodes with experience_score < min are excluded."""
    mcp = MagicMock()
    mcp.call_tool = AsyncMock(side_effect=[
        # get_by_id: low-quality episode
        {
            "document": "Poor run.",
            "metadata": {"experience_score": 0.1, "task_type": "classification"},
        },
        # retrieve_similar: also low quality
        [
            {
                "document": "Another poor run.",
                "metadata": {"experience_score": 0.2, "sha256": "xyz", "task_type": "classification"},
                "similarity_score": 0.9,
            }
        ],
    ])

    retriever = MemoryRetriever(mcp, _make_settings())
    fp = _make_fingerprint()
    results = await retriever.retrieve(fp, "test query", "classification")
    assert len(results) == 0   # all filtered out


@pytest.mark.asyncio
async def test_empty_collection_returns_empty():
    mcp = MagicMock()
    mcp.call_tool = AsyncMock(side_effect=[None, []])

    retriever = MemoryRetriever(mcp, _make_settings())
    fp = _make_fingerprint()
    results = await retriever.retrieve(fp, "test query", "classification")
    assert results == []


@pytest.mark.asyncio
async def test_combined_score_ordering():
    """Higher combined_score items should come first."""
    mcp = MagicMock()
    mcp.call_tool = AsyncMock(side_effect=[
        None,  # no exact match
        [
            {
                "document": "High similarity episode.",
                "metadata": {"sha256": "aaa", "experience_score": 0.9,
                             "task_type": "classification", "n_rows": 1000, "n_cols": 10},
                "similarity_score": 0.95,
            },
            {
                "document": "Low similarity episode.",
                "metadata": {"sha256": "bbb", "experience_score": 0.8,
                             "task_type": "classification", "n_rows": 500, "n_cols": 5},
                "similarity_score": 0.40,
            },
        ],
    ])

    retriever = MemoryRetriever(mcp, _make_settings())
    fp = _make_fingerprint()
    results = await retriever.retrieve(fp, "test query", "classification")
    assert len(results) == 2
    assert results[0].combined_score >= results[1].combined_score
