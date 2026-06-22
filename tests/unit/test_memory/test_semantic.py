"""Unit tests: semantic memory seeding."""
import pytest
from unittest.mock import AsyncMock, MagicMock, call
from src.memory.semantic import SemanticMemory, SEED_KNOWLEDGE


@pytest.mark.asyncio
async def test_seeds_when_empty():
    mcp = MagicMock()
    mcp.call_tool = AsyncMock(side_effect=[
        {"count": 0},                           # count_documents -> empty
        *[{"id": item["id"]} for item in SEED_KNOWLEDGE],  # store_memory x N
    ])
    settings = MagicMock()
    settings.memory.semantic_collection = "adst_knowledge"

    mem = SemanticMemory(mcp, settings)
    await mem.ensure_seeded()

    # First call should be count_documents
    first_call = mcp.call_tool.call_args_list[0]
    assert first_call[0][1] == "count_documents"

    # Should have stored all seed items
    store_calls = [c for c in mcp.call_tool.call_args_list
                   if c[0][1] == "store_memory"]
    assert len(store_calls) == len(SEED_KNOWLEDGE)


@pytest.mark.asyncio
async def test_does_not_reseed_when_populated():
    mcp = MagicMock()
    mcp.call_tool = AsyncMock(return_value={"count": 10})  # already has data

    settings = MagicMock()
    settings.memory.semantic_collection = "adst_knowledge"

    mem = SemanticMemory(mcp, settings)
    await mem.ensure_seeded()

    # Should only call count_documents, no store_memory
    store_calls = [c for c in mcp.call_tool.call_args_list
                   if len(c[0]) > 1 and c[0][1] == "store_memory"]
    assert len(store_calls) == 0


@pytest.mark.asyncio
async def test_seeded_flag_prevents_double_seed():
    mcp = MagicMock()
    mcp.call_tool = AsyncMock(side_effect=[
        {"count": 0},
        *[{"id": item["id"]} for item in SEED_KNOWLEDGE],
        {"count": len(SEED_KNOWLEDGE)},   # second ensure_seeded check (should not call)
    ])
    settings = MagicMock()
    settings.memory.semantic_collection = "adst_knowledge"

    mem = SemanticMemory(mcp, settings)
    await mem.ensure_seeded()
    await mem.ensure_seeded()   # second call should be no-op (flag set)

    # count_documents called exactly once
    count_calls = [c for c in mcp.call_tool.call_args_list
                   if len(c[0]) > 1 and c[0][1] == "count_documents"]
    assert len(count_calls) == 1


def test_seed_knowledge_all_have_required_fields():
    for item in SEED_KNOWLEDGE:
        assert "id" in item
        assert "document" in item
        assert "metadata" in item
        assert "category" in item["metadata"]
        assert len(item["document"]) > 20, f"Seed item '{item['id']}' document too short"
