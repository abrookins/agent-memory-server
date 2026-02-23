"""Tests for index_manager.py."""

import pytest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from agent_memory_server.index_manager import IndexManager
from agent_memory_server.lancedb_adapter import LanceDBVectorStoreAdapter
from agent_memory_server.models import MemoryRecord, MemoryTypeEnum
from agent_memory_server.storage_backend import MarkdownStorageBackend


@pytest.fixture
def storage_backend(tmp_path):
    """Create a temporary storage backend."""
    return MarkdownStorageBackend(tmp_path, memories_dir="memories")


@pytest.fixture
def lancedb_adapter(tmp_path):
    """Create a LanceDB adapter for testing."""
    return LanceDBVectorStoreAdapter(
        db_path=str(tmp_path / "lancedb"),
        embedding_model="all-MiniLM-L6-v2",
    )


@pytest.fixture
def index_manager(storage_backend, lancedb_adapter):
    """Create an IndexManager instance."""
    return IndexManager(storage_backend, lancedb_adapter)


@pytest.fixture
def sample_memories():
    """Create sample memory records."""
    return [
        MemoryRecord(
            id="memory-1",
            text="Python is a programming language.",
            memory_type=MemoryTypeEnum.SEMANTIC,
            namespace="test",
        ),
        MemoryRecord(
            id="memory-2",
            text="JavaScript is used for web development.",
            memory_type=MemoryTypeEnum.SEMANTIC,
            namespace="test",
        ),
        MemoryRecord(
            id="memory-3",
            text="Machine learning uses algorithms to learn from data.",
            memory_type=MemoryTypeEnum.EPISODIC,
            namespace="test",
        ),
    ]


class TestIndexManager:
    """Tests for IndexManager class."""

    @pytest.mark.asyncio
    async def test_rebuild_index_empty_storage(self, index_manager):
        """Test rebuilding index with empty storage."""
        count = await index_manager.rebuild_index()
        assert count == 0

    @pytest.mark.asyncio
    async def test_rebuild_index_with_memories(
        self, index_manager, storage_backend, sample_memories
    ):
        """Test rebuilding index with memories in storage."""
        # Save memories to storage
        for memory in sample_memories:
            await storage_backend.save(memory)

        # Rebuild index
        count = await index_manager.rebuild_index(batch_size=2)
        assert count == 3

        # Verify memories are searchable
        results = await index_manager.lancedb.search_memories(
            query="programming language",
            limit=10,
        )
        assert len(results.memories) > 0

    @pytest.mark.asyncio
    async def test_rebuild_index_clears_existing(
        self, index_manager, storage_backend, lancedb_adapter, sample_memories
    ):
        """Test that rebuild clears existing index."""
        # Add one memory directly to index
        await lancedb_adapter.add_memories([sample_memories[0]])
        initial_count = await lancedb_adapter.count_memories()
        assert initial_count == 1

        # Save different memories to storage
        await storage_backend.save(sample_memories[1])
        await storage_backend.save(sample_memories[2])

        # Rebuild should clear and reindex only storage contents
        count = await index_manager.rebuild_index()
        assert count == 2

        final_count = await lancedb_adapter.count_memories()
        assert final_count == 2

    @pytest.mark.asyncio
    async def test_index_memory(self, index_manager, sample_memories):
        """Test indexing a single memory."""
        await index_manager.index_memory(sample_memories[0])

        # Verify it's searchable
        results = await index_manager.lancedb.search_memories(
            query="Python programming",
            limit=5,
        )
        assert len(results.memories) >= 1

    @pytest.mark.asyncio
    async def test_remove_from_index(
        self, index_manager, lancedb_adapter, sample_memories
    ):
        """Test removing a memory from the index."""
        # Add memories
        await lancedb_adapter.add_memories(sample_memories)
        initial_count = await lancedb_adapter.count_memories()
        assert initial_count == 3

        # Remove one
        await index_manager.remove_from_index("memory-1")

        final_count = await lancedb_adapter.count_memories()
        assert final_count == 2

    @pytest.mark.asyncio
    async def test_get_index_stats(
        self, index_manager, storage_backend, lancedb_adapter, sample_memories
    ):
        """Test getting index statistics."""
        # Save to storage
        for memory in sample_memories:
            await storage_backend.save(memory)

        # Index only 2 of 3
        await lancedb_adapter.add_memories(sample_memories[:2])

        stats = await index_manager.get_index_stats()
        assert stats["storage_files"] == 3
        assert stats["indexed_count"] == 2
        assert stats["in_sync"] is False

    @pytest.mark.asyncio
    async def test_get_index_stats_in_sync(
        self, index_manager, storage_backend, lancedb_adapter, sample_memories
    ):
        """Test stats when storage and index are in sync."""
        for memory in sample_memories:
            await storage_backend.save(memory)
        await lancedb_adapter.add_memories(sample_memories)

        stats = await index_manager.get_index_stats()
        assert stats["in_sync"] is True

    @pytest.mark.asyncio
    async def test_clear_index_handles_errors(self, storage_backend, sample_memories):
        """Test that _clear_index handles errors gracefully."""
        # Create a mock lancedb adapter that raises an error
        mock_adapter = MagicMock(spec=LanceDBVectorStoreAdapter)
        mock_adapter.db = MagicMock()
        mock_adapter.db.table_names.side_effect = Exception("DB error")

        index_manager = IndexManager(storage_backend, mock_adapter)

        # Save memories to storage
        await storage_backend.save(sample_memories[0])

        # _clear_index should catch the exception and log a warning
        # (it's called internally by rebuild_index)
        # Since the mock doesn't support add_memories properly, we call _clear_index directly
        await index_manager._clear_index()
        # Should not raise, just log warning

