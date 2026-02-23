"""Tests for memory_store.py."""

import pytest
from datetime import UTC, datetime

from agent_memory_server.lancedb_adapter import LanceDBVectorStoreAdapter
from agent_memory_server.memory_store import MemoryStore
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
def memory_store(storage_backend, lancedb_adapter):
    """Create a MemoryStore instance."""
    return MemoryStore(storage_backend, lancedb_adapter)


@pytest.fixture
def sample_memories():
    """Create sample memory records."""
    return [
        MemoryRecord(
            id="memory-1",
            text="Python is a versatile programming language.",
            memory_type=MemoryTypeEnum.SEMANTIC,
            namespace="test",
            user_id="user1",
            topics=["python", "programming"],
        ),
        MemoryRecord(
            id="memory-2",
            text="JavaScript is used for web development.",
            memory_type=MemoryTypeEnum.SEMANTIC,
            namespace="test",
            user_id="user1",
            topics=["javascript", "web"],
        ),
        MemoryRecord(
            id="memory-3",
            text="Machine learning uses algorithms to learn from data.",
            memory_type=MemoryTypeEnum.EPISODIC,
            namespace="prod",
            user_id="user2",
            topics=["ml", "data"],
        ),
    ]


class TestMemoryStore:
    """Tests for MemoryStore class."""

    @pytest.mark.asyncio
    async def test_add_memories(self, memory_store, sample_memories):
        """Test adding memories to the store."""
        ids = await memory_store.add_memories(sample_memories)
        assert ids == ["memory-1", "memory-2", "memory-3"]

        # Verify they're searchable
        results = await memory_store.search_memories(
            query="programming language",
            limit=10,
        )
        assert len(results.memories) > 0

    @pytest.mark.asyncio
    async def test_add_memories_empty(self, memory_store):
        """Test adding empty list returns empty list."""
        ids = await memory_store.add_memories([])
        assert ids == []

    @pytest.mark.asyncio
    async def test_search_memories(self, memory_store, sample_memories):
        """Test searching memories."""
        await memory_store.add_memories(sample_memories)

        results = await memory_store.search_memories(
            query="web development JavaScript",
            limit=5,
        )
        assert len(results.memories) >= 1
        # JavaScript memory should be most relevant
        ids = [m.id for m in results.memories]
        assert "memory-2" in ids

    @pytest.mark.asyncio
    async def test_get_memory(self, memory_store, sample_memories):
        """Test getting a memory by ID."""
        await memory_store.add_memories(sample_memories)

        memory = await memory_store.get_memory("memory-1")
        assert memory is not None
        assert memory.id == "memory-1"
        assert memory.text == "Python is a versatile programming language."

    @pytest.mark.asyncio
    async def test_get_memory_not_found(self, memory_store):
        """Test getting a nonexistent memory returns None."""
        memory = await memory_store.get_memory("nonexistent")
        assert memory is None

    @pytest.mark.asyncio
    async def test_delete_memories(self, memory_store, sample_memories):
        """Test deleting memories."""
        await memory_store.add_memories(sample_memories)

        deleted = await memory_store.delete_memories(["memory-1", "memory-2"])
        assert deleted == 2

        # Verify deleted from storage
        assert await memory_store.get_memory("memory-1") is None
        assert await memory_store.get_memory("memory-2") is None

        # Verify memory-3 still exists
        assert await memory_store.get_memory("memory-3") is not None

    @pytest.mark.asyncio
    async def test_delete_memories_empty(self, memory_store):
        """Test deleting empty list returns 0."""
        deleted = await memory_store.delete_memories([])
        assert deleted == 0

    @pytest.mark.asyncio
    async def test_update_memories(self, memory_store, sample_memories):
        """Test updating memories."""
        await memory_store.add_memories(sample_memories[:1])

        # Update the memory
        updated_memory = MemoryRecord(
            id="memory-1",
            text="Python is the best programming language for data science.",
            memory_type=MemoryTypeEnum.SEMANTIC,
            namespace="test",
            user_id="user1",
            topics=["python", "data science"],
        )
        count = await memory_store.update_memories([updated_memory])
        assert count == 1

        # Verify update in storage
        loaded = await memory_store.get_memory("memory-1")
        assert loaded is not None
        assert "data science" in loaded.text

    @pytest.mark.asyncio
    async def test_update_memories_empty(self, memory_store):
        """Test updating empty list returns 0."""
        count = await memory_store.update_memories([])
        assert count == 0

    @pytest.mark.asyncio
    async def test_list_memories(self, memory_store, sample_memories):
        """Test listing memories without search query."""
        await memory_store.add_memories(sample_memories)

        results = await memory_store.list_memories(limit=10)
        assert len(results.memories) == 3

    @pytest.mark.asyncio
    async def test_count_memories(self, memory_store, sample_memories):
        """Test counting memories."""
        await memory_store.add_memories(sample_memories)

        count = await memory_store.count_memories()
        assert count == 3

    @pytest.mark.asyncio
    async def test_count_memories_with_filter(self, memory_store, sample_memories):
        """Test counting memories with namespace filter."""
        await memory_store.add_memories(sample_memories)

        count = await memory_store.count_memories(namespace="test")
        assert count == 2

        count = await memory_store.count_memories(namespace="prod")
        assert count == 1

    @pytest.mark.asyncio
    async def test_rebuild_index(self, memory_store, sample_memories, storage_backend):
        """Test rebuilding the index from storage."""
        # Save directly to storage without indexing
        for memory in sample_memories:
            await storage_backend.save(memory)

        # Initially, search returns nothing (not indexed)
        results = await memory_store.search_memories(query="Python", limit=10)
        # May return 0 if table doesn't exist yet

        # Rebuild index
        count = await memory_store.rebuild_index(batch_size=2)
        assert count == 3

        # Now search should work
        results = await memory_store.search_memories(query="Python", limit=10)
        assert len(results.memories) > 0

    @pytest.mark.asyncio
    async def test_get_stats(self, memory_store, sample_memories):
        """Test getting store statistics."""
        await memory_store.add_memories(sample_memories)

        stats = await memory_store.get_stats()
        assert stats["storage"]["files"] == 3
        assert stats["index"]["count"] == 3
        assert stats["in_sync"] is True

    @pytest.mark.asyncio
    async def test_get_stats_out_of_sync(
        self, memory_store, storage_backend, sample_memories
    ):
        """Test stats when storage and index are out of sync."""
        # Save to storage only
        for memory in sample_memories:
            await storage_backend.save(memory)

        stats = await memory_store.get_stats()
        assert stats["storage"]["files"] == 3
        assert stats["index"]["count"] == 0
        assert stats["in_sync"] is False


class TestMemoryStoreFactory:
    """Tests for the MemoryStore factory function."""

    def test_create_markdown_memory_store(self, tmp_path, monkeypatch):
        """Test creating MemoryStore via factory function."""
        from agent_memory_server.config import settings
        from agent_memory_server.memory_store import MemoryStore
        from agent_memory_server.vectorstore_factory import create_markdown_memory_store

        # Configure temporary paths
        monkeypatch.setattr(settings, "markdown_storage_path", str(tmp_path))
        monkeypatch.setattr(settings, "markdown_memories_dir", "memories")
        monkeypatch.setattr(settings, "lancedb_path", str(tmp_path / "lancedb"))

        store = create_markdown_memory_store()

        assert isinstance(store, MemoryStore)
        assert store.storage is not None
        assert store.vector_store is not None

    def test_create_vectorstore_adapter_with_markdown_backend(
        self, tmp_path, monkeypatch
    ):
        """Test that create_vectorstore_adapter returns MemoryStore when storage_backend=markdown."""
        from agent_memory_server.config import settings
        from agent_memory_server.memory_store import MemoryStore
        from agent_memory_server.vectorstore_factory import create_vectorstore_adapter

        # Configure for markdown storage backend
        monkeypatch.setattr(settings, "storage_backend", "markdown")
        monkeypatch.setattr(settings, "markdown_storage_path", str(tmp_path))
        monkeypatch.setattr(settings, "markdown_memories_dir", "memories")
        monkeypatch.setattr(settings, "lancedb_path", str(tmp_path / "lancedb"))

        adapter = create_vectorstore_adapter()

        assert isinstance(adapter, MemoryStore)

    @pytest.mark.asyncio
    async def test_memory_store_inherits_from_base(self, memory_store):
        """Test that MemoryStore can be used as a VectorStoreAdapter."""
        from agent_memory_server.vectorstore_adapter import MemoryVectorStoreBase

        assert isinstance(memory_store, MemoryVectorStoreBase)
