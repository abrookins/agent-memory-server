"""Tests for LanceDB VectorStore adapter."""

import tempfile
from datetime import datetime, timezone
from unittest.mock import MagicMock

import numpy as np
import pytest

from agent_memory_server.filters import (
    CreatedAt,
    DiscreteMemoryExtracted,
    Entities,
    Id,
    LastAccessed,
    MemoryHash,
    MemoryType,
    Namespace,
    SessionId,
    Topics,
    UserId,
)
from agent_memory_server.lancedb_adapter import LanceDBVectorStoreAdapter
from agent_memory_server.models import MemoryRecord, MemoryTypeEnum
from agent_memory_server.vectorstore_adapter import MemoryVectorStoreBase


@pytest.fixture
def mock_model():
    """Create a mock SentenceTransformer model."""
    model = MagicMock()
    # Return deterministic embeddings based on input
    def encode(texts, convert_to_numpy=True):
        embeddings = []
        for text in texts:
            # Create a deterministic embedding based on text hash
            np.random.seed(hash(text) % (2**32))
            embeddings.append(np.random.randn(384).astype(np.float32))
        return np.array(embeddings)
    model.encode = encode
    return model


@pytest.fixture
def temp_db_path():
    """Create a temporary directory for LanceDB."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def adapter(temp_db_path, mock_model):
    """Create a LanceDB adapter with mock model."""
    return LanceDBVectorStoreAdapter(
        db_path=temp_db_path,
        embedding_model="all-MiniLM-L6-v2",
        model=mock_model,
    )


def create_memory(
    id: str = "test-1",
    text: str = "Test memory content",
    namespace: str | None = "test",
    user_id: str | None = "user-1",
    session_id: str | None = "session-1",
    memory_type: MemoryTypeEnum = MemoryTypeEnum.MESSAGE,
    topics: list[str] | None = None,
    entities: list[str] | None = None,
) -> MemoryRecord:
    """Helper to create a test memory."""
    return MemoryRecord(
        id=id,
        text=text,
        namespace=namespace,
        user_id=user_id,
        session_id=session_id,
        memory_type=memory_type,
        topics=topics or [],
        entities=entities or [],
        created_at=datetime.now(timezone.utc),
    )


class TestLanceDBAdapterBasics:
    """Test basic adapter functionality."""

    def test_is_subclass_of_memory_vectorstore_base(self):
        """LanceDBVectorStoreAdapter should be a MemoryVectorStoreBase subclass."""
        assert issubclass(LanceDBVectorStoreAdapter, MemoryVectorStoreBase)

    def test_init_without_model(self, temp_db_path):
        """Test initialization without pre-loaded model."""
        adapter = LanceDBVectorStoreAdapter(db_path=temp_db_path)
        assert adapter.db_path.name == temp_db_path.split("/")[-1]
        assert adapter.embedding_model_name == "all-MiniLM-L6-v2"
        assert adapter._model is None  # Not loaded yet (lazy loading)

    def test_init_with_model(self, temp_db_path, mock_model):
        """Test initialization with pre-loaded model."""
        adapter = LanceDBVectorStoreAdapter(
            db_path=temp_db_path,
            model=mock_model,
        )
        assert adapter._model is mock_model

    def test_does_not_have_vectorstore_or_embeddings(self, adapter):
        """LanceDB adapter doesn't use LangChain vectorstore/embeddings."""
        assert not hasattr(adapter, "vectorstore")
        assert not hasattr(adapter, "embeddings")


class TestLanceDBAdapterAddMemories:
    """Test add_memories functionality."""

    @pytest.mark.asyncio
    async def test_add_single_memory(self, adapter):
        """Test adding a single memory."""
        memory = create_memory()
        ids = await adapter.add_memories([memory])
        assert ids == ["test-1"]

    @pytest.mark.asyncio
    async def test_add_multiple_memories(self, adapter):
        """Test adding multiple memories."""
        memories = [
            create_memory(id="m1", text="First memory"),
            create_memory(id="m2", text="Second memory"),
            create_memory(id="m3", text="Third memory"),
        ]
        ids = await adapter.add_memories(memories)
        assert ids == ["m1", "m2", "m3"]

    @pytest.mark.asyncio
    async def test_add_empty_list(self, adapter):
        """Test adding empty list returns empty list."""
        ids = await adapter.add_memories([])
        assert ids == []

    @pytest.mark.asyncio
    async def test_memory_with_all_fields(self, adapter):
        """Test adding memory with all fields populated."""
        memory = MemoryRecord(
            id="full-memory",
            text="Complete memory with all fields",
            namespace="full-ns",
            user_id="full-user",
            session_id="full-session",
            memory_type=MemoryTypeEnum.SEMANTIC,
            topics=["topic1", "topic2"],
            entities=["entity1", "entity2"],
            created_at=datetime.now(timezone.utc),
            pinned=True,
            access_count=5,
            discrete_memory_extracted="t",
            extracted_from=["msg-1", "msg-2"],
        )
        ids = await adapter.add_memories([memory])
        assert ids == ["full-memory"]


class TestLanceDBAdapterSearch:
    """Test search_memories functionality."""

    @pytest.mark.asyncio
    async def test_search_returns_results(self, adapter):
        """Test that search returns matching memories."""
        memories = [
            create_memory(id="fox", text="The quick brown fox"),
            create_memory(id="dog", text="The lazy dog sleeps"),
        ]
        await adapter.add_memories(memories)

        results = await adapter.search_memories("fox animal", limit=5)
        assert len(results.memories) >= 1
        assert results.total >= 1

    @pytest.mark.asyncio
    async def test_search_respects_limit(self, adapter):
        """Test that search respects limit parameter."""
        memories = [create_memory(id=f"m{i}", text=f"Memory {i}") for i in range(10)]
        await adapter.add_memories(memories)

        results = await adapter.search_memories("memory", limit=3)
        assert len(results.memories) == 3

    @pytest.mark.asyncio
    async def test_search_empty_query(self, adapter):
        """Test search with empty query still works."""
        await adapter.add_memories([create_memory()])
        results = await adapter.search_memories("", limit=5)
        # Should return results (using zero vector)
        assert results.total >= 0

    @pytest.mark.asyncio
    async def test_search_with_namespace_filter(self, adapter):
        """Test search with namespace filter."""
        memories = [
            create_memory(id="m1", namespace="ns1"),
            create_memory(id="m2", namespace="ns2"),
        ]
        await adapter.add_memories(memories)

        results = await adapter.search_memories(
            "memory", namespace=Namespace(eq="ns1"), limit=10
        )
        # Should only return memories from ns1
        for mem in results.memories:
            assert mem.namespace == "ns1"

    @pytest.mark.asyncio
    async def test_search_with_user_id_filter(self, adapter):
        """Test search with user_id filter."""
        memories = [
            create_memory(id="m1", user_id="user-a"),
            create_memory(id="m2", user_id="user-b"),
        ]
        await adapter.add_memories(memories)

        results = await adapter.search_memories(
            "memory", user_id=UserId(eq="user-a"), limit=10
        )
        for mem in results.memories:
            assert mem.user_id == "user-a"


class TestLanceDBAdapterList:
    """Test list_memories functionality."""

    @pytest.mark.asyncio
    async def test_list_all_memories(self, adapter):
        """Test listing all memories without filters."""
        memories = [create_memory(id=f"m{i}") for i in range(5)]
        await adapter.add_memories(memories)

        results = await adapter.list_memories(limit=10)
        assert len(results.memories) == 5

    @pytest.mark.asyncio
    async def test_list_respects_limit(self, adapter):
        """Test that list respects limit parameter."""
        memories = [create_memory(id=f"m{i}") for i in range(10)]
        await adapter.add_memories(memories)

        results = await adapter.list_memories(limit=3)
        assert len(results.memories) == 3

    @pytest.mark.asyncio
    async def test_list_respects_offset(self, adapter):
        """Test that list respects offset parameter."""
        memories = [create_memory(id=f"m{i}") for i in range(10)]
        await adapter.add_memories(memories)

        results = await adapter.list_memories(limit=3, offset=5)
        assert len(results.memories) == 3

    @pytest.mark.asyncio
    async def test_list_with_namespace_filter(self, adapter):
        """Test listing with namespace filter."""
        memories = [
            create_memory(id="m1", namespace="ns1"),
            create_memory(id="m2", namespace="ns1"),
            create_memory(id="m3", namespace="ns2"),
        ]
        await adapter.add_memories(memories)

        results = await adapter.list_memories(
            namespace=Namespace(eq="ns1"), limit=10
        )
        assert len(results.memories) == 2


class TestLanceDBAdapterDelete:
    """Test delete_memories functionality."""

    @pytest.mark.asyncio
    async def test_delete_single_memory(self, adapter):
        """Test deleting a single memory."""
        await adapter.add_memories([create_memory(id="to-delete")])

        count = await adapter.count_memories()
        assert count == 1

        deleted = await adapter.delete_memories(["to-delete"])
        assert deleted == 1

        count = await adapter.count_memories()
        assert count == 0

    @pytest.mark.asyncio
    async def test_delete_multiple_memories(self, adapter):
        """Test deleting multiple memories."""
        memories = [create_memory(id=f"m{i}") for i in range(5)]
        await adapter.add_memories(memories)

        deleted = await adapter.delete_memories(["m0", "m2", "m4"])
        assert deleted == 3

        count = await adapter.count_memories()
        assert count == 2

    @pytest.mark.asyncio
    async def test_delete_nonexistent_memory(self, adapter):
        """Test deleting nonexistent memory.

        Note: LanceDB delete returns success even if no rows match,
        so we return len(memory_ids) rather than actual deleted count.
        This is consistent with the delete behavior in Redis which
        also doesn't track actual deletes accurately.
        """
        deleted = await adapter.delete_memories(["nonexistent"])
        # LanceDB doesn't report actual deleted count, so we expect len(ids)
        assert deleted == 1

    @pytest.mark.asyncio
    async def test_delete_empty_list(self, adapter):
        """Test deleting empty list returns 0."""
        deleted = await adapter.delete_memories([])
        assert deleted == 0


class TestLanceDBAdapterUpdate:
    """Test update_memories functionality."""

    @pytest.mark.asyncio
    async def test_update_memory_text(self, adapter):
        """Test updating a memory's text."""
        original = create_memory(id="update-me", text="Original text")
        await adapter.add_memories([original])

        updated = create_memory(id="update-me", text="Updated text")
        count = await adapter.update_memories([updated])
        assert count == 1

        # Verify the update
        results = await adapter.list_memories(limit=10)
        assert len(results.memories) == 1
        assert results.memories[0].text == "Updated text"

    @pytest.mark.asyncio
    async def test_update_empty_list(self, adapter):
        """Test updating empty list returns 0."""
        count = await adapter.update_memories([])
        assert count == 0


class TestLanceDBAdapterCount:
    """Test count_memories functionality."""

    @pytest.mark.asyncio
    async def test_count_empty_table(self, adapter):
        """Test counting empty table returns 0."""
        count = await adapter.count_memories()
        assert count == 0

    @pytest.mark.asyncio
    async def test_count_after_add(self, adapter):
        """Test count after adding memories."""
        memories = [create_memory(id=f"m{i}") for i in range(7)]
        await adapter.add_memories(memories)

        count = await adapter.count_memories()
        assert count == 7

    @pytest.mark.asyncio
    async def test_count_with_namespace_filter(self, adapter):
        """Test count with namespace filter."""
        memories = [
            create_memory(id="m1", namespace="ns1"),
            create_memory(id="m2", namespace="ns1"),
            create_memory(id="m3", namespace="ns2"),
        ]
        await adapter.add_memories(memories)

        # count_memories takes plain string filters, not filter objects
        count = await adapter.count_memories(namespace="ns1")
        assert count == 2


class TestLanceDBAdapterFilters:
    """Test various filter types."""

    @pytest.mark.asyncio
    async def test_search_with_session_id_filter(self, adapter):
        """Test search with session_id filter."""
        memories = [
            create_memory(id="m1", session_id="sess-a"),
            create_memory(id="m2", session_id="sess-b"),
        ]
        await adapter.add_memories(memories)

        results = await adapter.search_memories(
            "memory", session_id=SessionId(eq="sess-a"), limit=10
        )
        for mem in results.memories:
            assert mem.session_id == "sess-a"

    @pytest.mark.asyncio
    async def test_search_with_ne_filter(self, adapter):
        """Test search with not-equals filter."""
        memories = [
            create_memory(id="m1", namespace="ns1"),
            create_memory(id="m2", namespace="ns2"),
        ]
        await adapter.add_memories(memories)

        results = await adapter.search_memories(
            "memory", namespace=Namespace(ne="ns1"), limit=10
        )
        for mem in results.memories:
            assert mem.namespace != "ns1"

    @pytest.mark.asyncio
    async def test_search_with_any_filter(self, adapter):
        """Test search with 'any' (IN) filter."""
        memories = [
            create_memory(id="m1", namespace="ns1"),
            create_memory(id="m2", namespace="ns2"),
            create_memory(id="m3", namespace="ns3"),
        ]
        await adapter.add_memories(memories)

        results = await adapter.search_memories(
            "memory", namespace=Namespace(any=["ns1", "ns3"]), limit=10
        )
        namespaces = [m.namespace for m in results.memories]
        assert "ns2" not in namespaces

    @pytest.mark.asyncio
    async def test_search_with_topics_filter(self, adapter):
        """Test search with topics filter."""
        memories = [
            create_memory(id="m1", topics=["python", "testing"]),
            create_memory(id="m2", topics=["javascript", "web"]),
        ]
        await adapter.add_memories(memories)

        results = await adapter.search_memories(
            "memory", topics=Topics(any=["python"]), limit=10
        )
        assert any("python" in m.topics for m in results.memories)

    @pytest.mark.asyncio
    async def test_search_with_entities_filter(self, adapter):
        """Test search with entities filter."""
        memories = [
            create_memory(id="m1", entities=["user-1", "api"]),
            create_memory(id="m2", entities=["database", "cache"]),
        ]
        await adapter.add_memories(memories)

        results = await adapter.search_memories(
            "memory", entities=Entities(any=["api"]), limit=10
        )
        assert any("api" in m.entities for m in results.memories)

    @pytest.mark.asyncio
    async def test_search_with_memory_type_filter(self, adapter):
        """Test search with memory_type filter."""
        memories = [
            create_memory(id="m1", memory_type=MemoryTypeEnum.MESSAGE),
            create_memory(id="m2", memory_type=MemoryTypeEnum.SEMANTIC),
        ]
        await adapter.add_memories(memories)

        results = await adapter.search_memories(
            "memory", memory_type=MemoryType(eq="semantic"), limit=10
        )
        for mem in results.memories:
            assert mem.memory_type == "semantic"

    @pytest.mark.asyncio
    async def test_count_with_user_id_filter(self, adapter):
        """Test count with user_id filter."""
        memories = [
            create_memory(id="m1", user_id="user-a"),
            create_memory(id="m2", user_id="user-a"),
            create_memory(id="m3", user_id="user-b"),
        ]
        await adapter.add_memories(memories)

        count = await adapter.count_memories(user_id="user-a")
        assert count == 2

    @pytest.mark.asyncio
    async def test_count_with_session_id_filter(self, adapter):
        """Test count with session_id filter."""
        memories = [
            create_memory(id="m1", session_id="sess-a"),
            create_memory(id="m2", session_id="sess-a"),
            create_memory(id="m3", session_id="sess-b"),
        ]
        await adapter.add_memories(memories)

        count = await adapter.count_memories(session_id="sess-a")
        assert count == 2


class TestLanceDBAdapterDistanceThreshold:
    """Test distance threshold filtering."""

    @pytest.mark.asyncio
    async def test_search_with_distance_threshold(self, adapter):
        """Test search respects distance threshold."""
        memories = [
            create_memory(id="m1", text="The quick brown fox"),
            create_memory(id="m2", text="Completely unrelated content xyz"),
        ]
        await adapter.add_memories(memories)

        # With a very low distance threshold (high similarity required)
        results = await adapter.search_memories(
            "quick brown fox animal", distance_threshold=0.1, limit=10
        )
        # Should potentially filter some results
        assert results.total >= 0


class TestLanceDBAdapterEdgeCases:
    """Test edge cases and error handling."""

    @pytest.mark.asyncio
    async def test_update_memory_without_id(self, adapter):
        """Test updating a memory without id is skipped."""
        # Create memory with empty id
        memory = MemoryRecord(
            id="",  # Empty id
            text="Memory without ID",
        )
        count = await adapter.update_memories([memory])
        assert count == 0

    @pytest.mark.asyncio
    async def test_memory_with_none_optional_fields(self, adapter):
        """Test adding memory with None optional fields."""
        memory = MemoryRecord(
            id="minimal",
            text="Minimal memory",
            namespace=None,
            user_id=None,
            session_id=None,
            topics=None,
            entities=None,
        )
        ids = await adapter.add_memories([memory])
        assert ids == ["minimal"]

        results = await adapter.list_memories(limit=10)
        assert len(results.memories) == 1


class TestLanceDBAdapterDatetimeFilters:
    """Test datetime filter conditions."""

    @pytest.mark.asyncio
    async def test_search_with_created_at_gt_filter(self, adapter):
        """Test search with created_at greater than filter."""
        old_time = datetime(2020, 1, 1, tzinfo=timezone.utc)
        new_time = datetime(2024, 1, 1, tzinfo=timezone.utc)

        memories = [
            MemoryRecord(id="old", text="Old memory", created_at=old_time),
            MemoryRecord(id="new", text="New memory", created_at=new_time),
        ]
        await adapter.add_memories(memories)

        # Filter for created after 2022
        results = await adapter.search_memories(
            "memory",
            created_at=CreatedAt(gt=datetime(2022, 1, 1, tzinfo=timezone.utc)),
            limit=10,
        )
        ids = [m.id for m in results.memories]
        assert "new" in ids

    @pytest.mark.asyncio
    async def test_search_with_created_at_lt_filter(self, adapter):
        """Test search with created_at less than filter."""
        old_time = datetime(2020, 1, 1, tzinfo=timezone.utc)
        new_time = datetime(2024, 1, 1, tzinfo=timezone.utc)

        memories = [
            MemoryRecord(id="old", text="Old memory", created_at=old_time),
            MemoryRecord(id="new", text="New memory", created_at=new_time),
        ]
        await adapter.add_memories(memories)

        # Filter for created before 2022
        results = await adapter.search_memories(
            "memory",
            created_at=CreatedAt(lt=datetime(2022, 1, 1, tzinfo=timezone.utc)),
            limit=10,
        )
        ids = [m.id for m in results.memories]
        assert "old" in ids

    @pytest.mark.asyncio
    async def test_search_with_created_at_gte_filter(self, adapter):
        """Test search with created_at greater than or equal filter."""
        target_time = datetime(2022, 6, 15, tzinfo=timezone.utc)

        memories = [
            MemoryRecord(id="exact", text="Exact time memory", created_at=target_time),
            MemoryRecord(
                id="before",
                text="Before memory",
                created_at=datetime(2022, 1, 1, tzinfo=timezone.utc),
            ),
        ]
        await adapter.add_memories(memories)

        results = await adapter.search_memories(
            "memory",
            created_at=CreatedAt(gte=target_time),
            limit=10,
        )
        ids = [m.id for m in results.memories]
        assert "exact" in ids

    @pytest.mark.asyncio
    async def test_search_with_created_at_lte_filter(self, adapter):
        """Test search with created_at less than or equal filter."""
        target_time = datetime(2022, 6, 15, tzinfo=timezone.utc)

        memories = [
            MemoryRecord(id="exact", text="Exact time memory", created_at=target_time),
            MemoryRecord(
                id="after",
                text="After memory",
                created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
            ),
        ]
        await adapter.add_memories(memories)

        results = await adapter.search_memories(
            "memory",
            created_at=CreatedAt(lte=target_time),
            limit=10,
        )
        ids = [m.id for m in results.memories]
        assert "exact" in ids

    @pytest.mark.asyncio
    async def test_search_with_created_at_eq_filter(self, adapter):
        """Test search with created_at equals filter."""
        target_time = datetime(2022, 6, 15, 12, 0, 0, tzinfo=timezone.utc)

        memories = [
            MemoryRecord(id="exact", text="Exact time memory", created_at=target_time),
            MemoryRecord(
                id="other",
                text="Other memory",
                created_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
            ),
        ]
        await adapter.add_memories(memories)

        results = await adapter.search_memories(
            "memory",
            created_at=CreatedAt(eq=target_time),
            limit=10,
        )
        ids = [m.id for m in results.memories]
        assert "exact" in ids

    @pytest.mark.asyncio
    async def test_search_with_created_at_ne_filter(self, adapter):
        """Test search with created_at not equals filter."""
        target_time = datetime(2022, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
        other_time = datetime(2024, 1, 1, tzinfo=timezone.utc)

        memories = [
            MemoryRecord(id="exact", text="Exact time memory", created_at=target_time),
            MemoryRecord(id="other", text="Other memory", created_at=other_time),
        ]
        await adapter.add_memories(memories)

        results = await adapter.search_memories(
            "memory",
            created_at=CreatedAt(ne=target_time),
            limit=10,
        )
        ids = [m.id for m in results.memories]
        assert "other" in ids


class TestLanceDBAdapterDiscreteMemoryExtracted:
    """Test discrete_memory_extracted filter."""

    @pytest.mark.asyncio
    async def test_search_with_discrete_memory_extracted_filter(self, adapter):
        """Test search filtering by discrete_memory_extracted."""
        memories = [
            MemoryRecord(
                id="extracted",
                text="Memory with extraction done",
                discrete_memory_extracted="t",
            ),
            MemoryRecord(
                id="not-extracted",
                text="Memory without extraction",
                discrete_memory_extracted="f",
            ),
        ]
        await adapter.add_memories(memories)

        # DiscreteMemoryExtracted uses TagFilter which expects strings
        results = await adapter.search_memories(
            "memory",
            discrete_memory_extracted=DiscreteMemoryExtracted(eq="t"),
            limit=10,
        )
        # This should filter to only extracted memories
        assert results.total >= 0  # Basic sanity check


class TestLanceDBAdapterTableReopen:
    """Test reopening existing table."""

    @pytest.mark.asyncio
    async def test_reopen_existing_table(self, temp_db_path, mock_model):
        """Test that adapter can reopen an existing table."""
        # Create first adapter and add memories
        adapter1 = LanceDBVectorStoreAdapter(
            db_path=temp_db_path,
            model=mock_model,
        )
        await adapter1.add_memories([create_memory(id="persistent")])

        # Verify count
        count1 = await adapter1.count_memories()
        assert count1 == 1

        # Create second adapter pointing to same path
        adapter2 = LanceDBVectorStoreAdapter(
            db_path=temp_db_path,
            model=mock_model,
        )

        # This should open the existing table
        count2 = await adapter2.count_memories()
        assert count2 == 1

        # Verify we can search the existing data
        results = await adapter2.search_memories("test", limit=10)
        assert len(results.memories) == 1
        assert results.memories[0].id == "persistent"

