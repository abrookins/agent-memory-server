"""Unified memory store combining storage backend and vector index.

MemoryStore provides a single interface for memory operations that
automatically keeps storage and search index in sync.
"""

import logging

from agent_memory_server.filters import (
    CreatedAt,
    DiscreteMemoryExtracted,
    Entities,
    EventDate,
    Id,
    LastAccessed,
    MemoryHash,
    MemoryType,
    Namespace,
    SessionId,
    Topics,
    UserId,
)
from agent_memory_server.index_manager import IndexManager
from agent_memory_server.lancedb_adapter import LanceDBVectorStoreAdapter
from agent_memory_server.models import MemoryRecord, MemoryRecordResults
from agent_memory_server.storage_backend import MemoryStorageBackend
from agent_memory_server.vectorstore_adapter import MemoryVectorStoreBase

logger = logging.getLogger(__name__)


class MemoryStore(MemoryVectorStoreBase):
    """Unified memory store combining storage and vector index.

    This class coordinates:
    1. Persistent storage via MemoryStorageBackend (markdown files)
    2. Semantic search via LanceDBVectorStoreAdapter
    3. Index management via IndexManager

    All operations automatically keep storage and index in sync.
    """

    def __init__(
        self,
        storage_backend: MemoryStorageBackend,
        lancedb_adapter: LanceDBVectorStoreAdapter,
    ):
        """Initialize the memory store.

        Args:
            storage_backend: Backend for persistent storage
            lancedb_adapter: Adapter for vector search
        """
        self.storage = storage_backend
        self.vector_store = lancedb_adapter
        self.index_manager = IndexManager(storage_backend, lancedb_adapter)

    async def add_memories(self, memories: list[MemoryRecord]) -> list[str]:
        """Add memories to both storage and index.

        Args:
            memories: List of memories to add

        Returns:
            List of memory IDs
        """
        if not memories:
            return []

        # Save to storage first
        ids = await self.storage.save_batch(memories)

        # Then index for search
        await self.vector_store.add_memories(memories)

        logger.info(f"Added {len(ids)} memories to store and index")
        return ids

    async def search_memories(
        self,
        query: str,
        session_id: SessionId | None = None,
        user_id: UserId | None = None,
        namespace: Namespace | None = None,
        created_at: CreatedAt | None = None,
        last_accessed: LastAccessed | None = None,
        topics: Topics | None = None,
        entities: Entities | None = None,
        memory_type: MemoryType | None = None,
        event_date: EventDate | None = None,
        memory_hash: MemoryHash | None = None,
        id: Id | None = None,
        discrete_memory_extracted: DiscreteMemoryExtracted | None = None,
        distance_threshold: float | None = None,
        limit: int = 10,
        offset: int = 0,
    ) -> MemoryRecordResults:
        """Search memories using semantic search with filters.

        Args:
            query: Search query text
            Various filters...
            limit: Maximum results to return
            offset: Offset for pagination

        Returns:
            MemoryRecordResults with matching memories
        """
        return await self.vector_store.search_memories(
            query=query,
            session_id=session_id,
            user_id=user_id,
            namespace=namespace,
            created_at=created_at,
            last_accessed=last_accessed,
            topics=topics,
            entities=entities,
            memory_type=memory_type,
            event_date=event_date,
            memory_hash=memory_hash,
            id=id,
            discrete_memory_extracted=discrete_memory_extracted,
            distance_threshold=distance_threshold,
            limit=limit,
            offset=offset,
        )

    async def get_memory(self, memory_id: str) -> MemoryRecord | None:
        """Get a memory by ID from storage.

        This loads from storage (not index) to get the full record.

        Args:
            memory_id: ID of the memory

        Returns:
            MemoryRecord if found, None otherwise
        """
        return await self.storage.load(memory_id)

    async def delete_memories(self, memory_ids: list[str]) -> int:
        """Delete memories from both storage and index.

        Args:
            memory_ids: List of memory IDs to delete

        Returns:
            Number of memories deleted
        """
        if not memory_ids:
            return 0

        deleted = 0
        for memory_id in memory_ids:
            if await self.storage.delete(memory_id):
                deleted += 1

        # Remove from index
        await self.vector_store.delete_memories(memory_ids)

        logger.info(f"Deleted {deleted} memories from store and index")
        return deleted

    async def update_memories(self, memories: list[MemoryRecord]) -> int:
        """Update memories in both storage and index.

        Args:
            memories: List of memories to update

        Returns:
            Number of memories updated
        """
        if not memories:
            return 0

        # Update storage
        for memory in memories:
            await self.storage.save(memory)

        # Update index
        await self.vector_store.update_memories(memories)

        logger.info(f"Updated {len(memories)} memories in store and index")
        return len(memories)

    async def list_memories(
        self,
        session_id: SessionId | None = None,
        user_id: UserId | None = None,
        namespace: Namespace | None = None,
        created_at: CreatedAt | None = None,
        last_accessed: LastAccessed | None = None,
        topics: Topics | None = None,
        entities: Entities | None = None,
        memory_type: MemoryType | None = None,
        event_date: EventDate | None = None,
        memory_hash: MemoryHash | None = None,
        id: Id | None = None,
        discrete_memory_extracted: DiscreteMemoryExtracted | None = None,
        limit: int = 10,
        offset: int = 0,
    ) -> MemoryRecordResults:
        """List memories using filters without semantic search.

        Args:
            Various filters...
            limit: Maximum results to return
            offset: Offset for pagination

        Returns:
            MemoryRecordResults with matching memories
        """
        return await self.vector_store.list_memories(
            session_id=session_id,
            user_id=user_id,
            namespace=namespace,
            created_at=created_at,
            last_accessed=last_accessed,
            topics=topics,
            entities=entities,
            memory_type=memory_type,
            event_date=event_date,
            memory_hash=memory_hash,
            id=id,
            discrete_memory_extracted=discrete_memory_extracted,
            limit=limit,
            offset=offset,
        )

    async def count_memories(
        self,
        namespace: str | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> int:
        """Count memories with optional filters.

        Args:
            namespace: Optional namespace filter
            user_id: Optional user ID filter
            session_id: Optional session ID filter

        Returns:
            Number of matching memories
        """
        return await self.vector_store.count_memories(
            namespace=namespace,
            user_id=user_id,
            session_id=session_id,
        )

    async def rebuild_index(self, batch_size: int = 100) -> int:
        """Rebuild the entire search index from storage.

        Args:
            batch_size: Number of memories to process at once

        Returns:
            Total number of memories indexed
        """
        return await self.index_manager.rebuild_index(batch_size=batch_size)

    async def get_stats(self) -> dict:
        """Get statistics about the memory store.

        Returns:
            Dictionary with storage and index statistics
        """
        index_stats = await self.index_manager.get_index_stats()
        return {
            "storage": {
                "files": index_stats["storage_files"],
            },
            "index": {
                "count": index_stats["indexed_count"],
            },
            "in_sync": index_stats["in_sync"],
        }

