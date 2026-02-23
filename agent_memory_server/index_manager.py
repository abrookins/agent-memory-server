"""Index manager for building and maintaining LanceDB index from storage.

The IndexManager scans storage backends and builds/rebuilds the LanceDB
index for semantic search. It can be run as a background task or CLI command.
"""

import logging
from pathlib import Path

from agent_memory_server.lancedb_adapter import LanceDBVectorStoreAdapter
from agent_memory_server.models import MemoryRecord
from agent_memory_server.storage_backend import MemoryStorageBackend

logger = logging.getLogger(__name__)


class IndexManager:
    """Manages building and rebuilding the LanceDB index from storage.

    The index manager:
    1. Scans all files from a storage backend
    2. Loads each memory record
    3. Adds them to the LanceDB index

    This enables full index rebuilds after data changes or initial setup.
    """

    def __init__(
        self,
        storage_backend: MemoryStorageBackend,
        lancedb_adapter: LanceDBVectorStoreAdapter,
    ):
        """Initialize the index manager.

        Args:
            storage_backend: Storage backend to scan for memories
            lancedb_adapter: LanceDB adapter to build the index in
        """
        self.storage = storage_backend
        self.lancedb = lancedb_adapter

    async def rebuild_index(self, batch_size: int = 100) -> int:
        """Rebuild the entire LanceDB index from storage.

        This clears the existing index and rebuilds it from scratch
        by scanning all files in the storage backend.

        Args:
            batch_size: Number of memories to process at once

        Returns:
            Total number of memories indexed
        """
        logger.info("Starting full index rebuild...")

        # Get all file paths from storage
        file_paths = self.storage.scan_files()
        total_files = len(file_paths)
        logger.info(f"Found {total_files} files to index")

        if total_files == 0:
            return 0

        # Clear existing index by dropping and recreating table
        await self._clear_index()

        # Process in batches
        indexed_count = 0
        batch: list[MemoryRecord] = []

        for i, file_path in enumerate(file_paths):
            memory = await self.storage.load_by_path(str(file_path))
            if memory:
                batch.append(memory)

            # Process batch when full or at end
            if len(batch) >= batch_size or i == total_files - 1:
                if batch:
                    await self.lancedb.add_memories(batch)
                    indexed_count += len(batch)
                    logger.info(
                        f"Indexed {indexed_count}/{total_files} memories "
                        f"({100 * indexed_count / total_files:.1f}%)"
                    )
                    batch = []

        logger.info(f"Index rebuild complete. Indexed {indexed_count} memories.")
        return indexed_count

    async def _clear_index(self) -> None:
        """Clear the existing LanceDB index."""
        # LanceDB doesn't have a direct "drop table" in the async API,
        # so we drop and recreate
        try:
            # Get the table if it exists
            table_names = self.lancedb.db.table_names()
            if self.lancedb.TABLE_NAME in table_names:
                # Drop and recreate is most efficient for full rebuild
                self.lancedb.db.drop_table(self.lancedb.TABLE_NAME)
                # Reset internal table reference
                self.lancedb._table = None
                logger.info("Cleared existing index")
        except Exception as e:
            logger.warning(f"Could not clear index (may not exist yet): {e}")

    async def index_memory(self, memory: MemoryRecord) -> None:
        """Index a single memory record.

        Used for incremental updates when a memory is added or updated.

        Args:
            memory: Memory record to index
        """
        await self.lancedb.add_memories([memory])

    async def remove_from_index(self, memory_id: str) -> None:
        """Remove a memory from the index.

        Used for incremental updates when a memory is deleted.

        Args:
            memory_id: ID of the memory to remove
        """
        await self.lancedb.delete_memories([memory_id])

    async def get_index_stats(self) -> dict:
        """Get statistics about the current index.

        Returns:
            Dictionary with index statistics
        """
        count = await self.lancedb.count_memories()
        storage_files = len(self.storage.scan_files())

        return {
            "indexed_count": count,
            "storage_files": storage_files,
            "in_sync": count == storage_files,
        }

