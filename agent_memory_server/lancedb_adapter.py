"""LanceDB VectorStore adapter for agent-memory-server.

Provides an alternative to Redis for vector search using LanceDB,
a lightweight embedded vector database with file-based storage.
"""

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import lancedb
import numpy as np
from sentence_transformers import SentenceTransformer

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
from agent_memory_server.models import (
    MemoryRecord,
    MemoryRecordResult,
    MemoryRecordResults,
)
from agent_memory_server.utils.recency import generate_memory_hash
from agent_memory_server.vectorstore_adapter import MemoryVectorStoreBase


logger = logging.getLogger(__name__)


class LanceDBVectorStoreAdapter(MemoryVectorStoreBase):
    """VectorStore adapter using LanceDB for local file-based vector storage.

    LanceDB is embedded (no external server required) and stores data as
    Lance files on disk. It supports efficient vector similarity search
    with metadata filtering.

    This adapter uses sentence-transformers directly for embeddings rather
    than LangChain.
    """

    TABLE_NAME = "memories"
    VECTOR_DIM = 384  # Default dimension for all-MiniLM-L6-v2

    def __init__(
        self,
        db_path: str | Path = "./lancedb_data",
        embedding_model: str = "all-MiniLM-L6-v2",
        model: SentenceTransformer | None = None,
    ):
        """Initialize the LanceDB adapter.

        Args:
            db_path: Path to the LanceDB database directory
            embedding_model: Name of the sentence-transformer model to use
            model: Optional pre-loaded SentenceTransformer model (for testing)
        """
        self.db_path = Path(db_path)
        self.embedding_model_name = embedding_model
        self._model = model
        self._db: lancedb.DBConnection | None = None
        self._table: lancedb.table.Table | None = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy load the sentence transformer model."""
        if self._model is None:
            logger.info(f"Loading embedding model: {self.embedding_model_name}")  # pragma: no cover
            self._model = SentenceTransformer(self.embedding_model_name)  # pragma: no cover
        return self._model

    @property
    def db(self) -> lancedb.DBConnection:
        """Get or create the LanceDB connection."""
        if self._db is None:
            self.db_path.mkdir(parents=True, exist_ok=True)
            self._db = lancedb.connect(str(self.db_path))
        return self._db

    @property
    def table(self) -> lancedb.table.Table:
        """Get or create the memories table."""
        if self._table is None:
            table_names = self.db.table_names()
            if self.TABLE_NAME in table_names:
                self._table = self.db.open_table(self.TABLE_NAME)
            else:
                self._table = self._create_table()
        return self._table

    def _create_table(self) -> lancedb.table.Table:
        """Create the memories table with schema."""
        import pyarrow as pa

        schema = pa.schema([
            pa.field("id", pa.string()),
            pa.field("text", pa.string()),
            pa.field("memory_hash", pa.string()),
            pa.field("session_id", pa.string()),
            pa.field("user_id", pa.string()),
            pa.field("namespace", pa.string()),
            pa.field("memory_type", pa.string()),
            pa.field("topics", pa.string()),  # Comma-separated
            pa.field("entities", pa.string()),  # Comma-separated
            pa.field("created_at", pa.float64()),  # Unix timestamp
            pa.field("updated_at", pa.float64()),
            pa.field("last_accessed", pa.float64()),
            pa.field("event_date", pa.float64()),
            pa.field("persisted_at", pa.float64()),
            pa.field("discrete_memory_extracted", pa.string()),
            pa.field("extracted_from", pa.string()),  # Comma-separated
            pa.field("id_", pa.string()),
            pa.field("pinned", pa.string()),
            pa.field("access_count", pa.int64()),
            pa.field("vector", pa.list_(pa.float32(), self.VECTOR_DIM)),
        ])
        # Create empty table with schema
        return self.db.create_table(self.TABLE_NAME, schema=schema)

    def _get_embedding(self, text: str) -> np.ndarray:
        """Get embedding for a text string."""
        return self.model.encode([text], convert_to_numpy=True)[0]

    def _memory_to_record(self, memory: MemoryRecord) -> dict[str, Any]:
        """Convert a MemoryRecord to a LanceDB record."""
        text = memory.text or ""
        embedding = self._get_embedding(text).astype(np.float32).tolist()

        def to_timestamp(dt: datetime | None) -> float | None:
            if dt is None:
                return None
            return dt.timestamp()

        # memory_type is an enum, get string value
        memory_type_str = memory.memory_type.value if hasattr(memory.memory_type, 'value') else str(memory.memory_type)

        return {
            "id": memory.id or "",
            "text": text,
            "memory_hash": memory.memory_hash or generate_memory_hash(memory),
            "session_id": memory.session_id or "",
            "user_id": memory.user_id or "",
            "namespace": memory.namespace or "",
            "memory_type": memory_type_str,
            "topics": ",".join(memory.topics) if memory.topics else "",
            "entities": ",".join(memory.entities) if memory.entities else "",
            "created_at": to_timestamp(memory.created_at),
            "updated_at": to_timestamp(memory.updated_at),
            "last_accessed": to_timestamp(memory.last_accessed),
            "event_date": to_timestamp(memory.event_date),
            "persisted_at": to_timestamp(memory.persisted_at),
            "discrete_memory_extracted": memory.discrete_memory_extracted or "f",
            "extracted_from": ",".join(memory.extracted_from) if memory.extracted_from else "",
            "id_": memory.id or "",  # Duplicate for compatibility
            "pinned": str(memory.pinned or False),
            "access_count": memory.access_count or 0,
            "vector": embedding,
        }

    def _record_to_result(self, record: dict[str, Any], score: float = 0.0) -> MemoryRecordResult:
        """Convert a LanceDB record to a MemoryRecordResult."""
        def from_timestamp(ts: float | None) -> datetime | None:
            if ts is None or ts == 0:
                return None
            return datetime.fromtimestamp(ts, tz=UTC)

        def parse_list(s: str | None) -> list[str]:
            if not s:
                return []
            return [x.strip() for x in s.split(",") if x.strip()]

        # discrete_memory_extracted is Literal["t", "f"] in MemoryRecord
        dme = record.get("discrete_memory_extracted", "f")
        dme_value: Literal["t", "f"] = "t" if dme == "t" else "f"

        return MemoryRecordResult(
            id=record.get("id") or record.get("id_") or "",
            text=record.get("text", ""),
            dist=score,
            memory_hash=record.get("memory_hash"),
            session_id=record.get("session_id") or None,
            user_id=record.get("user_id") or None,
            namespace=record.get("namespace") or None,
            memory_type=record.get("memory_type") or "message",
            topics=parse_list(record.get("topics")),
            entities=parse_list(record.get("entities")),
            created_at=from_timestamp(record.get("created_at")),
            updated_at=from_timestamp(record.get("updated_at")),
            last_accessed=from_timestamp(record.get("last_accessed")),
            event_date=from_timestamp(record.get("event_date")),
            persisted_at=from_timestamp(record.get("persisted_at")),
            discrete_memory_extracted=dme_value,
            extracted_from=parse_list(record.get("extracted_from")),
            pinned=record.get("pinned") == "True",
            access_count=record.get("access_count") or 0,
        )

    async def add_memories(self, memories: list[MemoryRecord]) -> list[str]:
        """Add memory records to the vector store."""
        if not memories:
            return []

        records = [self._memory_to_record(m) for m in memories]
        self.table.add(records)

        return [r["id"] for r in records]

    def _build_filter_expression(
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
        id_filter: Id | None = None,
        discrete_memory_extracted: DiscreteMemoryExtracted | None = None,
    ) -> str | None:
        """Build a LanceDB SQL filter expression from filter objects."""
        conditions = []

        def add_tag_filter(f, field: str) -> None:
            if not f:
                return
            if f.eq:
                conditions.append(f"{field} = '{f.eq}'")
            elif f.ne:
                conditions.append(f"{field} != '{f.ne}'")
            elif f.any:
                vals = ", ".join(f"'{v}'" for v in f.any)
                conditions.append(f"{field} IN ({vals})")

        def add_datetime_filter(f, field: str) -> None:
            if not f:
                return
            if f.eq:
                conditions.append(f"{field} = {f.eq.timestamp()}")
            elif f.ne:
                conditions.append(f"{field} != {f.ne.timestamp()}")
            elif f.gt:
                conditions.append(f"{field} > {f.gt.timestamp()}")
            elif f.gte:
                conditions.append(f"{field} >= {f.gte.timestamp()}")
            elif f.lt:
                conditions.append(f"{field} < {f.lt.timestamp()}")
            elif f.lte:
                conditions.append(f"{field} <= {f.lte.timestamp()}")

        add_tag_filter(session_id, "session_id")
        add_tag_filter(user_id, "user_id")
        add_tag_filter(namespace, "namespace")
        add_tag_filter(memory_type, "memory_type")
        add_tag_filter(memory_hash, "memory_hash")
        add_tag_filter(id_filter, "id")

        add_datetime_filter(created_at, "created_at")
        add_datetime_filter(last_accessed, "last_accessed")
        add_datetime_filter(event_date, "event_date")

        if discrete_memory_extracted and discrete_memory_extracted.eq is not None:
            # discrete_memory_extracted.eq is a string ("t" or "f")
            conditions.append(f"discrete_memory_extracted = '{discrete_memory_extracted.eq}'")

        # Topics/entities use LIKE for comma-separated fields
        if topics and topics.any:
            topic_conditions = [f"topics LIKE '%{t}%'" for t in topics.any]
            conditions.append(f"({' OR '.join(topic_conditions)})")

        if entities and entities.any:
            entity_conditions = [f"entities LIKE '%{e}%'" for e in entities.any]
            conditions.append(f"({' OR '.join(entity_conditions)})")

        if not conditions:
            return None
        return " AND ".join(conditions)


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
        server_side_recency: bool | None = None,
        recency_params: dict | None = None,
        limit: int = 10,
        offset: int = 0,
    ) -> MemoryRecordResults:
        """Search memories using vector similarity."""
        # Get query embedding
        query_embedding = self._get_embedding(query).astype(np.float32).tolist()

        # Build filter expression
        filter_expr = self._build_filter_expression(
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
            id_filter=id,
            discrete_memory_extracted=discrete_memory_extracted,
        )

        # Fetch more than needed for offset/limit
        fetch_limit = limit + offset + 100

        # Execute vector search
        search_query = self.table.search(query_embedding).limit(fetch_limit)
        if filter_expr:
            search_query = search_query.where(filter_expr)

        results = search_query.to_list()

        # Apply distance threshold
        if distance_threshold is not None:
            # Convert to score threshold (score = 1 - distance)
            score_threshold = 1.0 - distance_threshold
            results = [r for r in results if (1.0 - r.get("_distance", 0)) >= score_threshold]

        # Apply offset and limit
        results = results[offset : offset + limit]

        # Convert to MemoryRecordResults
        memory_results = [
            self._record_to_result(r, score=r.get("_distance", 0))
            for r in results
        ]

        total = len(results)  # Approximate; LanceDB doesn't provide total count easily
        return MemoryRecordResults(
            memories=memory_results,
            total=total,
            next_offset=offset + limit if len(results) == limit else None,
        )

    async def delete_memories(self, memory_ids: list[str]) -> int:
        """Delete memories by their IDs."""
        if not memory_ids:
            return 0

        # LanceDB delete uses SQL-like WHERE clause
        ids_str = ", ".join(f"'{id_}'" for id_ in memory_ids)
        filter_expr = f"id IN ({ids_str})"

        try:
            self.table.delete(filter_expr)
            return len(memory_ids)
        except Exception as e:  # pragma: no cover
            logger.error(f"Error deleting memories: {e}")
            return 0

    async def update_memories(self, memories: list[MemoryRecord]) -> int:
        """Update memory records in the vector store."""
        if not memories:
            return 0

        updated = 0
        for memory in memories:
            if not memory.id:
                continue

            # Delete old record and add new one (LanceDB doesn't have native update)
            try:
                self.table.delete(f"id = '{memory.id}'")
                record = self._memory_to_record(memory)
                self.table.add([record])
                updated += 1
            except Exception as e:  # pragma: no cover
                logger.error(f"Error updating memory {memory.id}: {e}")

        return updated

    async def count_memories(
        self,
        namespace: str | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> int:
        """Count memories matching the given filters."""
        conditions = []
        if namespace:
            conditions.append(f"namespace = '{namespace}'")
        if user_id:
            conditions.append(f"user_id = '{user_id}'")
        if session_id:
            conditions.append(f"session_id = '{session_id}'")

        if conditions:
            filter_expr = " AND ".join(conditions)
            # Count by querying with filter and counting results
            results = self.table.search().where(filter_expr).limit(100000).to_list()
            return len(results)
        else:
            return self.table.count_rows()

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
        """List memories matching the given filters without semantic search."""
        filter_expr = self._build_filter_expression(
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
            id_filter=id,
            discrete_memory_extracted=discrete_memory_extracted,
        )

        # Use table scan with filter (no vector search)
        fetch_limit = limit + offset + 100

        if filter_expr:
            # Use a dummy vector search with large limit to apply filter
            dummy_vector = [0.0] * self.VECTOR_DIM
            results = self.table.search(dummy_vector).where(filter_expr).limit(fetch_limit).to_list()
        else:
            # Use to_arrow() and convert to dicts without pandas dependency
            arrow_table = self.table.to_arrow()
            results = arrow_table.slice(0, fetch_limit).to_pylist()

        # Apply offset and limit
        results = results[offset : offset + limit]

        memory_results = [
            self._record_to_result(r, score=0.0)
            for r in results
        ]

        return MemoryRecordResults(
            memories=memory_results,
            total=len(results),
            next_offset=offset + limit if len(results) == limit else None,
        )

