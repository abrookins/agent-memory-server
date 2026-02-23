"""Storage backend interface and implementations.

Provides pluggable storage backends for persisting memories. The primary
implementation is MarkdownStorageBackend which stores memories as markdown
files with YAML frontmatter, compatible with Obsidian.
"""

import logging
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from agent_memory_server.models import MemoryRecord, MemoryTypeEnum

logger = logging.getLogger(__name__)


def parse_frontmatter(content: str) -> tuple[dict[str, Any], str]:
    """Parse YAML frontmatter and markdown body from content.

    Args:
        content: File content with optional YAML frontmatter

    Returns:
        Tuple of (frontmatter_dict, body_text)
    """
    if not content.startswith("---"):
        return {}, content

    parts = content.split("---", 2)
    if len(parts) < 3:
        return {}, content

    frontmatter = yaml.safe_load(parts[1]) or {}
    body = parts[2].strip()
    return frontmatter, body


def format_frontmatter(data: dict[str, Any], body: str = "") -> str:
    """Format data as YAML frontmatter with optional markdown body.

    Args:
        data: Dictionary to serialize as YAML frontmatter
        body: Optional markdown body content

    Returns:
        Formatted string with frontmatter and body
    """
    yaml_str = yaml.dump(data, default_flow_style=False, allow_unicode=True)
    if body:
        return f"---\n{yaml_str}---\n\n{body}"
    return f"---\n{yaml_str}---\n"


class MemoryStorageBackend(ABC):
    """Abstract interface for memory storage backends.

    Storage backends handle persistence of MemoryRecord objects.
    They do NOT handle vector indexing - that's the responsibility
    of the vector store adapter.
    """

    @abstractmethod
    async def save(self, memory: MemoryRecord) -> str:
        """Save a memory record to storage.

        Args:
            memory: MemoryRecord to save

        Returns:
            The memory ID
        """
        ...

    @abstractmethod
    async def save_batch(self, memories: list[MemoryRecord]) -> list[str]:
        """Save multiple memory records to storage.

        Args:
            memories: List of MemoryRecord objects to save

        Returns:
            List of memory IDs
        """
        ...

    @abstractmethod
    async def load(self, memory_id: str) -> MemoryRecord | None:
        """Load a memory record by ID.

        Args:
            memory_id: ID of the memory to load

        Returns:
            MemoryRecord if found, None otherwise
        """
        ...

    @abstractmethod
    async def load_by_path(self, file_path: str) -> MemoryRecord | None:
        """Load a memory record by file path.

        Used for O(1) lookups when the file path is known from the index.

        Args:
            file_path: Path to the memory file

        Returns:
            MemoryRecord if found, None otherwise
        """
        ...

    @abstractmethod
    async def delete(self, memory_id: str) -> bool:
        """Delete a memory record.

        Args:
            memory_id: ID of the memory to delete

        Returns:
            True if deleted, False if not found
        """
        ...

    @abstractmethod
    async def list_all(self) -> list[MemoryRecord]:
        """List all memory records in storage.

        Returns:
            List of all MemoryRecord objects
        """
        ...

    @abstractmethod
    async def get_file_path(self, memory_id: str) -> str | None:
        """Get the file path for a memory ID.

        Args:
            memory_id: ID of the memory

        Returns:
            File path if found, None otherwise
        """
        ...

    @abstractmethod
    def scan_files(self) -> list[Path]:
        """Scan and return all memory file paths.

        Used by IndexManager to build/rebuild the index.

        Returns:
            List of file paths
        """
        ...


# Characters that must be translated for cross-platform filename compatibility.
FILENAME_CHAR_TRANSLATIONS = {
    ":": "-",
    "/": "-",
    "\\": "-",
    "<": "_",
    ">": "_",
    '"': "'",
    "|": "-",
    "?": "",
    "*": "_",
}


def sanitize_filename(name: str) -> str:
    """Sanitize a string for use as a filename.

    Args:
        name: String to sanitize

    Returns:
        Filename-safe string
    """
    result = []
    for c in name:
        if c in FILENAME_CHAR_TRANSLATIONS:
            result.append(FILENAME_CHAR_TRANSLATIONS[c])
        elif c.isalnum() or c in " -_":
            result.append(c)
        else:
            result.append("_")
    return "".join(result)



class MarkdownStorageBackend(MemoryStorageBackend):
    """Storage backend that persists memories as markdown files with YAML frontmatter.

    File structure:
        base_path/
            memories/
                {memory_id}.md

    Each file contains YAML frontmatter with metadata and markdown body with text.
    """

    # Fields that go in the markdown body (not YAML frontmatter)
    BODY_FIELDS = {"text"}

    # Fields that are derived and shouldn't be stored
    DERIVED_FIELDS = {"dist"}

    def __init__(self, base_path: str | Path, memories_dir: str = "memories"):
        """Initialize the markdown storage backend.

        Args:
            base_path: Base directory for storage
            memories_dir: Subdirectory name for memory files
        """
        self.base_path = Path(base_path)
        self.memories_dir = memories_dir
        self._memories_path = self.base_path / memories_dir
        self._memories_path.mkdir(parents=True, exist_ok=True)
        # Index of memory_id -> file_path for O(1) lookups
        self._id_to_path: dict[str, Path] = {}
        self._index_built = False

    def _build_index(self) -> None:
        """Build the ID to path index by scanning files."""
        if self._index_built:
            return
        self._id_to_path.clear()
        for file_path in self._memories_path.glob("*.md"):
            # Try to extract ID from filename first (fast path)
            memory_id = file_path.stem
            self._id_to_path[memory_id] = file_path
        self._index_built = True

    def _get_file_path_for_memory(self, memory: MemoryRecord) -> Path:
        """Get the file path for a memory record."""
        safe_id = sanitize_filename(memory.id)
        return self._memories_path / f"{safe_id}.md"

    def _memory_to_frontmatter(self, memory: MemoryRecord) -> tuple[dict[str, Any], str]:
        """Convert a MemoryRecord to frontmatter dict and body text.

        Args:
            memory: MemoryRecord to convert

        Returns:
            Tuple of (frontmatter_dict, body_text)
        """
        data = memory.model_dump(mode="json")
        frontmatter = {}
        body_parts = []

        for key, value in data.items():
            if key in self.BODY_FIELDS:
                if value:
                    body_parts.append(str(value))
            elif key in self.DERIVED_FIELDS:
                # Skip derived fields (defensive: dist not in model_dump)
                pass  # pragma: no cover
            elif value is not None:
                frontmatter[key] = value

        body = "\n\n".join(body_parts)
        return frontmatter, body

    def _frontmatter_to_memory(
        self, frontmatter: dict[str, Any], body: str, file_path: Path
    ) -> MemoryRecord:
        """Convert frontmatter and body to a MemoryRecord.

        Args:
            frontmatter: YAML frontmatter dict
            body: Markdown body text
            file_path: Path to the file (for deriving ID if needed)

        Returns:
            MemoryRecord
        """
        # Add body text
        frontmatter["text"] = body

        # Derive ID from filename if not in frontmatter
        if "id" not in frontmatter or not frontmatter["id"]:
            frontmatter["id"] = file_path.stem

        # Parse datetime fields
        for dt_field in ["created_at", "last_accessed", "updated_at", "persisted_at", "event_date"]:
            if dt_field in frontmatter and frontmatter[dt_field]:
                val = frontmatter[dt_field]
                if isinstance(val, str):
                    frontmatter[dt_field] = datetime.fromisoformat(val)

        # Handle memory_type - convert string to enum
        if "memory_type" in frontmatter:
            mt = frontmatter["memory_type"]
            if isinstance(mt, str):
                frontmatter["memory_type"] = MemoryTypeEnum(mt)

        return MemoryRecord(**frontmatter)

    async def save(self, memory: MemoryRecord) -> str:
        """Save a memory record to storage."""
        file_path = self._get_file_path_for_memory(memory)
        frontmatter, body = self._memory_to_frontmatter(memory)
        content = format_frontmatter(frontmatter, body)
        file_path.write_text(content, encoding="utf-8")

        # Update index
        self._id_to_path[memory.id] = file_path

        logger.debug(f"Saved memory {memory.id} to {file_path}")
        return memory.id

    async def save_batch(self, memories: list[MemoryRecord]) -> list[str]:
        """Save multiple memory records to storage."""
        ids = []
        for memory in memories:
            memory_id = await self.save(memory)
            ids.append(memory_id)
        return ids

    async def load(self, memory_id: str) -> MemoryRecord | None:
        """Load a memory record by ID."""
        self._build_index()

        file_path = self._id_to_path.get(memory_id)
        if not file_path or not file_path.exists():
            # Try direct path lookup
            safe_id = sanitize_filename(memory_id)
            file_path = self._memories_path / f"{safe_id}.md"
            if not file_path.exists():
                return None

        return await self.load_by_path(str(file_path))

    async def load_by_path(self, file_path: str) -> MemoryRecord | None:
        """Load a memory record by file path."""
        path = Path(file_path)
        if not path.exists():
            return None

        content = path.read_text(encoding="utf-8")
        frontmatter, body = parse_frontmatter(content)
        return self._frontmatter_to_memory(frontmatter, body, path)

    async def delete(self, memory_id: str) -> bool:
        """Delete a memory record."""
        self._build_index()

        file_path = self._id_to_path.get(memory_id)
        if not file_path:
            # Try direct path lookup
            safe_id = sanitize_filename(memory_id)
            file_path = self._memories_path / f"{safe_id}.md"

        if file_path and file_path.exists():
            file_path.unlink()
            self._id_to_path.pop(memory_id, None)
            logger.debug(f"Deleted memory {memory_id}")
            return True

        return False

    async def list_all(self) -> list[MemoryRecord]:
        """List all memory records in storage."""
        memories = []
        for file_path in self._memories_path.glob("*.md"):
            memory = await self.load_by_path(str(file_path))
            if memory:
                memories.append(memory)
        return memories

    async def get_file_path(self, memory_id: str) -> str | None:
        """Get the file path for a memory ID."""
        self._build_index()
        file_path = self._id_to_path.get(memory_id)
        if file_path:
            return str(file_path)
        return None

    def scan_files(self) -> list[Path]:
        """Scan and return all memory file paths."""
        return list(self._memories_path.glob("*.md"))

