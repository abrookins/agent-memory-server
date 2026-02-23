"""Tests for storage_backend.py."""

import pytest
from datetime import UTC, datetime
from pathlib import Path

from agent_memory_server.models import MemoryRecord, MemoryTypeEnum
from agent_memory_server.storage_backend import (
    MarkdownStorageBackend,
    format_frontmatter,
    parse_frontmatter,
    sanitize_filename,
)


class TestParseFrontmatter:
    """Tests for parse_frontmatter function."""

    def test_parse_with_frontmatter(self):
        """Parse content with valid YAML frontmatter."""
        content = """---
title: Test
tags:
  - one
  - two
---

This is the body."""
        frontmatter, body = parse_frontmatter(content)
        assert frontmatter == {"title": "Test", "tags": ["one", "two"]}
        assert body == "This is the body."

    def test_parse_without_frontmatter(self):
        """Parse content without frontmatter."""
        content = "Just plain text"
        frontmatter, body = parse_frontmatter(content)
        assert frontmatter == {}
        assert body == "Just plain text"

    def test_parse_incomplete_frontmatter(self):
        """Parse content with incomplete frontmatter delimiters."""
        content = "---\ntitle: Test\nNo closing delimiter"
        frontmatter, body = parse_frontmatter(content)
        assert frontmatter == {}
        assert body == content

    def test_parse_empty_frontmatter(self):
        """Parse content with empty frontmatter."""
        content = "---\n---\n\nBody text"
        frontmatter, body = parse_frontmatter(content)
        assert frontmatter == {}
        assert body == "Body text"


class TestFormatFrontmatter:
    """Tests for format_frontmatter function."""

    def test_format_with_body(self):
        """Format frontmatter with body text."""
        data = {"title": "Test", "count": 5}
        result = format_frontmatter(data, "Body content")
        assert result.startswith("---\n")
        assert "title: Test" in result
        assert "count: 5" in result
        assert result.endswith("---\n\nBody content")

    def test_format_without_body(self):
        """Format frontmatter without body text."""
        data = {"key": "value"}
        result = format_frontmatter(data, "")
        assert result.startswith("---\n")
        assert result.endswith("---\n")
        assert "key: value" in result


class TestSanitizeFilename:
    """Tests for sanitize_filename function."""

    def test_sanitize_normal_string(self):
        """Sanitize a normal string."""
        assert sanitize_filename("hello_world") == "hello_world"
        assert sanitize_filename("test-123") == "test-123"
        assert sanitize_filename("with spaces") == "with spaces"

    def test_sanitize_special_chars(self):
        """Sanitize special characters."""
        assert sanitize_filename("path/to:file") == "path-to-file"
        assert sanitize_filename("file<name>") == "file_name_"
        assert sanitize_filename('say "hello"') == "say 'hello'"
        assert sanitize_filename("what?") == "what"
        assert sanitize_filename("star*file") == "star_file"

    def test_sanitize_backslash(self):
        """Sanitize backslash."""
        assert sanitize_filename("path\\to\\file") == "path-to-file"

    def test_sanitize_pipe(self):
        """Sanitize pipe character."""
        assert sanitize_filename("one|two") == "one-two"

    def test_sanitize_unicode_letters_preserved(self):
        """Unicode letters are preserved (isalnum returns True for them)."""
        # Unicode letters are alphanumeric, so they're preserved
        assert sanitize_filename("café") == "café"

    def test_sanitize_other_chars_to_underscore(self):
        """Characters not in translation table and not alphanumeric become underscore."""
        # Emoji and other special unicode chars become underscore
        assert sanitize_filename("hello@world") == "hello_world"
        assert sanitize_filename("test#tag") == "test_tag"
        assert sanitize_filename("a+b=c") == "a_b_c"


class TestMarkdownStorageBackend:
    """Tests for MarkdownStorageBackend class."""

    @pytest.fixture
    def storage(self, tmp_path):
        """Create a temporary storage backend."""
        return MarkdownStorageBackend(tmp_path, memories_dir="memories")

    @pytest.fixture
    def sample_memory(self):
        """Create a sample memory record."""
        return MemoryRecord(
            id="test-memory-1",
            text="This is a test memory about Python programming.",
            memory_type=MemoryTypeEnum.SEMANTIC,
            namespace="test",
            user_id="user123",
            topics=["python", "programming"],
            entities=["Python"],
            created_at=datetime(2024, 1, 15, 10, 30, 0, tzinfo=UTC),
        )

    @pytest.mark.asyncio
    async def test_save_and_load(self, storage, sample_memory):
        """Test saving and loading a memory."""
        # Save
        memory_id = await storage.save(sample_memory)
        assert memory_id == "test-memory-1"

        # Load
        loaded = await storage.load(memory_id)
        assert loaded is not None
        assert loaded.id == sample_memory.id
        assert loaded.text == sample_memory.text
        assert loaded.memory_type == sample_memory.memory_type
        assert loaded.namespace == sample_memory.namespace
        assert loaded.user_id == sample_memory.user_id
        assert loaded.topics == sample_memory.topics
        assert loaded.entities == sample_memory.entities

    @pytest.mark.asyncio
    async def test_save_batch(self, storage, sample_memory):
        """Test saving multiple memories."""
        memory2 = MemoryRecord(
            id="test-memory-2",
            text="Another test memory.",
            memory_type=MemoryTypeEnum.EPISODIC,
            namespace="test",
        )
        ids = await storage.save_batch([sample_memory, memory2])
        assert ids == ["test-memory-1", "test-memory-2"]

        # Verify both saved
        loaded1 = await storage.load("test-memory-1")
        loaded2 = await storage.load("test-memory-2")
        assert loaded1 is not None
        assert loaded2 is not None

    @pytest.mark.asyncio
    async def test_load_nonexistent(self, storage):
        """Test loading a nonexistent memory returns None."""
        result = await storage.load("nonexistent-id")
        assert result is None

    @pytest.mark.asyncio
    async def test_load_by_path(self, storage, sample_memory):
        """Test loading by file path."""
        await storage.save(sample_memory)

        # Get the file path
        file_path = await storage.get_file_path(sample_memory.id)
        assert file_path is not None

        # Load by path
        loaded = await storage.load_by_path(file_path)
        assert loaded is not None
        assert loaded.id == sample_memory.id

    @pytest.mark.asyncio
    async def test_load_by_path_nonexistent(self, storage):
        """Test loading by nonexistent path returns None."""
        result = await storage.load_by_path("/nonexistent/path.md")
        assert result is None

    @pytest.mark.asyncio
    async def test_delete(self, storage, sample_memory):
        """Test deleting a memory."""
        await storage.save(sample_memory)

        # Delete
        result = await storage.delete(sample_memory.id)
        assert result is True

        # Verify deleted
        loaded = await storage.load(sample_memory.id)
        assert loaded is None

    @pytest.mark.asyncio
    async def test_delete_nonexistent(self, storage):
        """Test deleting a nonexistent memory returns False."""
        result = await storage.delete("nonexistent-id")
        assert result is False

    @pytest.mark.asyncio
    async def test_list_all(self, storage, sample_memory):
        """Test listing all memories."""
        memory2 = MemoryRecord(
            id="test-memory-2",
            text="Second memory.",
            memory_type=MemoryTypeEnum.EPISODIC,
        )
        await storage.save_batch([sample_memory, memory2])

        memories = await storage.list_all()
        assert len(memories) == 2
        ids = {m.id for m in memories}
        assert ids == {"test-memory-1", "test-memory-2"}

    @pytest.mark.asyncio
    async def test_scan_files(self, storage, sample_memory):
        """Test scanning file paths."""
        await storage.save(sample_memory)

        files = storage.scan_files()
        assert len(files) == 1
        assert files[0].suffix == ".md"

    @pytest.mark.asyncio
    async def test_get_file_path_not_found(self, storage):
        """Test getting file path for unknown memory returns None."""
        result = await storage.get_file_path("unknown-id")
        assert result is None

    @pytest.mark.asyncio
    async def test_memory_roundtrip_all_fields(self, storage):
        """Test that all MemoryRecord fields survive roundtrip."""
        memory = MemoryRecord(
            id="full-memory",
            text="Full memory with all fields",
            memory_type=MemoryTypeEnum.MESSAGE,
            namespace="ns1",
            session_id="session123",
            user_id="user456",
            topics=["topic1", "topic2"],
            entities=["Entity1", "Entity2"],
            created_at=datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC),
            last_accessed=datetime(2024, 1, 2, 12, 0, 0, tzinfo=UTC),
            event_date=datetime(2024, 1, 3, 12, 0, 0, tzinfo=UTC),
            memory_hash="abc123hash",
            discrete_memory_extracted="t",
            extracted_from=["message-123"],
            persisted_at=datetime(2024, 1, 4, 12, 0, 0, tzinfo=UTC),
            pinned=True,
            access_count=5,
        )
        await storage.save(memory)

        loaded = await storage.load("full-memory")
        assert loaded is not None
        assert loaded.id == memory.id
        assert loaded.text == memory.text
        assert loaded.memory_type == memory.memory_type
        assert loaded.namespace == memory.namespace
        assert loaded.session_id == memory.session_id
        assert loaded.user_id == memory.user_id
        assert loaded.topics == memory.topics
        assert loaded.entities == memory.entities
        assert loaded.memory_hash == memory.memory_hash
        assert loaded.discrete_memory_extracted == memory.discrete_memory_extracted
        assert loaded.extracted_from == memory.extracted_from
        assert loaded.pinned == memory.pinned
        assert loaded.access_count == memory.access_count

    @pytest.mark.asyncio
    async def test_directory_creation(self, tmp_path):
        """Test that directories are created automatically."""
        new_path = tmp_path / "nested" / "dir"
        storage = MarkdownStorageBackend(new_path)
        assert storage._memories_path.exists()

    def test_build_index_caching(self, storage, sample_memory):
        """Test that index building is cached."""
        # Build index multiple times
        storage._build_index()
        storage._build_index()
        # Should not error and _index_built should be True
        assert storage._index_built is True

    @pytest.mark.asyncio
    async def test_direct_path_lookup_on_load(self, storage, sample_memory):
        """Test direct path lookup when index doesn't have the ID."""
        await storage.save(sample_memory)

        # Clear the index to force direct path lookup
        storage._id_to_path.clear()
        storage._index_built = True  # Mark as built to skip rebuild

        # Should still find via direct path
        loaded = await storage.load(sample_memory.id)
        assert loaded is not None
        assert loaded.id == sample_memory.id

    @pytest.mark.asyncio
    async def test_delete_via_direct_path(self, storage, sample_memory):
        """Test delete when ID not in index."""
        await storage.save(sample_memory)

        # Clear index
        storage._id_to_path.clear()
        storage._index_built = True

        # Should still delete via direct path
        result = await storage.delete(sample_memory.id)
        assert result is True

    @pytest.mark.asyncio
    async def test_derived_fields_not_stored(self, storage):
        """Test that derived fields like 'dist' are not stored in the file."""
        memory = MemoryRecord(
            id="derived-test",
            text="Test memory",
            memory_type=MemoryTypeEnum.SEMANTIC,
            dist=0.5,  # This is a derived field
        )
        await storage.save(memory)

        # Read the raw file content
        file_path = storage._memories_path / "derived-test.md"
        content = file_path.read_text()

        # dist should not be in the content
        assert "dist:" not in content

        # But the memory should still load correctly
        loaded = await storage.load("derived-test")
        assert loaded is not None
        assert loaded.id == "derived-test"

    @pytest.mark.asyncio
    async def test_id_derived_from_filename(self, storage):
        """Test that ID is derived from filename when not in frontmatter."""
        # Create a file manually without ID in frontmatter
        file_path = storage._memories_path / "manual-file.md"
        content = """---
memory_type: semantic
namespace: test
---

This is the text content."""
        file_path.write_text(content)

        # Load should derive ID from filename
        loaded = await storage.load_by_path(str(file_path))
        assert loaded is not None
        assert loaded.id == "manual-file"
        assert loaded.text == "This is the text content."

