"""Tests for extended memory models."""

import pytest
from datetime import datetime, UTC

from agent_memory_server.extended_memory_models import (
    Artifact,
    Document,
    DocumentChunk,
    MessageChunk,
    Reflection,
    Skill,
    Thread,
    ThreadMessage,
    generate_id,
)


class TestGenerateId:
    """Tests for generate_id function."""

    def test_generates_unique_ids(self):
        """Should generate unique IDs with the given prefix."""
        id1 = generate_id("test")
        id2 = generate_id("test")
        assert id1.startswith("test_")
        assert id2.startswith("test_")
        assert id1 != id2

    def test_different_prefixes(self):
        """Should use different prefixes correctly."""
        assert generate_id("t").startswith("t_")
        assert generate_id("doc").startswith("doc_")
        assert generate_id("s").startswith("s_")


class TestThreadMessage:
    """Tests for ThreadMessage model."""

    def test_create_message(self):
        """Should create a message with role and text."""
        msg = ThreadMessage(role="user", text="Hello")
        assert msg.role == "user"
        assert msg.text == "Hello"
        assert msg.timestamp is not None

    def test_roles(self):
        """Should accept valid roles."""
        for role in ["user", "assistant", "system"]:
            msg = ThreadMessage(role=role, text="test")
            assert msg.role == role


class TestThread:
    """Tests for Thread model."""

    def test_create_thread(self):
        """Should create a thread with default values."""
        thread = Thread()
        assert thread.thread_id.startswith("t_")
        assert thread.title is None
        assert thread.messages == []
        assert thread.chunks == []

    def test_generate_chunks_empty(self):
        """Should handle empty messages."""
        thread = Thread()
        thread.generate_chunks()
        assert thread.chunks == []

    def test_generate_chunks(self):
        """Should generate chunks from messages."""
        thread = Thread(
            chunk_size=2,
            messages=[
                ThreadMessage(role="user", text="Hello"),
                ThreadMessage(role="assistant", text="Hi there"),
                ThreadMessage(role="user", text="How are you?"),
            ],
        )
        thread.generate_chunks()
        assert len(thread.chunks) == 2
        assert thread.chunks[0].message_start == 0
        assert thread.chunks[0].message_end == 2
        assert "[USER]: Hello" in thread.chunks[0].text
        assert "[ASSISTANT]: Hi there" in thread.chunks[0].text
        assert thread.chunks[1].message_start == 2
        assert thread.chunks[1].message_end == 3


class TestDocument:
    """Tests for Document model."""

    def test_create_document(self):
        """Should create a document with required fields."""
        doc = Document(name="Test Doc")
        assert doc.document_id.startswith("d_")
        assert doc.name == "Test Doc"
        assert doc.content == ""
        assert doc.chunks == []

    def test_generate_chunks_empty(self):
        """Should handle empty content."""
        doc = Document(name="Empty")
        doc.generate_chunks()
        assert doc.chunks == []

    def test_generate_chunks(self):
        """Should generate chunks from content."""
        # Create a document with content that exceeds chunk size
        paragraphs = ["Paragraph " + str(i) + " " * 100 for i in range(10)]
        content = "\n\n".join(paragraphs)

        doc = Document(name="Test", content=content, chunk_size=200, chunk_overlap=50)
        doc.generate_chunks()

        assert len(doc.chunks) > 1
        assert all(isinstance(c, DocumentChunk) for c in doc.chunks)
        # First chunk should start at 0
        assert doc.chunks[0].start_char == 0


class TestSkill:
    """Tests for Skill model."""

    def test_create_skill(self):
        """Should create a skill with required fields."""
        skill = Skill(name="Test Skill")
        assert skill.skill_id.startswith("s_")
        assert skill.name == "Test Skill"
        assert skill.instructions == ""

    def test_skill_with_instructions(self):
        """Should create a skill with instructions."""
        skill = Skill(
            name="Deploy",
            description="Deployment procedure",
            instructions="Step 1: Build\nStep 2: Deploy",
        )
        assert skill.description == "Deployment procedure"
        assert "Step 1" in skill.instructions


class TestArtifact:
    """Tests for Artifact model."""

    def test_create_artifact(self):
        """Should create an artifact with required fields."""
        artifact = Artifact(name="Test Artifact")
        assert artifact.artifact_id.startswith("a_")
        assert artifact.name == "Test Artifact"
        assert artifact.content == ""
        assert artifact.content_type == "markdown"

    def test_artifact_with_content(self):
        """Should create an artifact with content."""
        artifact = Artifact(
            name="Code",
            content_type="python",
            content="def hello(): pass",
        )
        assert artifact.content_type == "python"
        assert "def hello" in artifact.content


class TestReflection:
    """Tests for Reflection model."""

    def test_create_reflection(self):
        """Should create a reflection with default values."""
        reflection = Reflection()
        assert reflection.reflection_id.startswith("r_")
        assert reflection.text == ""

    def test_reflection_with_text(self):
        """Should create a reflection with text."""
        reflection = Reflection(
            text="I learned that tests are important",
            project_id="proj_123",
        )
        assert "tests are important" in reflection.text
        assert reflection.project_id == "proj_123"

